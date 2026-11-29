"""The LLM failover chain, and what "graceful degradation" actually means here.

Most RAG services have one provider and return 500 when it is down. This
platform is something other teams build on, so an outage at one vendor must not
take every internal application with it.

The chain
---------
Providers are tried in configured order. A provider is skipped without being
called at all when its circuit breaker is open, so a dead vendor costs zero
latency rather than `max_attempts` timeouts per request. The last link is
deliberately `extractive`, which needs no network: when every model provider is
unreachable, the platform returns the retrieved passages verbatim, clearly
marked as degraded, instead of returning nothing.

That ordering encodes a judgement worth making explicit: for an internal
knowledge platform, a worse answer that cites real documents is more useful than
an error page, **provided the degradation is visible**. It is visible in three
places — `diagnostics.degraded`, the `rag_degraded_responses_total` metric, and
the audit record — so nobody mistakes a degraded answer for a normal one, and
degraded answers are never cached.

What is NOT retried
-------------------
Failover happens on *connection* failures: timeouts, 5xx, rate limits, open
breakers. It does not happen after tokens have started arriving, because
re-running the prompt on a second provider would duplicate output and double the
cost. It does not happen on a 4xx, because a malformed request or a revoked key
will fail identically on the next attempt and the fast, loud failure is the
useful one.
"""

from __future__ import annotations

from dataclasses import dataclass

from ragplatform.generation.providers import LLMMessage, LLMProvider, LLMUsage
from ragplatform.logging_setup import get_logger
from ragplatform.resilience import CircuitOpenError, PermanentError, get_breaker
from ragplatform.telemetry import DEGRADED, FAILOVERS, PROVIDER_ERRORS

log = get_logger(__name__)


@dataclass
class ChainResult:
    text: str
    usage: LLMUsage
    provider: str
    model: str
    #: Names of providers that were tried and failed, in order.
    degraded: list[str]
    #: True when the answer came from the last-resort extractive provider.
    fully_degraded: bool


class ProviderChain:
    """Ordered provider chain with breaker-aware failover."""

    def __init__(self, providers: list[LLMProvider], tenant_id: str = "") -> None:
        if not providers:
            raise ValueError("a provider chain needs at least one provider")
        self.providers = providers
        self.tenant_id = tenant_id

    @property
    def names(self) -> list[str]:
        return [f"{p.name}:{p.model}" for p in self.providers]

    def complete(
        self, messages: list[LLMMessage], preferred_model: str | None = None, tenant_id: str = ""
    ) -> ChainResult:
        tenant = tenant_id or self.tenant_id
        ordered = self._order(preferred_model)
        degraded: list[str] = []
        last_error: Exception | None = None

        for index, provider in enumerate(ordered):
            breaker = get_breaker(f"llm:{provider.name}")
            try:
                breaker.before_call()
            except CircuitOpenError:
                # Skipped without a call. This is the whole value of the
                # breaker: a dead vendor adds no latency to any request.
                degraded.append(f"{provider.name}:breaker-open")
                log.warning("provider_skipped_breaker_open", provider=provider.name)
                continue

            try:
                text, usage = provider.complete(messages)
            except PermanentError as exc:
                # 4xx: a bad key or a malformed request fails the same way on
                # every provider in the chain and on every retry. Do not mask it
                # by failing over -- surface it.
                PROVIDER_ERRORS.labels(service=provider.name, kind="permanent").inc()
                breaker.record_failure()
                log.error("provider_permanent_error", provider=provider.name, error=str(exc))
                raise
            except Exception as exc:
                PROVIDER_ERRORS.labels(service=provider.name, kind="transient").inc()
                breaker.record_failure()
                last_error = exc
                degraded.append(f"{provider.name}:{type(exc).__name__}")
                if index + 1 < len(ordered):
                    FAILOVERS.labels(
                        from_provider=provider.name, to_provider=ordered[index + 1].name
                    ).inc()
                    log.warning(
                        "provider_failover",
                        from_provider=provider.name,
                        to_provider=ordered[index + 1].name,
                        error=str(exc)[:200],
                    )
                continue

            breaker.record_success()
            fully_degraded = provider.name == "extractive" and len(self.providers) > 1
            if degraded and tenant:
                DEGRADED.labels(
                    tenant=tenant, mode="extractive" if fully_degraded else "failover"
                ).inc()
            return ChainResult(
                text=text,
                usage=usage,
                provider=provider.name,
                model=provider.model,
                degraded=degraded,
                fully_degraded=fully_degraded,
            )

        raise RuntimeError(
            "every provider in the chain failed: "
            + ", ".join(degraded)
            + (f" (last error: {last_error})" if last_error else "")
        )

    def _order(self, preferred_model: str | None) -> list[LLMProvider]:
        """Promote the router's chosen model to the front without dropping the
        rest of the chain, so routing and failover compose instead of one
        overriding the other."""
        if not preferred_model:
            return list(self.providers)
        preferred = [p for p in self.providers if p.model == preferred_model]
        return preferred + [p for p in self.providers if p.model != preferred_model]

    def health(self) -> tuple[bool, list[str]]:
        detail: list[str] = []
        healthy = False
        for provider in self.providers:
            breaker = get_breaker(f"llm:{provider.name}")
            state = breaker.state.value
            detail.append(f"{provider.name}:{provider.model} breaker={state}")
            if state != "open":
                healthy = True
        return healthy, detail
