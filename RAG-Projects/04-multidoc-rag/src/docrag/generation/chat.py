"""Chat-model adapters shared by decomposition, generation and the judge.

Provider glue only. One abstraction serves every stage that needs a model, so
retries, breakers, token accounting and timeouts are configured once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from docrag.resilience import (
    CircuitBreaker,
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
)
from docrag.settings import Settings
from docrag.telemetry import LLM_COST, LLM_TOKENS

PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-5": (3.00, 15.00),
}


class ChatModel(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...

    def complete_json(self, system: str, user: str, max_tokens: int) -> str: ...

    @property
    def name(self) -> str: ...


# --------------------------------------------------------------------------- #
# API-backed models
# --------------------------------------------------------------------------- #


@dataclass
class _Usage:
    prompt: int = 0
    completion: int = 0


class OpenAIChat:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        timeout: float = 45.0,
        policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        try:
            from openai import OpenAI  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'docrag[openai]'") from exc
        self._client = OpenAI(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature
        self._policy = policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker(f"openai:{model}")

    @property
    def name(self) -> str:
        return self._model

    def _call(self, system: str, user: str, max_tokens: int, json_mode: bool) -> str:
        def run() -> str:
            kwargs: dict[str, Any] = {
                "model": self._model,
                "temperature": self._temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # pragma: no cover - network path
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise PermanentError(str(exc)) from exc
                raise TransientError(str(exc)) from exc
            usage = getattr(response, "usage", None)
            if usage is not None:
                _record_usage(self._model, usage.prompt_tokens, usage.completion_tokens)
            return response.choices[0].message.content or ""

        return call_with_resilience(
            run, service=f"openai:{self._model}", policy=self._policy, breaker=self._breaker
        )

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        return self._call(system, user, max_tokens, json_mode=False)

    def complete_json(self, system: str, user: str, max_tokens: int) -> str:
        return self._call(system, user, max_tokens, json_mode=True)


class AnthropicChat:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        temperature: float = 0.0,
        timeout: float = 45.0,
        policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        try:
            import anthropic  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'docrag[anthropic]'") from exc
        self._client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self._model = model
        self._temperature = temperature
        self._policy = policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker(f"anthropic:{model}")

    @property
    def name(self) -> str:
        return self._model

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        def run() -> str:
            try:
                message = self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=self._temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
            except Exception as exc:  # pragma: no cover - network path
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise PermanentError(str(exc)) from exc
                raise TransientError(str(exc)) from exc
            usage = getattr(message, "usage", None)
            if usage is not None:
                _record_usage(self._model, usage.input_tokens, usage.output_tokens)
            return "".join(block.text for block in message.content if getattr(block, "type", "") == "text")

        return call_with_resilience(
            run, service=f"anthropic:{self._model}", policy=self._policy, breaker=self._breaker
        )

    def complete_json(self, system: str, user: str, max_tokens: int) -> str:
        # No native JSON mode; the prompt already demands JSON and the caller
        # strips code fences. Prefilling the assistant turn with "{" is the
        # usual trick and is deliberately NOT used here: it makes the response
        # un-parseable by the same code path that handles OpenAI, for a
        # marginal gain in compliance.
        return self.complete(system, user, max_tokens)


def _record_usage(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    LLM_TOKENS.labels(model=model, direction="in").inc(prompt_tokens)
    LLM_TOKENS.labels(model=model, direction="out").inc(completion_tokens)
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    LLM_COST.labels(model=model).inc(prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out)


def build_chat_model(settings: Settings) -> ChatModel | None:
    provider = settings.llm.provider
    policy = RetryPolicy(
        max_attempts=settings.resilience.max_attempts,
        base_delay=settings.resilience.base_delay_seconds,
        max_delay=settings.resilience.max_delay_seconds,
    )
    if provider == "openai":
        if settings.openai_api_key is None:
            raise RuntimeError("llm.provider=openai but RAG_OPENAI_API_KEY is unset")
        return OpenAIChat(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout_seconds,
            policy=policy,
        )
    if provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise RuntimeError("llm.provider=anthropic but RAG_ANTHROPIC_API_KEY is unset")
        return AnthropicChat(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.llm.model,
            temperature=settings.llm.temperature,
            timeout=settings.llm.timeout_seconds,
            policy=policy,
        )
    return None
