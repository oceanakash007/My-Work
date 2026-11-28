"""Retries, circuit breakers and graceful degradation.

Two failure shapes, two mechanisms, and conflating them is the usual mistake.

*Transient* failures (a 503, a reset connection, a rate limit) are worth
retrying: the next attempt has a genuinely different chance of succeeding.
Retry with exponential backoff and full jitter.

*Persistent* failures (the provider is down, the credential is wrong) are not:
retrying multiplies load on a service that is already failing and multiplies
the caller's latency by the attempt count for a guaranteed failure. That is
what the circuit breaker is for -- after a threshold of failures it fails
immediately, and the system degrades to whatever it can still do.

The jitter is full, not "fixed delay plus a bit". Equal jitter and decorrelated
jitter both leave a retry peak; sampling uniformly from [0, delay] flattens it
(Brooker, AWS Architecture Blog, 2015). Without it, N clients that fail
together retry together forever.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

from researchagent.logging_setup import get_logger
from researchagent.telemetry import BREAKER_OPEN, PROVIDER_ERRORS

T = TypeVar("T")
log = get_logger(__name__)

# A module-level Random rather than the `random` module itself: the module is
# not a `random.Random`, so using it as the default made the annotation false
# and hid the fact that every caller shares one global sequence.
_DEFAULT_RNG = random.Random()


class TransientError(RuntimeError):
    """Worth retrying."""


class PermanentError(RuntimeError):
    """Not worth retrying: retrying cannot change the outcome."""


class CircuitOpenError(RuntimeError):
    """The breaker refused the call before it was attempted."""


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.4
    max_delay: float = 8.0
    jitter: float = 1.0

    def delay_for(self, attempt: int, rng: random.Random | None = None) -> float:
        """Full-jitter exponential backoff.

        ``attempt`` is 1-based, so the first retry waits in [0, base_delay].
        """
        source = rng or _DEFAULT_RNG
        ceiling = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        spread = ceiling * self.jitter
        return float(ceiling - spread + source.uniform(0.0, spread))


@dataclass
class CircuitBreaker:
    """A three-state breaker: closed, open, half-open.

    The half-open state matters. Without it, a breaker that has been open for
    its reset period slams the full production load onto a service that has
    just come back, and knocks it over again. Half-open admits exactly one
    probe; success closes the breaker, failure re-opens it.
    """

    name: str
    failure_threshold: int = 5
    reset_seconds: float = 30.0
    _failures: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _half_open: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at == 0.0:
                return "closed"
            return "half_open" if self._half_open else "open"

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at == 0.0:
                return True
            if time.monotonic() - self._opened_at >= self.reset_seconds:
                if not self._half_open:
                    self._half_open = True
                    return True
                # Already probing: refuse further traffic until the probe lands.
                return False
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = 0.0
            self._half_open = False
        BREAKER_OPEN.labels(service=self.name).set(0)

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._half_open or self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()
                self._half_open = False
                opened = True
            else:
                opened = False
        if opened:
            BREAKER_OPEN.labels(service=self.name).set(1)
            log.warning("circuit_opened", service=self.name, failures=self._failures)


def call_with_resilience(
    fn: Callable[[], T],
    *,
    service: str,
    policy: RetryPolicy,
    breaker: CircuitBreaker | None = None,
    rng: random.Random | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``fn`` under the retry policy and the breaker.

    ``sleep`` and ``rng`` are injected so the tests can assert the backoff
    schedule without actually waiting. A retry policy that is only tested by
    "it eventually succeeded" is not tested.
    """
    if breaker is not None and not breaker.allow():
        PROVIDER_ERRORS.labels(service=service, kind="circuit_open").inc()
        raise CircuitOpenError(f"{service}: circuit open")

    last: Exception | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            result = fn()
        except PermanentError as exc:
            PROVIDER_ERRORS.labels(service=service, kind="permanent").inc()
            if breaker is not None:
                # A permanent error is a real failure of this dependency and
                # counts toward opening -- a wrong credential should stop the
                # traffic, not generate an error per request forever.
                breaker.record_failure()
            raise exc
        except Exception as exc:
            last = exc
            PROVIDER_ERRORS.labels(service=service, kind=type(exc).__name__).inc()
            if attempt == policy.max_attempts:
                break
            wait = policy.delay_for(attempt, rng)
            log.info(
                "retrying",
                service=service,
                attempt=attempt,
                wait_seconds=round(wait, 3),
                error=str(exc)[:200],
            )
            sleep(wait)
        else:
            if breaker is not None:
                breaker.record_success()
            return result

    if breaker is not None:
        breaker.record_failure()
    # Unreachable unless the loop above ran zero times, which the policy's
    # `max_attempts >= 1` prevents; kept as an invariant rather than a
    # silent `raise None`.
    assert last is not None  # noqa: S101
    raise last
