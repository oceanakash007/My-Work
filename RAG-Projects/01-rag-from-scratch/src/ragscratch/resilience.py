"""Retries with exponential backoff + jitter, and a circuit breaker.

Written from scratch (rather than pulled from `tenacity`) for the same reason
the RRF fusion is: this repo exists so the reader can see every mechanism.

Backoff formula
---------------
    delay(n) = min(max_delay, base * 2**(n-1)) * (1 - jitter*U)   where U ~ U[0,1)

This is "full-ish jitter": each client's delay is pulled down by a random
fraction of itself, which decorrelates a thundering herd of clients that all
failed at the same instant. Pure exponential backoff without jitter makes the
herd retry in lockstep and re-trigger the same overload.

Circuit breaker
---------------
Three states. CLOSED passes calls through and counts consecutive failures.
After `fail_threshold` consecutive failures it moves to OPEN and rejects calls
immediately for `reset_s` seconds -- this is the part that matters in
production, because a dead dependency otherwise turns into `max_attempts`
timeouts per request and the latency of the whole service collapses. After the
cooldown it moves to HALF_OPEN and lets exactly one probe through: success
closes it, failure re-opens it with a fresh cooldown.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeVar

from ragscratch.logging_setup import get_logger
from ragscratch.telemetry import BREAKER_STATE, EXTERNAL_ERRORS

log = get_logger(__name__)

T = TypeVar("T")


class TransientError(RuntimeError):
    """Raised by providers for errors that are worth retrying."""


class PermanentError(RuntimeError):
    """Raised by providers for errors that will never succeed on retry (401, 400...)."""


class CircuitOpenError(RuntimeError):
    """The breaker is open; the call was rejected without being attempted."""


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


def compute_delay(attempt: int, base: float, cap: float, jitter: float) -> float:
    """Delay before `attempt` (1-indexed: attempt=1 is the first retry)."""
    raw = min(cap, base * (2 ** max(0, attempt - 1)))
    return float(raw * (1.0 - jitter * random.random()))


@dataclass
class CircuitBreaker:
    name: str
    fail_threshold: int = 5
    reset_s: float = 30.0
    _state: BreakerState = field(default=BreakerState.CLOSED, init=False)
    _failures: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @property
    def state(self) -> BreakerState:
        with self._lock:
            return self._current_state()

    def _current_state(self) -> BreakerState:
        if (
            self._state is BreakerState.OPEN
            and (time.monotonic() - self._opened_at) >= self.reset_s
        ):
            self._state = BreakerState.HALF_OPEN
        return self._state

    def before_call(self) -> None:
        with self._lock:
            state = self._current_state()
            if state is BreakerState.OPEN:
                raise CircuitOpenError(
                    f"circuit '{self.name}' is open; retry in "
                    f"{self.reset_s - (time.monotonic() - self._opened_at):.1f}s"
                )

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            if self._state is not BreakerState.CLOSED:
                log.info("circuit_closed", circuit=self.name)
            self._state = BreakerState.CLOSED
            BREAKER_STATE.labels(service=self.name).set(0)

    def record_failure(self) -> None:
        with self._lock:
            if self._state is BreakerState.HALF_OPEN:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()
                BREAKER_STATE.labels(service=self.name).set(1)
                log.warning("circuit_reopened", circuit=self.name)
                return
            self._failures += 1
            if self._failures >= self.fail_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()
                BREAKER_STATE.labels(service=self.name).set(1)
                log.warning("circuit_opened", circuit=self.name, failures=self._failures)

    def reset(self) -> None:
        with self._lock:
            self._state = BreakerState.CLOSED
            self._failures = 0
            BREAKER_STATE.labels(service=self.name).set(0)


_BREAKERS: dict[str, CircuitBreaker] = {}
_BREAKERS_LOCK = threading.Lock()


def get_breaker(name: str, fail_threshold: int = 5, reset_s: float = 30.0) -> CircuitBreaker:
    with _BREAKERS_LOCK:
        breaker = _BREAKERS.get(name)
        if breaker is None:
            breaker = CircuitBreaker(name=name, fail_threshold=fail_threshold, reset_s=reset_s)
            _BREAKERS[name] = breaker
        return breaker


def reset_all_breakers() -> None:
    with _BREAKERS_LOCK:
        for breaker in _BREAKERS.values():
            breaker.reset()


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 0.25
    max_delay_s: float = 8.0
    jitter: float = 0.3
    retry_on: tuple[type[BaseException], ...] = (TransientError,)


def call_with_resilience(
    fn: Callable[[], T],
    *,
    service: str,
    policy: RetryPolicy | None = None,
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Synchronous retry + breaker wrapper. `sleep` is injectable for tests."""
    policy = policy or RetryPolicy()
    breaker = breaker or get_breaker(service)
    last: BaseException | None = None

    for attempt in range(1, policy.max_attempts + 1):
        breaker.before_call()
        try:
            result = fn()
        except PermanentError as exc:
            EXTERNAL_ERRORS.labels(service=service, kind="permanent").inc()
            breaker.record_failure()
            raise exc
        except policy.retry_on as exc:
            last = exc
            EXTERNAL_ERRORS.labels(service=service, kind="transient").inc()
            breaker.record_failure()
            if attempt == policy.max_attempts:
                break
            delay = compute_delay(attempt, policy.base_delay_s, policy.max_delay_s, policy.jitter)
            log.warning(
                "retrying",
                service=service,
                attempt=attempt,
                delay_s=round(delay, 3),
                error=str(exc),
            )
            sleep(delay)
        else:
            breaker.record_success()
            return result

    assert last is not None
    raise last


async def acall_with_resilience(
    fn: Callable[[], Awaitable[T]],
    *,
    service: str,
    policy: RetryPolicy | None = None,
    breaker: CircuitBreaker | None = None,
) -> T:
    """Async twin of `call_with_resilience`."""
    policy = policy or RetryPolicy()
    breaker = breaker or get_breaker(service)
    last: BaseException | None = None

    for attempt in range(1, policy.max_attempts + 1):
        breaker.before_call()
        try:
            result = await fn()
        except PermanentError as exc:
            EXTERNAL_ERRORS.labels(service=service, kind="permanent").inc()
            breaker.record_failure()
            raise exc
        except policy.retry_on as exc:
            last = exc
            EXTERNAL_ERRORS.labels(service=service, kind="transient").inc()
            breaker.record_failure()
            if attempt == policy.max_attempts:
                break
            delay = compute_delay(attempt, policy.base_delay_s, policy.max_delay_s, policy.jitter)
            log.warning(
                "retrying",
                service=service,
                attempt=attempt,
                delay_s=round(delay, 3),
                error=str(exc),
            )
            await asyncio.sleep(delay)
        else:
            breaker.record_success()
            return result

    assert last is not None
    raise last


def first_available(candidates: Iterable[Callable[[], T]]) -> T:
    """Graceful degradation helper: return the first candidate that succeeds."""
    errors: list[str] = []
    for candidate in candidates:
        try:
            return candidate()
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError("all fallbacks failed: " + "; ".join(errors))
