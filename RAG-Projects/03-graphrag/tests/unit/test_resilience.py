"""Retries, backoff and the circuit breaker.

A retry policy tested only by "it eventually succeeded" is not tested: the
schedule is the thing that matters, and the schedule is invisible unless the
clock and the random source are injected. Both are, and both are asserted.
"""

from __future__ import annotations

import random

import pytest

from kgrag.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
)


def test_backoff_grows_exponentially() -> None:
    policy = RetryPolicy(base_delay=1.0, max_delay=30.0, jitter=0.0)
    assert [policy.delay_for(n) for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]


def test_backoff_is_capped() -> None:
    policy = RetryPolicy(base_delay=1.0, max_delay=5.0, jitter=0.0)
    assert policy.delay_for(10) == 5.0


def test_full_jitter_spreads_across_the_whole_window() -> None:
    """Equal jitter leaves a retry peak; full jitter flattens it.

    Without this, N clients that fail together retry together forever.
    """
    policy = RetryPolicy(base_delay=4.0, jitter=1.0)
    rng = random.Random(0)
    samples = [policy.delay_for(1, rng) for _ in range(400)]
    assert min(samples) < 0.5
    assert max(samples) > 3.5
    assert min(samples) >= 0.0 and max(samples) <= 4.0


def test_a_transient_failure_is_retried() -> None:
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TransientError("503")
        return "ok"

    result = call_with_resilience(
        flaky, service="t", policy=RetryPolicy(max_attempts=5), sleep=lambda _: None
    )
    assert result == "ok"
    assert attempts["n"] == 3


def test_a_permanent_failure_is_not_retried() -> None:
    """A wrong credential must not cost three attempts and three timeouts."""
    attempts = {"n": 0}

    def broken() -> str:
        attempts["n"] += 1
        raise PermanentError("401")

    with pytest.raises(PermanentError):
        call_with_resilience(
            broken, service="t", policy=RetryPolicy(max_attempts=5), sleep=lambda _: None
        )
    assert attempts["n"] == 1


def test_the_sleep_schedule_is_what_the_policy_says() -> None:
    waits: list[float] = []
    policy = RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=30.0, jitter=0.0)

    def always_fails() -> str:
        raise TransientError("boom")

    with pytest.raises(TransientError):
        call_with_resilience(always_fails, service="t", policy=policy, sleep=waits.append)
    assert waits == [1.0, 2.0, 4.0]


def test_the_breaker_opens_after_the_threshold() -> None:
    breaker = CircuitBreaker("t", failure_threshold=3, reset_seconds=60)
    for _ in range(3):
        breaker.record_failure()
    assert breaker.state == "open"
    assert not breaker.allow()


def test_an_open_breaker_refuses_before_calling() -> None:
    breaker = CircuitBreaker("t", failure_threshold=1, reset_seconds=60)
    breaker.record_failure()
    calls: list[int] = []

    with pytest.raises(CircuitOpenError):
        call_with_resilience(
            lambda: calls.append(1), service="t", policy=RetryPolicy(), breaker=breaker
        )
    assert calls == [], "the breaker let a call through"


def test_success_closes_the_breaker() -> None:
    breaker = CircuitBreaker("t", failure_threshold=2)
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == "closed", "the failure count did not reset on success"


def test_half_open_admits_exactly_one_probe() -> None:
    """Without this, a recovered service is knocked over again by the full load."""
    breaker = CircuitBreaker("t", failure_threshold=1, reset_seconds=0.0)
    breaker.record_failure()
    assert breaker.allow(), "the reset period elapsed but no probe was admitted"
    assert not breaker.allow(), "a second probe was admitted while the first was in flight"


def test_a_failed_probe_reopens_the_breaker() -> None:
    breaker = CircuitBreaker("t", failure_threshold=5, reset_seconds=0.0)
    for _ in range(5):
        breaker.record_failure()
    assert breaker.allow()  # enters half-open
    breaker.record_failure()  # the probe failed
    assert breaker.state == "open"
