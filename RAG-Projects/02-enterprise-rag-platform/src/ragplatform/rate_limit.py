"""Per-principal rate limiting."""

from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Per-key sliding window limiter.

    In-process and therefore per-replica: three replicas behind a load balancer
    allow 3x the configured rate. For a platform other teams build on, that is a
    real limitation rather than a footnote -- a tenant's effective quota depends
    on your replica count, which they cannot see. OPERATIONS.md covers moving
    this behind Redis, and the interface is narrow enough that only the
    constructor changes.

    A sliding window rather than a fixed bucket, so a client cannot send 2x the
    limit by straddling a window boundary.
    """

    def __init__(self, limit_per_minute: int = 60) -> None:
        self.limit = limit_per_minute
        self.window_s = 60.0
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int, float]:
        """Return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            cutoff = now - self.window_s
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False, 0, max(0.0, bucket[0] + self.window_s - now)
            bucket.append(now)
            return True, self.limit - len(bucket), 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
