"""An in-process bus with the same semantics as the Redis one.

This is not a mock. It implements the visibility timeout, the delayed requeue
and the dead-letter queue, because those are the parts of the ingestion design
that are worth testing and they are painful to test against a broker. A test
that proves "a failing item is retried three times with backoff and then parked
with its error" should not need a container.

It is also honest about what it is not: everything is lost on restart, and it
is not shared between processes. `Settings.insecure_defaults()` refuses to let
`prod` start with it for exactly that reason.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from liverag.models import IngestEvent


@dataclass(order=True)
class _Claim:
    visible_at: float
    sequence: int
    message_id: str = field(compare=False)
    event: IngestEvent = field(compare=False)


class MemoryBus:
    """FIFO with a visibility timeout, a delay queue and a DLQ."""

    name = "memory"

    def __init__(self, claim_idle_seconds: float = 60.0, clock: object = None) -> None:
        self._idle = claim_idle_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._ready: deque[_Claim] = deque()
        self._delayed: list[_Claim] = []
        self._inflight: dict[str, _Claim] = {}
        self._dlq: list[tuple[str, IngestEvent]] = []

    def _now(self) -> float:
        clock = self._clock
        return clock() if callable(clock) else time.monotonic()

    def ensure_ready(self) -> None:
        return None

    def close(self) -> None:
        return None

    # -- producing ------------------------------------------------------------ #

    def publish(self, event: IngestEvent) -> str:
        return self._enqueue(event, 0.0)

    def _enqueue(self, event: IngestEvent, delay: float) -> str:
        with self._lock:
            sequence = next(self._ids)
            message_id = f"m{sequence}"
            claim = _Claim(visible_at=self._now() + delay, sequence=sequence, message_id=message_id, event=event)
            if delay <= 0:
                self._ready.append(claim)
            else:
                self._delayed.append(claim)
            return message_id

    # -- consuming ------------------------------------------------------------ #

    def _promote(self) -> None:
        """Move due delayed items and expired claims back to ready.

        Expired claims are the visibility timeout: a worker that took an event
        and died must not take it to the grave. This is the behaviour that
        makes `ack` meaningful, so it is implemented here rather than being a
        property only the Redis bus has.
        """
        current = self._now()
        due = [c for c in self._delayed if c.visible_at <= current]
        for claim in due:
            self._delayed.remove(claim)
            self._ready.append(claim)
        expired = [mid for mid, claim in self._inflight.items() if current - claim.visible_at >= self._idle]
        for message_id in expired:
            claim = self._inflight.pop(message_id)
            self._ready.appendleft(claim)
        if due or expired:
            self._ready = deque(sorted(self._ready, key=lambda c: c.sequence))

    def consume(self, limit: int, block_ms: int = 0) -> list[tuple[str, IngestEvent]]:
        deadline = self._now() + block_ms / 1000.0
        while True:
            with self._lock:
                self._promote()
                taken: list[tuple[str, IngestEvent]] = []
                while self._ready and len(taken) < limit:
                    claim = self._ready.popleft()
                    claim.visible_at = self._now()
                    self._inflight[claim.message_id] = claim
                    taken.append((claim.message_id, claim.event))
                if taken or block_ms == 0 or self._now() >= deadline:
                    return taken
            time.sleep(0.01)

    def ack(self, message_id: str) -> None:
        with self._lock:
            self._inflight.pop(message_id, None)

    def requeue(self, message_id: str, event: IngestEvent, delay_seconds: float) -> None:
        with self._lock:
            self._inflight.pop(message_id, None)
            self._enqueue(event, delay_seconds)

    # -- dead letters ---------------------------------------------------------- #

    def dead_letter(self, message_id: str, event: IngestEvent, error: str) -> None:
        with self._lock:
            self._inflight.pop(message_id, None)
            parked = event.model_copy(update={"last_error": error[:500]})
            self._dlq.append((f"dlq-{len(self._dlq) + 1}", parked))

    def dead_letters(self, limit: int = 100) -> list[tuple[str, IngestEvent]]:
        with self._lock:
            return list(self._dlq[:limit])

    def replay(self, limit: int = 100) -> int:
        with self._lock:
            batch, self._dlq = self._dlq[:limit], self._dlq[limit:]
            for _, event in batch:
                # The attempt counter resets but `event_time` does not: the
                # replayed event still reports the lag the user experienced,
                # which is the honest number for the ingestion-lag histogram.
                self._enqueue(event.model_copy(update={"attempts": 0, "last_error": ""}), 0.0)
            return len(batch)

    # -- observability ---------------------------------------------------------- #

    def depth(self) -> int:
        with self._lock:
            self._promote()
            return len(self._ready) + len(self._delayed)

    def pending(self) -> int:
        with self._lock:
            return len(self._inflight)
