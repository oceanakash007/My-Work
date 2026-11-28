"""The ingestion bus protocol.

A queue is what makes ingestion *incremental*. Without one, a webhook handler
must embed and upsert inline — so the source's delivery timeout becomes our
embedding latency, a slow model turns into dropped deliveries, and there is
nowhere for a failed item to wait while someone fixes the bug that failed it.

The protocol is deliberately small, and every method on it exists because the
dead-letter story needs it:

* `publish` — accept an event and return immediately.
* `consume` — claim a batch, with a visibility timeout so a crashed worker's
  work is redelivered rather than lost.
* `ack` — the event is durably indexed. Only then.
* `dead_letter` — this event has failed enough times; park it with its error.
* `dead_letters` / `replay` — read the parked events and put them back, which
  is the operation `docs/OPERATIONS.md` describes after a processing bug is
  fixed. Replay preserves the original `event_time`, so a replayed event still
  reports the lag the user actually experienced.
* `depth` / `pending` — queue depth and claimed-but-unacknowledged count, the
  two numbers that say whether consumers are keeping up.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from liverag.models import IngestEvent


@runtime_checkable
class Bus(Protocol):
    @property
    def name(self) -> str: ...

    def ensure_ready(self) -> None: ...

    def publish(self, event: IngestEvent) -> str:
        """Enqueue and return the bus's own message id."""
        ...

    def consume(self, limit: int, block_ms: int = 0) -> list[tuple[str, IngestEvent]]:
        """Claim up to `limit` events. Unacknowledged claims become visible again."""
        ...

    def ack(self, message_id: str) -> None: ...

    def requeue(self, message_id: str, event: IngestEvent, delay_seconds: float) -> None:
        """Return an event for another attempt after a backoff."""
        ...

    def dead_letter(self, message_id: str, event: IngestEvent, error: str) -> None: ...

    def dead_letters(self, limit: int = 100) -> list[tuple[str, IngestEvent]]: ...

    def replay(self, limit: int = 100) -> int:
        """Move parked events back to the main stream. Returns how many."""
        ...

    def depth(self) -> int: ...

    def pending(self) -> int: ...

    def close(self) -> None: ...
