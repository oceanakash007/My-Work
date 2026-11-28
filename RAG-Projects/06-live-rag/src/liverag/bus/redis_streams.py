"""Redis Streams as the ingestion bus.

Why Redis Streams and not Kafka
-------------------------------
Kafka is the right answer at a scale this repository is not demonstrating, and
`docs/ARCHITECTURE.md` says where the line is. What this system needs from a
bus is: durable append, consumer groups with per-message acknowledgement, a
visibility timeout so a crashed worker's work is redelivered, and somewhere to
park failures. Redis Streams has all four — `XADD`, `XREADGROUP`, `XACK`,
`XAUTOCLAIM` — in one container that starts in under a second, against Kafka's
broker plus coordination, a JVM, and a partition count someone has to choose
before they know their traffic.

The parts of Kafka this does not get, stated plainly rather than glossed:
partitioned parallelism with ordering guarantees per key, retention measured in
terabytes, replay from an arbitrary offset, and cross-datacentre replication.
If ingestion outgrows one Redis node, those are the reasons to move — and the
`Bus` protocol is four methods wide precisely so that move is a new file rather
than a rewrite.

Consumer-group details that matter
----------------------------------
* **`XAUTOCLAIM`, not `XPENDING` + `XCLAIM`.** The latter needs two round trips
  and races with another consumer doing the same thing.
* **Acknowledge after indexing, never after parsing.** An `XACK` on receipt
  makes the stream a fire-and-forget queue with extra steps.
* **`MAXLEN ~` on publish.** An unbounded stream is a memory leak with a
  delivery guarantee; the approximate form is dramatically cheaper because it
  trims whole nodes.
"""

from __future__ import annotations

import json
from typing import Any

from liverag.logging_setup import get_logger
from liverag.models import IngestEvent
from liverag.settings import BusSettings

log = get_logger(__name__)


class RedisStreamBus:
    """A consumer-group stream with a delay set and a dead-letter stream."""

    name = "redis"

    def __init__(self, settings: BusSettings) -> None:
        import redis

        self._s = settings
        self._redis = redis.Redis.from_url(settings.url, decode_responses=True)
        self._delayed_key = f"{settings.stream}.delayed"

    def ensure_ready(self) -> None:
        import redis

        try:
            # mkstream=True so the group can be created before the first event;
            # otherwise a worker started before the first publish fails and a
            # restart loop hides the real state of the system.
            self._redis.xgroup_create(self._s.stream, self._s.group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def close(self) -> None:
        self._redis.close()

    # -- producing -------------------------------------------------------------- #

    def publish(self, event: IngestEvent) -> str:
        return str(
            self._redis.xadd(
                self._s.stream,
                {"event": json.dumps(event.dump())},
                maxlen=self._s.max_stream_length,
                approximate=True,
            )
        )

    # -- consuming --------------------------------------------------------------- #

    def consume(self, limit: int, block_ms: int = 0) -> list[tuple[str, IngestEvent]]:
        self._promote_delayed()
        claimed = self._autoclaim(limit)
        if len(claimed) >= limit:
            return claimed

        response: Any = self._redis.xreadgroup(
            self._s.group,
            self._s.consumer,
            {self._s.stream: ">"},
            count=limit - len(claimed),
            block=block_ms or None,
        )
        for _stream, messages in response or []:
            for message_id, fields in messages:
                event = _decode(message_id, fields)
                if event is not None:
                    claimed.append((str(message_id), event))
        return claimed

    def _autoclaim(self, limit: int) -> list[tuple[str, IngestEvent]]:
        """Take over messages another consumer claimed and never acknowledged."""
        idle_ms = int(self._s.claim_idle_seconds * 1000)
        try:
            _next, messages, _deleted = self._redis.xautoclaim(
                self._s.stream, self._s.group, self._s.consumer, min_idle_time=idle_ms, count=limit
            )
        except Exception as exc:  # pragma: no cover - server-version dependent
            log.warning("xautoclaim_failed", error=str(exc)[:200])
            return []
        out = []
        for message_id, fields in messages or []:
            event = _decode(message_id, fields)
            if event is not None:
                out.append((str(message_id), event))
        return out

    def ack(self, message_id: str) -> None:
        self._redis.xack(self._s.stream, self._s.group, message_id)

    # -- retries ------------------------------------------------------------------ #

    def requeue(self, message_id: str, event: IngestEvent, delay_seconds: float) -> None:
        """Park in a sorted set scored by due-time, then acknowledge the original.

        Redis Streams has no native delayed delivery. Re-adding immediately
        would spin the retry loop as fast as the consumer can read, which turns
        a transient failure into a CPU-bound outage — the backoff has to live
        somewhere, and a ZSET keyed on due-time is the cheapest place.
        """
        import time as _time

        self._redis.zadd(self._delayed_key, {json.dumps(event.dump()): _time.time() + max(0.0, delay_seconds)})
        self.ack(message_id)

    def _promote_delayed(self) -> None:
        import time as _time

        due: Any = self._redis.zrangebyscore(self._delayed_key, "-inf", _time.time(), start=0, num=self._s.batch_size)
        for raw in due or []:
            payload = raw if isinstance(raw, str) else str(raw)
            # Removed before re-publishing: the other order can double-deliver
            # if the process dies between the two commands.
            if self._redis.zrem(self._delayed_key, payload):
                self._redis.xadd(self._s.stream, {"event": payload}, maxlen=self._s.max_stream_length, approximate=True)

    # -- dead letters --------------------------------------------------------------- #

    def dead_letter(self, message_id: str, event: IngestEvent, error: str) -> None:
        parked = event.model_copy(update={"last_error": error[:500]})
        self._redis.xadd(self._s.dead_letter_stream, {"event": json.dumps(parked.dump())})
        self.ack(message_id)

    def dead_letters(self, limit: int = 100) -> list[tuple[str, IngestEvent]]:
        entries: Any = self._redis.xrange(self._s.dead_letter_stream, count=limit)
        out = []
        for message_id, fields in entries or []:
            event = _decode(message_id, fields)
            if event is not None:
                out.append((str(message_id), event))
        return out

    def replay(self, limit: int = 100) -> int:
        replayed = 0
        for message_id, event in self.dead_letters(limit):
            self.publish(event.model_copy(update={"attempts": 0, "last_error": ""}))
            self._redis.xdel(self._s.dead_letter_stream, message_id)
            replayed += 1
        return replayed

    # -- observability ---------------------------------------------------------------- #

    def depth(self) -> int:
        """Undelivered entries, plus anything waiting out a retry backoff.

        `XLEN` is the wrong number and an inviting one: it counts every entry
        still in the stream, delivered or not, so a healthy consumer that has
        processed a million messages reports a queue depth of a million until
        trimming catches up. The backlog is the consumer group's *lag* —
        `XINFO GROUPS` since Redis 7.0 — and where that is unavailable it is
        `XLEN` minus the entries the group has read.
        """
        delayed = int(self._redis.zcard(self._delayed_key))
        try:
            groups: Any = self._redis.xinfo_groups(self._s.stream)
        except Exception:  # pragma: no cover - stream or group not created yet
            return int(self._redis.xlen(self._s.stream)) + delayed
        for group in groups or []:
            if group.get("name") != self._s.group:
                continue
            lag = group.get("lag")
            if lag is not None:
                return int(lag) + delayed
            # Older servers: entries-read is exact until the stream is trimmed,
            # and after trimming it errs high rather than reporting zero.
            read = int(group.get("entries-read") or 0)
            return max(0, int(self._redis.xlen(self._s.stream)) - read) + delayed
        return int(self._redis.xlen(self._s.stream)) + delayed

    def pending(self) -> int:
        try:
            summary: Any = self._redis.xpending(self._s.stream, self._s.group)
        except Exception:  # pragma: no cover - no group yet
            return 0
        return int(summary["pending"]) if summary else 0


def _decode(message_id: Any, fields: dict[str, str]) -> IngestEvent | None:
    """Parse one message, treating a bad payload as data rather than a crash.

    A single malformed entry — a hand-written `XADD` during debugging, a
    truncated write — must not stop the consumer. It is logged and skipped;
    the alternative is a poison message that halts ingestion for everything.
    """
    try:
        return IngestEvent.model_validate(json.loads(fields["event"]))
    except Exception as exc:
        log.warning("undecodable_bus_message", message_id=str(message_id), error=str(exc)[:200])
        return None
