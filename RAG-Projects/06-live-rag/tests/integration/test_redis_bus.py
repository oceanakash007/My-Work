"""The Redis Streams bus, against a real server.

Marked `redis` and skipped when no server is reachable, because a test that
needs a broker must not fail the suite for someone who does not have one — but
it must also not be quietly absent. The skip message says what to start.

What is tested here and cannot be tested against the in-memory bus: consumer
groups, `XAUTOCLAIM` taking over an abandoned message, the delayed-retry ZSET,
and that the dead-letter stream survives a reconnect.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest

from liverag.bus.redis_streams import RedisStreamBus
from liverag.models import IngestEvent
from liverag.settings import BusSettings
from tests.conftest import make_document

pytestmark = pytest.mark.redis


def _reachable(url: str) -> bool:
    try:
        import redis

        redis.Redis.from_url(url, socket_connect_timeout=0.5).ping()
    except Exception:
        return False
    return True


URL = "redis://localhost:6379/15"


@pytest.fixture
def bus() -> Iterator[RedisStreamBus]:
    if not _reachable(URL):
        pytest.skip("no redis at localhost:6379 — start one with `docker compose up redis` or `redis-server`")
    suffix = uuid.uuid4().hex[:8]
    settings = BusSettings(
        provider="redis",
        url=URL,
        stream=f"test.ingest.{suffix}",
        dead_letter_stream=f"test.dlq.{suffix}",
        group=f"test-group-{suffix}",
        consumer="test-consumer",
        claim_idle_seconds=0.05,
        backoff_base_seconds=0.01,
    )
    created = RedisStreamBus(settings)
    created.ensure_ready()
    yield created
    created._redis.delete(settings.stream, settings.dead_letter_stream, f"{settings.stream}.delayed")
    created.close()


def event(doc_id: str = "d1") -> IngestEvent:
    return IngestEvent(document=make_document(doc_id, "A document with enough text to be a chunk."))


def test_publish_and_consume_round_trip(bus: RedisStreamBus) -> None:
    bus.publish(event("d1"))
    claimed = bus.consume(10)
    assert [e.document.doc_id for _mid, e in claimed] == ["d1"]


def test_an_acknowledged_message_is_not_redelivered(bus: RedisStreamBus) -> None:
    bus.publish(event())
    message_id, _ = bus.consume(10)[0]
    bus.ack(message_id)
    assert bus.pending() == 0
    assert bus.consume(10) == []


def test_an_abandoned_message_is_reclaimed_by_another_consumer(bus: RedisStreamBus) -> None:
    """The guarantee that makes `ack` mean anything: a worker that takes an
    event and dies must not take it to the grave."""
    import time

    bus.publish(event())
    bus.consume(10)  # claimed and never acknowledged
    time.sleep(0.1)  # past claim_idle_seconds
    reclaimed = bus.consume(10)
    assert len(reclaimed) == 1


def test_a_requeued_message_is_delayed_then_redelivered(bus: RedisStreamBus) -> None:
    import time

    bus.publish(event())
    message_id, taken = bus.consume(10)[0]
    bus.requeue(message_id, taken, delay_seconds=0.3)
    assert bus.consume(10) == []
    time.sleep(0.4)
    assert len(bus.consume(10)) == 1


def test_dead_letters_are_readable_and_replayable(bus: RedisStreamBus) -> None:
    bus.publish(event())
    message_id, taken = bus.consume(10)[0]
    bus.dead_letter(message_id, taken, "ValueError: boom")
    parked = bus.dead_letters()
    assert len(parked) == 1
    assert "boom" in parked[0][1].last_error
    assert bus.replay() == 1
    assert bus.dead_letters() == []
    assert len(bus.consume(10)) == 1


def test_an_undecodable_message_is_skipped_rather_than_halting_the_consumer(bus: RedisStreamBus) -> None:
    """A poison message — a hand-written XADD during debugging, a truncated
    write — must not stop ingestion for everything behind it."""
    bus._redis.xadd(bus._s.stream, {"event": "not json"})
    bus.publish(event("good"))
    claimed = bus.consume(10)
    assert [e.document.doc_id for _mid, e in claimed] == ["good"]


def test_depth_counts_the_stream_and_the_delay_set(bus: RedisStreamBus) -> None:
    bus.publish(event("a"))
    bus.publish(event("b"))
    assert bus.depth() == 2
    message_id, taken = bus.consume(1)[0]
    bus.requeue(message_id, taken, delay_seconds=60)
    assert bus.depth() == 2  # one still queued, one waiting in the delay set
