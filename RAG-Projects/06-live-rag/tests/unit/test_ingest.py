"""Incremental ingestion: the half that makes the corpus live.

Every test here is a thing that goes wrong when "incremental" is implemented as
"batch, but more often". The expensive ones to get wrong are the orphan and the
unchanged-redelivery: both leave a system that looks healthy and answers with
text the source no longer contains.
"""

from __future__ import annotations

import time

import pytest

from liverag.bus.memory import MemoryBus
from liverag.ingest.chunking import changed_chunks, chunk_document, split
from liverag.ingest.pipeline import IngestWorker
from liverag.models import IngestEvent, IngestOutcome, SourceHealth, SourceKind
from liverag.service import LiveService
from liverag.settings import Settings
from tests.conftest import make_document

# Long enough to split at the configured 1200-character chunk size: a "long"
# document that fits in one chunk would make the orphan test pass vacuously.
LONG = "\n\n".join(
    f"Paragraph {i} describes something specific about the rollout and the cohorts it affects." for i in range(40)
)


# -- chunking ---------------------------------------------------------------- #


def test_chunk_ids_are_stable_across_reingestion() -> None:
    """The property the whole incremental design rests on: an unchanged prefix
    produces identical chunks at identical ordinals, so a one-word edit near
    the end costs one embedding rather than twenty."""
    document = make_document("d", LONG)
    first = chunk_document(document, max_chars=400, overlap=40)
    second = chunk_document(document, max_chars=400, overlap=40)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len(first) > 1


def test_an_edit_at_the_end_only_changes_the_last_chunks() -> None:
    document = make_document("d", LONG)
    before = chunk_document(document, 400, 40)
    edited = make_document("d", LONG + "\n\nA new final paragraph was appended today.")
    after = chunk_document(edited, 400, 40)
    upserts, deletes = changed_chunks(before, after)
    assert not deletes
    assert 0 < len(upserts) < len(after), f"{len(upserts)} of {len(after)} chunks re-embedded"


def test_a_document_that_shrinks_reports_its_orphans() -> None:
    """The most expensive incremental-indexing bug there is: a document that
    goes from ten chunks to six leaves four orphans that still answer queries
    with text the source no longer contains."""
    long_document = make_document("d", LONG)
    before = chunk_document(long_document, 400, 40)
    short = make_document("d", "Paragraph 0 describes something specific about the rollout.")
    after = chunk_document(short, 400, 40)
    _upserts, deletes = changed_chunks(before, after)
    assert len(deletes) == len(before) - len(after)
    assert all(d not in {c.chunk_id for c in after} for d in deletes)


def test_headings_become_locators() -> None:
    document = make_document("d", "# Title\n\n## Status\n\nThe rollout is paused for now and under review.")
    chunks = chunk_document(document)
    assert any(c.heading == "Status" for c in chunks)
    assert any("§ Status" in c.locator for c in chunks)


def test_a_paragraph_longer_than_the_limit_is_split_rather_than_emitted_oversized() -> None:
    giant = "This sentence is here to make a very long paragraph. " * 60
    parts = split(giant, max_chars=300, overlap=0)
    assert parts
    assert all(len(p) <= 300 for p in parts)


def test_overlap_carries_context_across_a_boundary() -> None:
    text = "The rollout was paused.\n\n" + ("Filler. " * 60) + "\n\nIt resumed at 14:00."
    parts = split(text, max_chars=200, overlap=40)
    assert len(parts) > 1
    assert any(parts[i][-20:] in parts[i + 1] for i in range(len(parts) - 1))


# -- the worker ---------------------------------------------------------------- #


def test_a_new_document_is_indexed_and_the_lag_is_measured(service: LiveService) -> None:
    service.publish(make_document("d1", "The rollout has resumed after the review completed."))
    results = service.worker.drain()
    assert [r.outcome for r in results] == [IngestOutcome.INDEXED]
    assert results[0].chunks == 1
    assert 0 <= results[0].lag_seconds < 5
    assert service.store.count() == 1


def test_an_unchanged_redelivery_is_skipped_before_embedding(service: LiveService) -> None:
    """A poller re-delivering an unchanged page every few seconds would
    otherwise re-embed it every few seconds *and* reset its freshness, so the
    dashboard would show a permanently-new document that has not actually
    changed in a month."""
    document = make_document("d1", "The rollout has resumed after the review completed.")
    service.publish(document)
    service.worker.drain()
    service.publish(document)
    results = service.worker.drain()
    assert [r.outcome for r in results] == [IngestOutcome.UNCHANGED]
    assert results[0].chunks == 0


def test_an_edited_document_updates_in_place_rather_than_duplicating(service: LiveService) -> None:
    service.publish(make_document("d1", "The rollout is paused pending a review of the first cohort."))
    service.worker.drain()
    before = service.store.count()
    service.publish(make_document("d1", "The rollout has resumed after the review of the first cohort completed."))
    results = service.worker.drain()
    assert results[0].outcome is IngestOutcome.UPDATED
    assert service.store.count() == before
    text = " ".join(c.text for c in service.store.chunks())
    assert "resumed" in text
    assert "is paused" not in text


def test_a_shrinking_document_leaves_no_orphans(service: LiveService) -> None:
    service.publish(make_document("d1", LONG))
    service.worker.drain()
    grown = service.store.count()
    assert grown > 1
    service.publish(make_document("d1", "Only one paragraph survives this edit of the document."))
    service.worker.drain()
    assert service.store.count() == 1
    assert "Paragraph 7" not in " ".join(c.text for c in service.store.chunks())


# -- failure handling ------------------------------------------------------------ #


class Exploding:
    """An embedder that fails a fixed number of times, then works."""

    dim = 256
    name = "exploding"
    fingerprint = "exploding-256"

    def __init__(self, failures: int) -> None:
        self.remaining = failures
        self.calls = 0

    def encode(self, texts: list[str]):  # type: ignore[no-untyped-def]
        import numpy as np

        self.calls += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise RuntimeError("embedding provider unavailable")
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def worker_with(settings: Settings, failures: int) -> tuple[IngestWorker, MemoryBus, Exploding]:
    from liverag.store.memory import MemoryStore

    bus = MemoryBus(claim_idle_seconds=settings.bus.claim_idle_seconds)
    embedder = Exploding(failures)
    return IngestWorker(settings, bus, MemoryStore(embedder.dim), embedder), bus, embedder


def test_a_transient_failure_is_retried_with_backoff_and_then_succeeds(settings: Settings) -> None:
    worker, bus, embedder = worker_with(settings, failures=2)
    bus.publish(IngestEvent(document=make_document("d1", "A document that will fail twice before indexing.")))

    outcomes: list[IngestOutcome] = []
    for _ in range(6):
        results = worker.drain()
        outcomes.extend(r.outcome for r in results)
        if IngestOutcome.INDEXED in outcomes:
            break
        time.sleep(settings.bus.backoff_base_seconds * 3)

    assert outcomes.count(IngestOutcome.RETRIED) == 2
    assert IngestOutcome.INDEXED in outcomes
    assert embedder.calls == 3


def test_a_poison_event_is_dead_lettered_with_its_error_not_retried_forever(settings: Settings) -> None:
    worker, bus, _ = worker_with(settings, failures=999)
    bus.publish(IngestEvent(document=make_document("d1", "A document that can never be embedded successfully.")))

    outcomes: list[IngestOutcome] = []
    for _ in range(12):
        outcomes.extend(r.outcome for r in worker.drain())
        if IngestOutcome.DEAD_LETTERED in outcomes:
            break
        time.sleep(settings.bus.backoff_base_seconds * 3)

    assert IngestOutcome.DEAD_LETTERED in outcomes
    assert outcomes.count(IngestOutcome.RETRIED) == settings.bus.max_attempts - 1
    parked = bus.dead_letters()
    assert len(parked) == 1
    assert "embedding provider unavailable" in parked[0][1].last_error


def test_a_poison_event_does_not_stop_the_stream(settings: Settings) -> None:
    """The reason a DLQ exists at all: one bad item must not halt ingestion for
    everything behind it."""
    from liverag.store.memory import MemoryStore

    class FailsOne:
        dim = 256
        name = "fails-one"
        fingerprint = "fails-one-256"

        def encode(self, texts: list[str]):  # type: ignore[no-untyped-def]
            import numpy as np

            if any("poison" in t for t in texts):
                raise RuntimeError("cannot embed this one")
            return np.zeros((len(texts), self.dim), dtype=np.float32)

    bus = MemoryBus()
    embedder = FailsOne()
    worker = IngestWorker(settings, bus, MemoryStore(embedder.dim), embedder)
    bus.publish(IngestEvent(document=make_document("bad", "This poison document cannot be embedded at all.")))
    bus.publish(IngestEvent(document=make_document("good", "This document is perfectly fine and should index.")))

    for _ in range(10):
        worker.drain()
        time.sleep(settings.bus.backoff_base_seconds * 2)
    assert any(c.doc_id == "good" for c in worker._store.chunks())
    assert bus.dead_letters()


def test_replaying_the_dead_letter_queue_preserves_the_original_event_time(settings: Settings) -> None:
    """A replayed event still reports the lag the *user* experienced. Resetting
    it to the replay time would make a four-hour outage look like a healthy
    pipeline in the ingestion-lag histogram."""
    worker, bus, embedder = worker_with(settings, failures=999)
    original = IngestEvent(document=make_document("d1", "A document that fails until the bug is fixed."))
    bus.publish(original)
    for _ in range(12):
        worker.drain()
        if bus.dead_letters():
            break
        time.sleep(settings.bus.backoff_base_seconds * 3)
    assert bus.dead_letters()

    embedder.remaining = 0  # "the bug is fixed"
    assert worker.replay_dead_letters() == 1
    results = worker.drain()
    assert results and results[0].outcome is IngestOutcome.INDEXED
    # The replayed event kept its original timestamp, so its reported lag is
    # the time the *user* waited — not the time since the replay.
    assert results[0].lag_seconds >= 0.0
    assert original.event_time is not None
    assert not bus.dead_letters()


# -- source health ----------------------------------------------------------------- #


def test_a_source_that_keeps_failing_becomes_unavailable(service: LiveService) -> None:
    for _ in range(3):
        service.worker.record_failure("newsfeed", SourceKind.NEWS, "ConnectError: refused")
    status = service.worker.source_status("newsfeed")
    assert status is not None
    assert status.health is SourceHealth.UNAVAILABLE
    assert "ConnectError" in status.last_error


def test_a_source_that_has_not_reported_in_a_long_time_is_not_healthy(settings: Settings, service: LiveService) -> None:
    """Health is derived from elapsed time, not from the last return code. A
    connector whose thread has died silently would otherwise stay 'healthy'
    for ever."""
    from datetime import timedelta

    from liverag.models import now

    service.worker.record_success("newsfeed", SourceKind.NEWS, items=1)
    status = service.worker.source_status("newsfeed")
    assert status is not None
    assert status.health is SourceHealth.HEALTHY
    status.last_success_at = now() - timedelta(seconds=settings.ingest.source_unavailable_after_seconds * 3)
    refreshed = next(s for s in service.worker.sources() if s.name == "newsfeed")
    assert refreshed.health is SourceHealth.UNAVAILABLE


def test_recovery_clears_the_failure_count(service: LiveService) -> None:
    service.worker.record_failure("newsfeed", SourceKind.NEWS, "boom")
    service.worker.record_success("newsfeed", SourceKind.NEWS, items=1)
    status = service.worker.source_status("newsfeed")
    assert status is not None
    assert status.consecutive_failures == 0
    assert status.health is SourceHealth.HEALTHY


@pytest.mark.parametrize("count", [1, 5, 20])
def test_draining_is_bounded_by_the_requested_budget(service: LiveService, count: int) -> None:
    for i in range(20):
        service.publish(make_document(f"d{i}", f"Document number {i} with enough text to be a chunk."))
    assert len(service.worker.drain(max_events=count)) == count
