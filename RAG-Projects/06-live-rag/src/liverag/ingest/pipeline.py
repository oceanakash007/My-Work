"""The ingestion worker: bus → chunk → embed → upsert, with retries and a DLQ.

This is the piece that makes the corpus live, and its contract is exactly three
sentences long:

1. An event is acknowledged **only after** its chunks are queryable. Anything
   else makes the queue a fire-and-forget pipe with extra latency.
2. A failure is retried with exponential backoff, and after a bounded number of
   attempts it is **parked with its error**, not dropped and not retried
   forever. A poison event must not stop the stream.
3. The lag measured is from the **source's** event time, through every retry,
   to the upsert — because that is the number a user experiences, and a stage
   timing does not include the twenty seconds an event spent waiting for a
   backoff.

Unchanged content is detected and skipped before embedding. That is not a micro
-optimisation: a polling connector that re-ingests an unchanged wiki page every
five seconds would otherwise re-embed it every five seconds *and* reset its
`ingested_at`, so the freshness dashboard would show a permanently-new document
that has not changed in a month.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

from liverag.bus.base import Bus
from liverag.embeddings import Embedder
from liverag.ingest.chunking import changed_chunks, chunk_document
from liverag.logging_setup import get_logger
from liverag.models import (
    Chunk,
    Document,
    IngestEvent,
    IngestOutcome,
    IngestResult,
    SourceHealth,
    SourceKind,
    SourceStatus,
    now,
)
from liverag.settings import Settings
from liverag.store.base import VectorStore
from liverag.telemetry import (
    CHUNKS_INDEXED,
    CONSUMER_LAG,
    DEAD_LETTERED,
    INGEST_EVENTS,
    INGEST_LAG,
    INGEST_STAGE,
    QUEUE_DEPTH,
    RETRIES,
    SOURCE_AGE,
    SOURCE_HEALTH,
    stage_span,
)

log = get_logger(__name__)

_HEALTH_VALUE = {
    SourceHealth.HEALTHY: 1.0,
    SourceHealth.DEGRADED: 0.5,
    SourceHealth.STALE: 0.25,
    SourceHealth.UNAVAILABLE: 0.0,
}


@dataclass
class DocumentState:
    """What we last indexed for a document, so the next version is a diff."""

    fingerprint: str
    chunks: list[Chunk] = field(default_factory=list)


class IngestWorker:
    """Consumes the bus and keeps the index current."""

    def __init__(
        self,
        settings: Settings,
        bus: Bus,
        store: VectorStore,
        embedder: Embedder,
        clock: object = None,
    ) -> None:
        self._s = settings
        self._bus = bus
        self._store = store
        self._embedder = embedder
        self._clock = clock
        self._state: dict[str, DocumentState] = {}
        self._sources: dict[str, SourceStatus] = {}

    # -- source registry -------------------------------------------------------- #

    def register_source(self, name: str, kind: SourceKind) -> SourceStatus:
        status = self._sources.setdefault(name, SourceStatus(name=name, kind=kind))
        self._publish_source_metrics(status)
        return status

    def source_status(self, name: str) -> SourceStatus | None:
        return self._sources.get(name)

    def sources(self) -> list[SourceStatus]:
        for status in self._sources.values():
            self._refresh_health(status)
        return sorted(self._sources.values(), key=lambda s: s.name)

    def _refresh_health(self, status: SourceStatus) -> None:
        """Health is derived from *elapsed time*, not from the last return code.

        A connector that succeeded ten minutes ago and has not been scheduled
        since is not healthy, and a status that only changes on failure would
        report it as healthy for ever. This is the check that catches a poller
        whose thread has died silently.
        """
        age = status.age_seconds(self._now())
        limit = self._s.ingest.source_unavailable_after_seconds
        if status.consecutive_failures >= 3 or (age is not None and age > limit * 2):
            status.health = SourceHealth.UNAVAILABLE
        elif status.consecutive_failures or (age is not None and age > limit):
            status.health = SourceHealth.DEGRADED if status.consecutive_failures else SourceHealth.STALE
        elif age is None:
            status.health = SourceHealth.DEGRADED  # registered but never succeeded
        else:
            status.health = SourceHealth.HEALTHY
        self._publish_source_metrics(status)

    def _publish_source_metrics(self, status: SourceStatus) -> None:
        SOURCE_HEALTH.labels(source=status.name, kind=status.kind.value).set(_HEALTH_VALUE[status.health])
        age = status.age_seconds(self._now())
        if age is not None:
            SOURCE_AGE.labels(source=status.name).set(age)

    def record_success(self, name: str, kind: SourceKind, items: int = 0) -> None:
        status = self.register_source(name, kind)
        status.last_success_at = self._now()
        status.last_attempt_at = status.last_success_at
        status.consecutive_failures = 0
        status.last_error = ""
        status.items_ingested += items
        self._refresh_health(status)

    def record_failure(self, name: str, kind: SourceKind, error: str) -> None:
        status = self.register_source(name, kind)
        status.last_attempt_at = self._now()
        status.consecutive_failures += 1
        status.last_error = error[:300]
        self._refresh_health(status)
        log.warning("source_failed", source=name, failures=status.consecutive_failures, error=error[:200])

    def _now(self) -> datetime:
        """Injected so tests can drive source-health ageing without sleeping."""
        clock = self._clock
        return clock() if callable(clock) else now()

    # -- the loop ---------------------------------------------------------------- #

    def drain(self, max_events: int | None = None, block_ms: int = 0) -> list[IngestResult]:
        """Process everything currently available. Returns one result per event.

        Used by the tests and by `lr ingest --once`; `run_forever` is this in a
        loop. Keeping the single pass separately callable is what makes the
        pipeline testable without threads.
        """
        results: list[IngestResult] = []
        budget = max_events if max_events is not None else 10_000
        while budget > 0:
            batch = self._bus.consume(min(self._s.bus.batch_size, budget), block_ms=block_ms)
            if not batch:
                break
            for message_id, event in batch:
                results.append(self.process(message_id, event))
                budget -= 1
            block_ms = 0  # only block on the first read of a drain
        QUEUE_DEPTH.labels(stream=self._s.bus.stream).set(self._bus.depth())
        CONSUMER_LAG.labels(stream=self._s.bus.stream).set(self._bus.pending())
        return results

    def run_forever(self, stop: object = None) -> None:  # pragma: no cover - exercised by the demo
        while not (callable(stop) and stop()):
            self.drain(block_ms=self._s.bus.block_ms)

    # -- one event ----------------------------------------------------------------- #

    def process(self, message_id: str, event: IngestEvent) -> IngestResult:
        document = event.document
        source = document.source
        try:
            with stage_span("ingest.process", source=source, doc_id=document.doc_id):
                result = self._index(document, event)
        except Exception as exc:
            return self._fail(message_id, event, exc)

        self._bus.ack(message_id)
        lag = event.lag_seconds(self._now())
        INGEST_LAG.labels(source=source).observe(lag)
        INGEST_EVENTS.labels(source=source, outcome=result.outcome.value).inc()
        self.record_success(source, document.kind, items=1)
        result.lag_seconds = round(lag, 4)
        log.info(
            "ingested",
            source=source,
            doc_id=document.doc_id,
            outcome=result.outcome.value,
            chunks=result.chunks,
            lag_seconds=result.lag_seconds,
        )
        return result

    def _index(self, document: Document, event: IngestEvent) -> IngestResult:
        del event
        previous = self._state.get(document.doc_id)
        # Unchanged content is detected *before* embedding. A poller that
        # re-delivers an unchanged page every few seconds would otherwise
        # re-embed it every few seconds and reset its freshness, so the
        # dashboard would show a document that is permanently new and has not
        # actually changed in a month.
        if previous is not None and previous.fingerprint == document.fingerprint:
            return IngestResult(outcome=IngestOutcome.UNCHANGED, doc_id=document.doc_id, chunks=0)

        started = time.perf_counter()
        chunks = chunk_document(document, self._s.ingest.max_chunk_chars, self._s.ingest.chunk_overlap_chars)
        INGEST_STAGE.labels(stage="chunk").observe(time.perf_counter() - started)
        if not chunks:
            return IngestResult(outcome=IngestOutcome.UNCHANGED, doc_id=document.doc_id, detail="no text")

        upserts, deletes = changed_chunks(previous.chunks if previous else [], chunks)

        if deletes:
            # Deleting the whole document and re-adding would be simpler and
            # would make every edit a full re-index. Only the orphans go.
            removed = self._delete_ids(document.doc_id, deletes)
            log.debug("orphans_removed", doc_id=document.doc_id, removed=removed)

        if upserts:
            started = time.perf_counter()
            vectors = self._embedder.encode([f"{c.title}\n{c.heading}\n{c.text}" for c in upserts])
            INGEST_STAGE.labels(stage="embed").observe(time.perf_counter() - started)
            started = time.perf_counter()
            self._store.upsert(upserts, vectors)
            INGEST_STAGE.labels(stage="upsert").observe(time.perf_counter() - started)
            CHUNKS_INDEXED.labels(source=document.source).inc(len(upserts))

        self._state[document.doc_id] = DocumentState(fingerprint=document.fingerprint, chunks=chunks)
        outcome = IngestOutcome.UPDATED if previous is not None else IngestOutcome.INDEXED
        return IngestResult(
            outcome=outcome,
            doc_id=document.doc_id,
            chunks=len(upserts),
            detail=f"{len(upserts)} upserted, {len(deletes)} orphan(s) removed",
        )

    def _delete_ids(self, doc_id: str, chunk_ids: list[str]) -> int:
        """Remove specific chunks.

        `VectorStore` only offers delete-by-document, because per-id deletion
        varies across backends and document-scoped deletion is the operation
        every one of them has. Removing and re-adding the survivors is the
        portable way to express it, and it is rare: it happens only when a
        document *shrinks*.
        """
        state = self._state.get(doc_id)
        surviving = [c for c in (state.chunks if state is not None else []) if c.chunk_id not in chunk_ids]
        removed = self._store.delete_document(doc_id)
        if surviving:
            vectors = self._embedder.encode([f"{c.title}\n{c.heading}\n{c.text}" for c in surviving])
            self._store.upsert(surviving, vectors)
        return removed

    def _fail(self, message_id: str, event: IngestEvent, exc: Exception) -> IngestResult:
        source = event.document.source
        attempts = event.attempts + 1
        error = f"{type(exc).__name__}: {exc}"
        self.record_failure(source, event.document.kind, error)

        if attempts >= self._s.bus.max_attempts:
            self._bus.dead_letter(message_id, event.model_copy(update={"attempts": attempts}), error)
            DEAD_LETTERED.labels(source=source).inc()
            INGEST_EVENTS.labels(source=source, outcome=IngestOutcome.DEAD_LETTERED.value).inc()
            log.error(
                "dead_lettered", source=source, doc_id=event.document.doc_id, attempts=attempts, error=error[:200]
            )
            return IngestResult(outcome=IngestOutcome.DEAD_LETTERED, doc_id=event.document.doc_id, detail=error[:300])

        delay = min(self._s.bus.backoff_base_seconds * (2 ** (attempts - 1)), self._s.bus.backoff_max_seconds)
        self._bus.requeue(message_id, event.model_copy(update={"attempts": attempts, "last_error": error[:500]}), delay)
        RETRIES.labels(source=source).inc()
        INGEST_EVENTS.labels(source=source, outcome=IngestOutcome.RETRIED.value).inc()
        log.warning("ingest_retry", source=source, doc_id=event.document.doc_id, attempt=attempts, delay=delay)
        return IngestResult(
            outcome=IngestOutcome.RETRIED, doc_id=event.document.doc_id, detail=f"attempt {attempts}: {error[:200]}"
        )

    # -- admin ------------------------------------------------------------------------ #

    def replay_dead_letters(self, limit: int = 100) -> int:
        count = self._bus.replay(limit)
        log.info("dead_letters_replayed", count=count)
        return count

    def known_documents(self) -> int:
        return len(self._state)
