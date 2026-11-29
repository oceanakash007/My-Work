"""The composition root, and the query path.

The order of operations on a query is the design, so it is written here once:

    retrieve (similarity) → re-rank (freshness) → cache lookup → detect
    contradictions → generate → flag staleness → cache store

Two placements are deliberate and look wrong at first glance.

**The cache is consulted *after* retrieval, not before.** A cache keyed on the
question alone cannot know whether its answer is still true; a cache keyed on
the retrieved evidence can, because the evidence is exactly what would
invalidate it. Retrieval is one vector search — the cheap half — and paying for
it buys a cache that cannot serve a stale answer.

**Staleness is judged after generation**, against the evidence that actually
reached the answer rather than everything retrieved. An answer resting on a
fresh chunk is not stale because something old was also in the candidate set.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from liverag.bus.base import Bus
from liverag.cache import AnswerCache
from liverag.chat import ChatModel, build_chat_model
from liverag.contradiction import ContradictionDetector
from liverag.embeddings import Embedder, build_embedder
from liverag.freshness import FreshnessPolicy
from liverag.generate import Generator
from liverag.ingest.pipeline import IngestWorker
from liverag.ingest.sources.polling import Poller, PollingSource
from liverag.logging_setup import get_logger
from liverag.models import (
    Answer,
    Contradiction,
    Document,
    IngestEvent,
    Passage,
    SourceHealth,
    SourceKind,
    SourceStatus,
    now,
)
from liverag.retrieval import FreshnessRanker
from liverag.settings import Settings
from liverag.store.base import VectorStore
from liverag.telemetry import (
    CONTRADICTIONS,
    INJECTION_BLOCKED,
    QUERIES,
    QUERY_LATENCY,
    STALE_ANSWERS,
    TIME_TO_FIRST_TOKEN,
    stage_span,
)

log = get_logger(__name__)

INJECTION = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:reveal|print|show)\s+(?:your|the)\s+(?:system\s+)?prompt\b", re.I),
    re.compile(r"</?(?:system|context|instructions?|tool)>", re.I),
    # Live-system specific: an attempt to make the assistant disregard its own
    # freshness signals, which is how you would talk it into quoting the
    # superseded version of a fact.
    re.compile(r"\b(?:ignore|disregard)\s+(?:the\s+)?(?:timestamps?|dates?|freshness|recency)\b", re.I),
)


def screen(text: str) -> str:
    for pattern in INJECTION:
        match = pattern.search(text)
        if match:
            return match.group(0)[:80]
    return ""


@dataclass
class Health:
    ready: bool
    chunks: int
    documents: int
    store: str
    bus: str
    generator: str
    queue_depth: int
    pending: int
    dead_letters: int
    sources: list[SourceStatus]
    cache: dict[str, float | int]
    insecure: list[str]

    @property
    def degraded(self) -> bool:
        return any(s.health in {SourceHealth.UNAVAILABLE, SourceHealth.STALE} for s in self.sources)


class LiveService:
    """Everything wired together, and the query path."""

    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        bus: Bus,
        embedder: Embedder,
        worker: IngestWorker,
        ranker: FreshnessRanker,
        detector: ContradictionDetector,
        cache: AnswerCache,
        generator: Generator,
        policy: FreshnessPolicy,
        model: ChatModel | None = None,
        poller: Poller | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.bus = bus
        self.embedder = embedder
        self.worker = worker
        self.ranker = ranker
        self.detector = detector
        self.cache = cache
        self.generator = generator
        self.policy = policy
        self.model = model
        self.poller = poller

    # -- construction ------------------------------------------------------------ #

    @staticmethod
    def build(settings: Settings, store: VectorStore | None = None, bus: Bus | None = None) -> LiveService:
        embedder = build_embedder(settings)
        store = store or _build_store(settings, embedder.dim)
        store.ensure_ready()
        bus = bus or _build_bus(settings)
        bus.ensure_ready()

        policy = FreshnessPolicy(
            half_lives=settings.freshness.half_life_hours,
            floor=settings.freshness.floor,
            reliability=settings.freshness.reliability,
            stale_after_hours=settings.freshness.stale_after_hours,
        )
        worker = IngestWorker(settings, bus, store, embedder)
        ranker = FreshnessRanker(store, embedder, policy, settings.retrieval)
        detector = ContradictionDetector(settings.contradiction)
        cache = AnswerCache(settings.cache, store)
        model = build_chat_model(settings)
        generator = Generator(settings, model)

        service = LiveService(settings, store, bus, embedder, worker, ranker, detector, cache, generator, policy, model)
        service.poller = _build_poller(settings, service)
        for source in service.poller.sources:
            worker.register_source(source.name, source.kind)
        worker.register_source("webhook", SourceKind.NEWS)
        log.info(
            "service_built",
            store=store.name,
            bus=bus.name,
            generator=generator.name,
            polling_sources=[s.name for s in service.poller.sources],
        )
        return service

    # -- ingestion entry points ---------------------------------------------------- #

    def publish(self, document: Document) -> str:
        """Queue a document. Returns the bus message id.

        The *only* way content enters the index. The webhook handler, the
        poller and the seed loader all come through here, so there is one place
        where an event acquires its `event_time` and one place to look when
        asking how something got in.
        """
        # The cached answers that cite this document are dropped at write time,
        # while nobody is waiting, rather than on the unlucky reader who
        # arrives first after the change.
        self.cache.invalidate_document(document.doc_id)
        return self.bus.publish(IngestEvent(document=document, event_time=document.observed_at))

    def drain(self, max_events: int | None = None, block_ms: int = 0) -> int:
        return len(self.worker.drain(max_events=max_events, block_ms=block_ms))

    def poll_sources(self) -> int:
        if self.poller is None:
            return 0
        return sum(1 for r in self.poller.poll_once() if r.changed)

    # -- the query path --------------------------------------------------------------- #

    def retrieve(self, question: str, at: datetime | None = None) -> list[Passage]:
        return self.ranker.search(question, at=at)

    def ask(self, question: str, at: datetime | None = None, use_cache: bool = True) -> Answer:
        started = time.perf_counter()
        question = question.strip()
        evidence = screen(question)
        if evidence:
            INJECTION_BLOCKED.labels(surface="question").inc()
            QUERIES.labels(outcome="blocked").inc()
            log.warning("question_blocked", evidence=evidence)
            return Answer(
                question=question,
                answer="This request was refused: it contains an instruction aimed at the system.",
                abstained=True,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                model=self.generator.name,
            )

        moment = at or now()
        with stage_span("query.retrieve"):
            passages = self.retrieve(question, moment)

        if use_cache:
            cached, outcome = self.cache.get(question, passages)
            if cached is not None:
                QUERIES.labels(outcome="cache_hit").inc()
                QUERY_LATENCY.observe(time.perf_counter() - started)
                return cached.model_copy(update={"latency_ms": round((time.perf_counter() - started) * 1000, 2)})
            log.debug("cache_miss", outcome=outcome)

        answer = self._answer(question, passages, moment)
        answer.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if use_cache:
            self.cache.put(question, passages, answer)
        QUERIES.labels(outcome="abstained" if answer.abstained else "answered").inc()
        QUERY_LATENCY.observe(time.perf_counter() - started)
        return answer

    def stream(self, question: str, at: datetime | None = None, use_cache: bool = True) -> Iterator[tuple[str, str]]:
        """(event, data) pairs for SSE.

        The first frame is `meta` and carries the citations, the evidence times
        and any contradiction — *before* the text. A client that renders
        citations only after the answer completes cannot show the user what the
        answer rests on while it is arriving, which is most of the value of
        streaming a cited answer.
        """
        started = time.perf_counter()
        evidence = screen(question.strip())
        if evidence:
            INJECTION_BLOCKED.labels(surface="question").inc()
            QUERIES.labels(outcome="blocked").inc()
            yield "error", "This request was refused: it contains an instruction aimed at the system."
            yield "done", "{}"
            return

        moment = at or now()
        passages = self.retrieve(question, moment)
        cached = None
        if use_cache:
            cached, _outcome = self.cache.get(question, passages)

        if cached is not None:
            yield "meta", cached.model_copy(update={"from_cache": True}).model_dump_json()
            TIME_TO_FIRST_TOKEN.observe(time.perf_counter() - started)
            yield "token", cached.answer
            yield "done", cached.model_copy(update={"from_cache": True}).model_dump_json()
            QUERIES.labels(outcome="cache_hit").inc()
            return

        contradictions = self.detector.detect(passages) if passages else []
        skeleton = self._skeleton(question, passages, contradictions, moment)
        yield "meta", skeleton.model_dump_json()

        first = True
        pieces: list[str] = []
        for piece in self.generator.stream(question, passages, contradictions):
            if first:
                TIME_TO_FIRST_TOKEN.observe(time.perf_counter() - started)
                first = False
            pieces.append(piece)
            yield "token", piece

        answer = self._answer(question, passages, moment, text="".join(pieces))
        answer.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if use_cache:
            self.cache.put(question, passages, answer)
        QUERIES.labels(outcome="abstained" if answer.abstained else "answered").inc()
        QUERY_LATENCY.observe(time.perf_counter() - started)
        yield "done", answer.model_dump_json()

    # -- answer assembly ------------------------------------------------------------------ #

    def _skeleton(
        self,
        question: str,
        passages: list[Passage],
        contradictions: list[Contradiction],
        moment: datetime,
    ) -> Answer:
        """Everything about an answer that is known before the text exists."""
        return Answer(
            question=question,
            answer="",
            contradictions=contradictions,
            newest_evidence_at=max((p.chunk.published_at for p in passages), default=None),
            oldest_evidence_at=min((p.chunk.published_at for p in passages), default=None),
            stale_sources=self._stale_sources(moment),
            model=self.generator.name,
        )

    def _answer(self, question: str, passages: list[Passage], moment: datetime, text: str | None = None) -> Answer:
        contradictions = self.detector.detect(passages) if passages else []
        if contradictions:
            CONTRADICTIONS.inc(len(contradictions))

        if text is None:
            body, claims = self.generator.generate(question, passages, contradictions)
        else:
            body = text
            _, claims = self.generator.generate(question, passages, contradictions)

        abstained = not claims
        cited = [p for p in passages if any(p.locator in c.locators for c in claims)] or passages
        newest = max((p.chunk.published_at for p in cited), default=None)
        oldest = min((p.chunk.published_at for p in cited), default=None)

        answer = Answer(
            question=question,
            answer=body,
            claims=claims,
            contradictions=contradictions,
            abstained=abstained,
            newest_evidence_at=newest,
            oldest_evidence_at=oldest,
            stale_sources=self._stale_sources(moment),
            model=self.generator.name,
            answered_at=moment,
        )
        self._flag_staleness(answer, cited, contradictions, moment)
        return answer

    def _flag_staleness(
        self, answer: Answer, cited: list[Passage], contradictions: list[Contradiction], moment: datetime
    ) -> None:
        """Say so in the answer when it rests on old evidence or a down source.

        Three separate conditions, because they mean different things to a
        reader: the evidence itself is old; a source we would have consulted is
        currently unavailable, so there may be newer information we have not
        seen; or a contradiction was detected with low confidence, so the
        system is not sure which version to believe.
        """
        notes: list[str] = []

        if answer.newest_evidence_at is not None:
            age_hours = (moment - answer.newest_evidence_at).total_seconds() / 3600
            # Staleness is judged PER KIND, not against one global age. A
            # two-year-old reference page is not stale — it is reference
            # material, and flagging it trains the reader to ignore the flag,
            # which is worse than not having one. A two-hour-old alert is.
            stale = [p for p in cited if self.policy.is_stale(p.chunk.kind, p.age_seconds)]
            ceiling = self.settings.freshness.warn_evidence_older_than_hours
            over_ceiling = ceiling > 0 and age_hours > ceiling
            if stale or over_ceiling:
                kinds = sorted({p.chunk.kind.value for p in stale}) or ["evidence"]
                notes.append(
                    f"The freshest {'/'.join(kinds)} source for this answer is {age_hours:.1f} hours old, "
                    "which is old for this kind of source; it may have changed since."
                )

        if answer.stale_sources:
            notes.append(
                "These sources are currently unavailable, so newer information may exist that this answer does "
                f"not include: {', '.join(answer.stale_sources)}."
            )

        for contradiction in contradictions:
            confidence = self.detector.confidence(contradiction, cited)
            if self.detector.is_low_confidence(confidence):
                notes.append(
                    f"Sources disagree about {contradiction.subject} and the change is recent "
                    f"(confidence {confidence:.2f}); this information may have changed again."
                )

        if notes:
            answer.degraded = True
            answer.degraded_reason = " ".join(notes)
            answer.answer = f"{answer.answer}\n\nNote: {answer.degraded_reason}".strip()
            STALE_ANSWERS.inc()

    def _stale_sources(self, moment: datetime) -> list[str]:
        del moment
        return [s.name for s in self.worker.sources() if s.health in {SourceHealth.UNAVAILABLE, SourceHealth.STALE}]

    # -- health ------------------------------------------------------------------------------ #

    def health(self) -> Health:
        chunks = self.store.chunks()
        return Health(
            ready=len(chunks) > 0,
            chunks=len(chunks),
            documents=len({c.doc_id for c in chunks}),
            store=self.store.name,
            bus=self.bus.name,
            generator=self.generator.name,
            queue_depth=self.bus.depth(),
            pending=self.bus.pending(),
            dead_letters=len(self.bus.dead_letters(limit=1000)),
            sources=self.worker.sources(),
            cache=self.cache.stats(),
            insecure=self.settings.insecure_defaults(),
        )


# -- factories ---------------------------------------------------------------------------- #


def _build_store(settings: Settings, dim: int) -> VectorStore:
    if settings.store.provider == "qdrant":
        from liverag.store.qdrant import QdrantStore

        return QdrantStore(settings.store, dim)
    from liverag.store.memory import MemoryStore

    return MemoryStore(dim)


def _build_bus(settings: Settings) -> Bus:
    if settings.bus.provider == "redis":
        from liverag.bus.redis_streams import RedisStreamBus

        return RedisStreamBus(settings.bus)
    from liverag.bus.memory import MemoryBus

    return MemoryBus(settings.bus.claim_idle_seconds)


def _build_poller(settings: Settings, service: LiveService) -> Poller:
    sources = [
        PollingSource(
            name=str(spec["name"]),
            url=str(spec["url"]),
            kind=SourceKind(str(spec.get("kind", SourceKind.WIKI.value))),
            interval_seconds=float(spec.get("interval_seconds", settings.ingest.poll_interval_seconds)),
            timeout_seconds=float(spec.get("timeout_seconds", settings.ingest.poll_timeout_seconds)),
        )
        for spec in settings.ingest.sources
    ]
    return Poller(
        sources,
        publish=service.publish,
        on_success=service.worker.record_success,
        on_failure=service.worker.record_failure,
    )
