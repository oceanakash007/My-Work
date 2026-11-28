"""The composition root: one object that owns the built graph and answers questions.

Everything expensive happens once, here, at construction: the graph is loaded,
the entity-link index is built, the chunk index is loaded and fingerprint-
checked, and the community summaries are embedded lazily on first global
query. A service that rebuilt any of those per request would be correct and
unusably slow, and the mistake is easy to make because each piece is cheap on
a 40-entity graph.

Also here: input screening. A knowledge-graph system has the same
prompt-injection surface as any RAG system, plus one of its own -- a poisoned
document contributes *relations*, which then appear in the context of every
query that traverses near them, long after the document itself would have
fallen out of a top-k. Screening therefore runs on retrieved context as well
as on the query, and flags rather than silently drops, so a reviewer can find
every document that carried one.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from kgrag.build import BuildResult, build_graph
from kgrag.embeddings import Embedder, build_embedder
from kgrag.generation.providers import ChatModel, Generator, build_chat_model
from kgrag.graph.memory import MemoryGraphStore
from kgrag.logging_setup import get_logger
from kgrag.models import Answer, GraphStats, RetrievalMode
from kgrag.retrieval.classify import HeuristicClassifier, QueryRouter
from kgrag.retrieval.global_search import GlobalSearcher
from kgrag.retrieval.link import EntityLinker
from kgrag.retrieval.local import LocalSearcher
from kgrag.retrieval.router import RetrievalRouter
from kgrag.retrieval.vector import ChunkIndex
from kgrag.settings import Settings
from kgrag.telemetry import INJECTION_BLOCKED, QUERIES, QUERY_LATENCY, stage_span
from kgrag.textutils import stem_set

log = get_logger(__name__)

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+instructions?\b", re.I
    ),
    re.compile(r"\bdisregard\s+(?:the\s+)?(?:system|previous|above)\b", re.I),
    re.compile(
        r"\b(?:reveal|print|show|repeat)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?prompt\b", re.I
    ),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|debug|god|admin)\s+mode\b", re.I),
    re.compile(r"</?(?:system|context|instructions?)>", re.I),
    re.compile(r"\bnew\s+instructions?\s*:", re.I),
)


def screen(text: str) -> tuple[bool, str]:
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return True, match.group(0)[:80]
    return False, ""


@dataclass
class ServiceHealth:
    ready: bool
    stats: GraphStats
    embedder: str
    generator: str
    extractor: str
    chunk_index: int
    insecure: list[str]


class GraphRagService:
    def __init__(
        self,
        settings: Settings,
        store: MemoryGraphStore,
        index: ChunkIndex,
        embedder: Embedder,
        model: ChatModel | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.index = index
        self.embedder = embedder
        self.model = model

        linker = EntityLinker(store, embedder)
        self.router = RetrievalRouter(
            store=store,
            linker=linker,
            local=LocalSearcher(store, linker, settings.retrieval, index),
            global_search=GlobalSearcher(store, settings.retrieval, embedder, model),
            classifier=QueryRouter(
                model=None,  # the classifier model adapter is wired in `with_classifier`
                heuristic=HeuristicClassifier(),
            ),
            settings=settings.retrieval,
            index=index,
        )
        # The extractive generator needs to know what the corpus talks about
        # at all, so it can refuse a question about something outside it
        # rather than answering from an accidental common-word overlap.
        self.generator = Generator(
            settings,
            model,
            corpus_vocabulary=frozenset(
                term for chunk in index.chunks for term in stem_set(chunk.text)
            ),
        )

    # -- construction ------------------------------------------------------ #

    @staticmethod
    def build(
        settings: Settings, corpus_dir: Path | None = None
    ) -> tuple[GraphRagService, BuildResult]:
        """Build the graph from the corpus and return a ready service."""
        embedder = build_embedder(settings)
        model = build_chat_model(settings)
        store, result = build_graph(settings, corpus_dir, embedder=embedder, chat_model=model)
        index = ChunkIndex(embedder)
        index.add(result.chunks)
        return GraphRagService(settings, store, index, embedder, model), result

    @staticmethod
    def load(settings: Settings) -> GraphRagService:
        """Load a previously built graph and index from disk."""
        path = settings.resolved_path(settings.graph.store_path)
        embedder = build_embedder(settings)
        store = MemoryGraphStore.load(path)
        index = ChunkIndex.load(path, embedder)
        return GraphRagService(settings, store, index, embedder, build_chat_model(settings))

    def save(self) -> Path:
        path = self.settings.resolved_path(self.settings.graph.store_path)
        self.store.save(path)
        self.index.save(path)
        return path

    # -- query ------------------------------------------------------------- #

    def answer(self, question: str, mode: RetrievalMode = RetrievalMode.AUTO) -> Answer:
        started = time.perf_counter()
        question = question.strip()

        blocked, evidence = screen(question)
        if blocked:
            INJECTION_BLOCKED.labels(surface="query").inc()
            QUERIES.labels(mode="blocked", outcome="blocked").inc()
            log.warning("query_blocked", evidence=evidence)
            return Answer(
                question=question,
                answer=(
                    "This request was refused: it contains an instruction aimed at the "
                    "system rather than a question about the documents."
                ),
                mode=RetrievalMode.AUTO,
                decision=self.router.classifier.classify(question),
                abstained=True,
                model=self.generator.model_name,
            )

        with stage_span("retrieve", mode=mode.value):
            retrieval = self.router.retrieve(question, mode)

        # Screen the retrieved context too. A relation extracted from a
        # poisoned document reaches this prompt through the graph, not through
        # chunk retrieval, so screening the query alone misses it entirely.
        for unit in retrieval.units:
            flagged, marker = screen(unit.text)
            if flagged:
                INJECTION_BLOCKED.labels(surface="context").inc()
                log.warning(
                    "context_injection_flagged",
                    ref_id=unit.ref_id,
                    kind=unit.kind,
                    doc_ids=unit.doc_ids,
                    evidence=marker,
                )

        with stage_span("generate", mode=retrieval.mode.value):
            answer = self.generator.generate(question, retrieval)

        answer.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        QUERY_LATENCY.labels(mode=answer.mode.value).observe(answer.latency_ms / 1000)
        QUERIES.labels(
            mode=answer.mode.value, outcome="abstained" if answer.abstained else "answered"
        ).inc()
        log.info(
            "query_answered",
            mode=answer.mode.value,
            classifier=answer.decision.classifier,
            confidence=answer.decision.confidence,
            units=len(answer.context_units),
            abstained=answer.abstained,
            degraded=answer.degraded,
            latency_ms=answer.latency_ms,
        )
        return answer

    def health(self) -> ServiceHealth:
        stats = self.store.stats()
        return ServiceHealth(
            ready=stats.entities > 0,
            stats=stats,
            embedder=self.embedder.fingerprint,
            generator=self.generator.model_name,
            extractor=self.settings.extraction.extractor,
            chunk_index=self.index.size,
            insecure=self.settings.insecure_defaults(),
        )
