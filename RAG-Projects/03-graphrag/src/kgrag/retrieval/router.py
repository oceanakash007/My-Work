"""The retrieval router: classify, search, fall back.

The fallback logic is the part worth reading carefully, because it is where a
dual-mode system either degrades gracefully or fails silently.

The rule is that **a mode may decline**. Local search returns a confidence and
a reason; below the configured floor it has declared itself unreliable, and
the router moves to vector retrieval rather than dressing up a bad subgraph as
an answer. Global search does the same when no community produced a relevant
partial. In both cases the fallback is recorded on the result and in a metric
with its reason, because a rising fallback rate is the earliest signal that
the graph has drifted away from the questions people ask -- usually entity
linking failing on names that entered the corpus after the last build.

What the router deliberately does NOT do is try both modes and pick the better
answer. That doubles cost on every query, and "better" would have to be judged
by the same machinery that produced them.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgrag.graph.base import GraphStore
from kgrag.logging_setup import get_logger
from kgrag.models import ContextUnit, ModeDecision, RetrievalMode, RetrievalResult
from kgrag.retrieval.classify import QueryRouter
from kgrag.retrieval.global_search import GlobalSearcher
from kgrag.retrieval.link import EntityLinker
from kgrag.retrieval.local import LocalSearcher
from kgrag.retrieval.vector import ChunkIndex
from kgrag.settings import RetrievalSettings
from kgrag.telemetry import FALLBACKS, stage_span

log = get_logger(__name__)


@dataclass
class RetrievalRouter:
    store: GraphStore
    linker: EntityLinker
    local: LocalSearcher
    global_search: GlobalSearcher
    classifier: QueryRouter
    settings: RetrievalSettings
    index: ChunkIndex | None = None

    def retrieve(self, question: str, mode: RetrievalMode = RetrievalMode.AUTO) -> RetrievalResult:
        with stage_span("link") as span:
            links = self.linker.link(
                question, self.settings.max_seed_entities, self.settings.entity_link_min_score
            )
            coverage = self.linker.coverage(question, links)
            span["links"] = len(links)
            span["coverage"] = round(coverage, 3)

        if mode is RetrievalMode.AUTO:
            with stage_span("classify") as span:
                decision = self.classifier.classify(question, len(links), coverage)
                span["mode"] = decision.mode.value
                span["confidence"] = decision.confidence
        else:
            decision = ModeDecision(
                mode=mode, confidence=1.0, reason="mode forced by the caller", classifier="explicit"
            )
        decision = decision.model_copy(
            update={"linked_entities": [link.entity.name for link in links]}
        )

        if decision.mode is RetrievalMode.VECTOR:
            return self._vector(question, decision, fell_back=False, reason="")

        if decision.mode is RetrievalMode.GLOBAL:
            with stage_span("global") as span:
                result = self.global_search.search(question)
                span["communities"] = len(result.community_ids)
                span["partials"] = len(result.partials)
            if result.units:
                return RetrievalResult(
                    mode=RetrievalMode.GLOBAL,
                    decision=decision,
                    units=result.units,
                    community_ids=result.community_ids,
                )
            FALLBACKS.labels(from_mode="global", reason="no_relevant_community").inc()
            return self._vector(question, decision, True, result.reason)

        with stage_span("local") as span:
            local = self.local.search(question, links)
            span["seeds"] = len(local.seed_ids)
            span["entities"] = len(local.entity_ids)
            span["relations"] = len(local.relations)
            span["confidence"] = local.confidence

        if local.units and local.confidence >= self.settings.local_confidence_min:
            return RetrievalResult(
                mode=RetrievalMode.LOCAL,
                decision=decision,
                units=local.units,
                seed_entity_ids=local.seed_ids,
                hops=self.settings.hops,
            )

        reason = local.reason or "local search produced nothing"
        FALLBACKS.labels(
            from_mode="local",
            reason="low_confidence" if local.units else "no_subgraph",
        ).inc()
        log.info(
            "local_fallback", question=question[:120], reason=reason, confidence=local.confidence
        )
        return self._vector(question, decision, True, reason)

    def _vector(
        self, question: str, decision: ModeDecision, fell_back: bool, reason: str
    ) -> RetrievalResult:
        units: list[ContextUnit] = []
        if self.index is not None:
            with stage_span("vector") as span:
                scored = self.index.search(question, self.settings.vector_top_k)
                span["chunks"] = len(scored)
            units = [
                ContextUnit(
                    kind="chunk",
                    ref_id=s.chunk.chunk_id,
                    text=s.chunk.text,
                    score=s.score,
                    doc_ids=[s.chunk.doc_id],
                )
                for s in scored
            ]
        return RetrievalResult(
            mode=RetrievalMode.VECTOR,
            decision=decision,
            units=units,
            fell_back=fell_back,
            fallback_reason=reason,
        )
