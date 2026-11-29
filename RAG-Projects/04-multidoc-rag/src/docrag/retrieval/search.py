"""Multi-document retrieval: candidates → collapse → diversify → rerank → expand → group.

The order of the stages is the design, and two of them are commonly done in
the wrong order.

**Diversity runs before reranking.** The per-document cap decides which
documents are in play; the reranker then orders passages within that set. Run
the other way round, the reranker -- which is good at its job -- pushes the
five best passages from the single most relevant document to the top, and the
cap then keeps three of them and nothing else. The question "compare X across
all contracts" would return one contract, three times.

**Duplicate collapse runs first, on the raw candidates.** A family of 500
identical disclaimers must be counted once before the cap is applied, or it
consumes one document's whole allowance and displaces that document's actual
content. At query time collapse is mostly redundant -- the vector filter
already excludes flagged duplicates on unscoped searches -- but it is cheap,
it catches the document-scoped case, and it is what makes the effect
measurable: the trace records how many candidates it removed.

**Over-fetch, then cut.** ``candidates`` (60) is several times ``top_k``
(8). The cap can only find a second document if a second document's
children are in the candidate set, and on a corpus where one document
dominates the top of the ranking, they are not in the first 8. Over-fetching
is what makes the cap able to do anything.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import cast

import numpy as np

from docrag.embeddings.base import Embedder
from docrag.logging_setup import get_logger
from docrag.models import (
    ChildChunk,
    DocType,
    DocumentMeta,
    Hit,
    ParentChunk,
    RetrievalTrace,
    SearchFilter,
    SourceGroup,
)
from docrag.retrieval.rerank import Reranker, rerank_hits
from docrag.settings import RerankSettings, RetrievalSettings
from docrag.store.qdrant_store import QdrantStore
from docrag.telemetry import CANDIDATES, DIVERSITY_CAP_HITS, DUPLICATES_COLLAPSED, stage_span

log = get_logger(__name__)


class Searcher:
    def __init__(
        self,
        store: QdrantStore,
        embedder: Embedder,
        settings: RetrievalSettings,
        rerank_settings: RerankSettings,
        reranker: Reranker | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._s = settings
        self._rs = rerank_settings
        self._reranker = reranker

    def search(
        self,
        question: str,
        search_filter: SearchFilter | None = None,
        top_k: int | None = None,
        max_per_document: int | None = None,
    ) -> tuple[list[SourceGroup], RetrievalTrace, bool]:
        """Returns (groups by document, trace, degraded)."""
        flt = search_filter or SearchFilter()
        k = top_k or self._s.top_k
        cap = max_per_document or self._s.max_per_document
        trace = RetrievalTrace()
        degraded = False

        t0 = time.perf_counter()
        with stage_span("embed_query"):
            vector = self._embedder.encode([question])[0]
        trace.latency_ms["embed"] = round((time.perf_counter() - t0) * 1000, 3)

        t0 = time.perf_counter()
        with stage_span("dense", candidates=self._s.candidates) as span:
            raw = self._store.search(vector, self._s.candidates, flt)
            span["returned"] = len(raw)
        trace.latency_ms["dense"] = round((time.perf_counter() - t0) * 1000, 3)
        trace.candidates = len(raw)
        CANDIDATES.observe(len(raw))

        hits = self._to_hits(raw)

        # 1. Collapse duplicate families to one member each.
        if self._s.collapse_duplicates:
            hits, collapsed = self._collapse(hits)
            trace.duplicates_suppressed = collapsed
            DUPLICATES_COLLAPSED.inc(collapsed)
        trace.after_dedup_collapse = len(hits)

        # 2. One child per parent: two children of the same section expand to
        #    the same parent text, so the second buys nothing but a slot.
        hits = self._one_per_parent(hits)

        # 3. Diversity: at most `cap` children per document, in dense order.
        #    Applied BEFORE reranking so that the reranker's budget is spent
        #    across documents rather than on one document's twelve children;
        #    the price is that which `cap` children represent a document is
        #    decided by the dense score, not the reranker. When the search is
        #    scoped to a single document there is nothing to diversify across
        #    and the cap would only starve the reranker -- measured: a
        #    document-scoped sub-question lost its Services clause because it
        #    was the document's 4th dense hit -- so the cap is lifted there.
        if flt.doc_ids and len(flt.doc_ids) == 1:
            cap = max(cap, self._s.rerank_candidates)
        hits, cap_hits = self._diversify(hits, cap)
        trace.per_document_cap_hits = cap_hits
        trace.after_diversity = len(hits)
        DIVERSITY_CAP_HITS.inc(cap_hits)

        # 4. Rerank the survivors, then take the top k.
        pool = hits[: self._s.rerank_candidates]
        if self._s.rerank and self._reranker is not None and pool:
            t0 = time.perf_counter()
            pool, degraded = rerank_hits(self._reranker, question, pool, self._rs.timeout_seconds)
            trace.latency_ms["rerank"] = round((time.perf_counter() - t0) * 1000, 3)
            trace.reranked = len(pool)
        final = pool[:k]
        for rank, hit in enumerate(final, start=1):
            hit.rank = rank

        return self._group(final), trace, degraded

    # -- stages ----------------------------------------------------------- #

    def _to_hits(self, raw: list[tuple[dict[str, object], float]]) -> list[Hit]:
        hits: list[Hit] = []
        for payload, score in raw:
            parent = self._store.parent(str(payload["parent_id"]))
            if parent is None:
                # A child whose parent is missing cannot be expanded and must
                # not be sent to the generator as a 200-token fragment. This
                # is the "stale parent" failure in OPERATIONS.md; it is logged
                # and skipped rather than served.
                log.warning(
                    "orphan_child", child_id=payload.get("child_id"), parent_id=payload.get("parent_id")
                )
                continue
            child = ChildChunk(
                child_id=str(payload["child_id"]),
                parent_id=str(payload["parent_id"]),
                doc_id=str(payload["doc_id"]),
                ordinal=int(payload.get("ordinal", 0)),  # type: ignore[call-overload]
                text=str(payload["text"]),
                token_count=int(payload.get("token_count", 0)),  # type: ignore[call-overload]
                duplicate_of=(str(payload["duplicate_of"]) or None) if payload.get("duplicate_of") else None,
                duplicate_similarity=float(payload.get("duplicate_similarity", 0.0)),  # type: ignore[arg-type]
            )
            hits.append(
                Hit(
                    child=child,
                    parent=parent,
                    doc_id=child.doc_id,
                    doc_title=str(payload.get("doc_title", "")),
                    meta=DocumentMeta(
                        doc_type=DocType(str(payload.get("doc_type", "other"))),
                        department=str(payload.get("department", "")),
                        author=str(payload.get("author", "")),
                        counterparty=str(payload.get("counterparty", "")),
                        effective_date=str(payload.get("effective_date", "")),
                        year=int(str(payload.get("year", 0) or 0)),
                        tags=[str(t) for t in cast("list[object]", payload.get("tags") or [])],
                    ),
                    dense_score=score,
                )
            )
        return hits

    @staticmethod
    def _collapse(hits: list[Hit]) -> tuple[list[Hit], int]:
        """Keep one member per duplicate family: the canonical if present, else the best."""
        seen_families: set[str] = set()
        kept: list[Hit] = []
        removed = 0
        for hit in hits:
            family = hit.child.duplicate_of or hit.child.child_id
            if family in seen_families:
                removed += 1
                continue
            seen_families.add(family)
            kept.append(hit)
        return kept, removed

    @staticmethod
    def _one_per_parent(hits: list[Hit]) -> list[Hit]:
        seen: set[str] = set()
        kept: list[Hit] = []
        for hit in hits:
            if hit.parent.parent_id in seen:
                continue
            seen.add(hit.parent.parent_id)
            kept.append(hit)
        return kept

    @staticmethod
    def _diversify(hits: list[Hit], cap: int) -> tuple[list[Hit], int]:
        per_doc: dict[str, int] = defaultdict(int)
        kept: list[Hit] = []
        dropped = 0
        for hit in hits:
            if per_doc[hit.doc_id] >= cap:
                dropped += 1
                continue
            per_doc[hit.doc_id] += 1
            kept.append(hit)
        return kept, dropped

    def _group(self, hits: list[Hit]) -> list[SourceGroup]:
        by_doc: dict[str, SourceGroup] = {}
        for hit in hits:
            group = by_doc.get(hit.doc_id)
            if group is None:
                group = SourceGroup(doc_id=hit.doc_id, doc_title=hit.doc_title, meta=hit.meta)
                by_doc[hit.doc_id] = group
            group.hits.append(hit)
        # Documents ordered by their best hit; sections within a document in
        # reading order, because the generator should see a document's
        # sections as the document presents them, not in score order.
        groups = sorted(by_doc.values(), key=lambda g: -g.best_score)
        for group in groups:
            group.hits.sort(key=lambda h: h.parent.ordinal)
        return groups

    # -- for the vector baseline and tests -------------------------------- #

    def raw_dense(self, question: str, limit: int, search_filter: SearchFilter | None = None) -> list[Hit]:
        vector: np.ndarray = self._embedder.encode([question])[0]
        return self._to_hits(self._store.search(vector, limit, search_filter or SearchFilter()))


def parents_text(groups: list[SourceGroup], max_tokens: int) -> list[tuple[str, ParentChunk]]:
    """The parents to hand to the generator, within a token budget, in group order."""
    out: list[tuple[str, ParentChunk]] = []
    used = 0
    for group in groups:
        for hit in group.hits:
            if used + hit.parent.token_count > max_tokens and out:
                return out
            out.append((group.doc_id, hit.parent))
            used += hit.parent.token_count
    return out
