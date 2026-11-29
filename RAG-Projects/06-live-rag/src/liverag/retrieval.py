"""Freshness-aware retrieval.

Two passes, and the split is the whole design.

**Pass one fetches candidates by similarity alone**, `retrieval.candidates`
deep — much deeper than `top_k`. This is not padding. Freshness re-ranking can
only promote a chunk that is *in the candidate set*, so fetching six and
re-ranking six means the recency term can reorder six results and can never
introduce the fresh one that ranked twelfth on similarity. That is a
freshness-ranking system that cannot actually change which documents are used,
which is the failure mode worth designing against.

**Pass two re-scores every candidate** as `similarity * recency * reliability`
and keeps the best `top_k`. The parts are stored on the passage, not just the
product, because "why is this first?" is the question this system gets asked.

A per-document cap runs last. A live news feed publishes ten near-identical
takes on one story; without the cap, one story fills the context and the
answer's other half is missing. The cap is applied *after* re-ranking so it
keeps each document's freshest chunk rather than its most similar one.
"""

from __future__ import annotations

from datetime import datetime

from liverag.embeddings import Embedder
from liverag.freshness import FreshnessPolicy
from liverag.logging_setup import get_logger
from liverag.models import Passage, now
from liverag.settings import RetrievalSettings
from liverag.store.base import VectorStore
from liverag.telemetry import RECENCY_WEIGHT, RETRIEVED_AGE

log = get_logger(__name__)


class FreshnessRanker:
    """Similarity from the store, recency from the policy, combined here."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        policy: FreshnessPolicy,
        settings: RetrievalSettings,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._policy = policy
        self._s = settings

    def search(self, query: str, top_k: int | None = None, at: datetime | None = None) -> list[Passage]:
        limit = top_k or self._s.top_k
        vector = self._embedder.encode([query])[0]
        raw = self._store.search(vector, self._s.candidates)
        moment = at or now()

        passages: list[Passage] = []
        for chunk, similarity in raw:
            if similarity < self._s.min_similarity:
                continue
            final, recency, reliability = self._policy.score(chunk, similarity, moment)
            if final < self._s.min_final_score:
                continue
            passages.append(
                Passage(
                    chunk=chunk,
                    similarity=round(similarity, 6),
                    recency_weight=round(recency, 6),
                    reliability=round(reliability, 6),
                    final_score=round(final, 6),
                )
            )

        # Ties break on publication time, newest first: a live feed republishing
        # identical text is the common case, and an arbitrary tie-break makes
        # every freshness bug unreproducible between runs.
        passages.sort(key=lambda p: (-p.final_score, -p.chunk.published_at.timestamp()))
        kept = self._cap_per_document(passages)[:limit]

        for passage in kept:
            RETRIEVED_AGE.labels(kind=passage.chunk.kind.value).observe(passage.age_seconds)
            RECENCY_WEIGHT.observe(passage.recency_weight)
        return kept

    def _cap_per_document(self, passages: list[Passage]) -> list[Passage]:
        seen: dict[str, int] = {}
        out: list[Passage] = []
        for passage in passages:
            count = seen.get(passage.chunk.doc_id, 0)
            if count >= self._s.max_per_document:
                continue
            seen[passage.chunk.doc_id] = count + 1
            out.append(passage)
        return out

    def explain(self, query: str, at: datetime | None = None) -> list[dict[str, object]]:
        """Both rankings side by side: similarity-only, and with freshness.

        This is what `lr explain` prints and what the eval's freshness-gain
        metric reads. A freshness-ranking system that cannot show the two
        orderings differing is a freshness-ranking system nobody will trust.
        """
        vector = self._embedder.encode([query])[0]
        raw = self._store.search(vector, self._s.candidates)
        moment = at or now()
        rows = []
        by_similarity = sorted(raw, key=lambda t: -t[1])
        similarity_rank = {chunk.chunk_id: i + 1 for i, (chunk, _) in enumerate(by_similarity)}
        scored = []
        for chunk, similarity in raw:
            final, recency, reliability = self._policy.score(chunk, similarity, moment)
            scored.append((chunk, similarity, recency, reliability, final))
        scored.sort(key=lambda t: (-t[4], -t[0].published_at.timestamp()))
        for position, (chunk, similarity, recency, reliability, final) in enumerate(scored, start=1):
            rows.append(
                {
                    "rank": position,
                    "similarity_rank": similarity_rank.get(chunk.chunk_id, 0),
                    "moved": similarity_rank.get(chunk.chunk_id, 0) - position,
                    "locator": chunk.locator,
                    "source": chunk.source,
                    "kind": chunk.kind.value,
                    "age_hours": round((moment - chunk.published_at).total_seconds() / 3600, 3),
                    "similarity": round(similarity, 4),
                    "recency_weight": round(recency, 4),
                    "reliability": round(reliability, 4),
                    "final_score": round(final, 4),
                    "text": chunk.text[:140],
                }
            )
        return rows
