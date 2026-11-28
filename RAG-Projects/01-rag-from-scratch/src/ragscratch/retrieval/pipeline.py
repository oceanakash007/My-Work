"""The hybrid retrieval pipeline.

    query
      |-- dense  (HNSW / exact)      -> top-C by cosine
      |-- lexical (BM25)             -> top-C by BM25
      '-> Reciprocal Rank Fusion     -> fused ranking
          '-> MMR (diversify)        -> top-P, redundancy-suppressed
              '-> cross-encoder      -> top-K, precision-ordered
                  '-> confidence gate

Each stage narrows the candidate set and increases per-candidate cost. That
ordering is the entire economic argument of the design: you never pay
cross-encoder prices on a candidate that a 5-microsecond posting-list lookup
could have eliminated.

Every stage writes its score into `ScoredChunk.stage_scores`, so any result can
be explained after the fact: what the dense retriever thought, what BM25
thought, where fusion put it, whether MMR kept it, and what the reranker did.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ragscratch.embeddings.base import EmbeddingProvider
from ragscratch.index.bm25 import BM25Index
from ragscratch.index.store import ChunkStore
from ragscratch.index.vector import VectorIndex
from ragscratch.logging_setup import get_logger
from ragscratch.models import (
    RetrievalDiagnostics,
    RetrievalMode,
    RetrievalResult,
    ScoredChunk,
)
from ragscratch.retrieval.fusion import reciprocal_rank_fusion, rrf_upper_bound
from ragscratch.retrieval.mmr import maximal_marginal_relevance, redundancy_report
from ragscratch.retrieval.rerank import Reranker
from ragscratch.settings import RetrievalSettings
from ragscratch.telemetry import EMPTY_RETRIEVAL, RETRIEVAL_HITS, stage_span

log = get_logger(__name__)


@dataclass
class HybridRetriever:
    embedder: EmbeddingProvider
    vector_index: VectorIndex
    bm25_index: BM25Index
    store: ChunkStore
    reranker: Reranker
    settings: RetrievalSettings

    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: RetrievalMode | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.settings.top_k
        mode = mode or self.settings.mode
        started = time.perf_counter()
        latency: dict[str, float] = {}
        diagnostics = RetrievalDiagnostics(mode=mode)

        # -- stage 1: candidate generation ------------------------------- #
        ranked_lists: dict[str, list[tuple[str, float]]] = {}
        query_vector: np.ndarray | None = None
        candidates = self.settings.candidates_per_retriever

        if mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
            t0 = time.perf_counter()
            with stage_span("retrieval.dense") as span:
                query_vector = self.embedder.embed_one(query)
                dense = self.vector_index.search(query_vector, top_k=candidates)
                ranked_lists["dense"] = [(r.chunk_id, r.score) for r in dense]
                span["results"] = len(dense)
                span["backend"] = self.vector_index.backend
            latency["dense_ms"] = (time.perf_counter() - t0) * 1000
            diagnostics.dense_candidates = len(ranked_lists["dense"])
            RETRIEVAL_HITS.labels(stage="dense").inc(diagnostics.dense_candidates)

        if mode in (RetrievalMode.LEXICAL, RetrievalMode.HYBRID):
            t0 = time.perf_counter()
            with stage_span("retrieval.lexical") as span:
                lexical = self.bm25_index.search(query, top_k=candidates)
                ranked_lists["lexical"] = lexical
                span["results"] = len(lexical)
            latency["lexical_ms"] = (time.perf_counter() - t0) * 1000
            diagnostics.lexical_candidates = len(ranked_lists["lexical"])
            RETRIEVAL_HITS.labels(stage="lexical").inc(diagnostics.lexical_candidates)

        if not any(ranked_lists.values()):
            EMPTY_RETRIEVAL.inc()
            diagnostics.low_confidence = True
            diagnostics.latency_ms = {
                **latency,
                "total_ms": (time.perf_counter() - started) * 1000,
            }
            log.warning("empty_retrieval", query_len=len(query), mode=mode.value)
            return RetrievalResult(query=query, chunks=[], diagnostics=diagnostics)

        # -- stage 2: fusion --------------------------------------------- #
        t0 = time.perf_counter()
        with stage_span("retrieval.fusion") as span:
            fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k)
            span["results"] = len(fused)
        latency["fusion_ms"] = (time.perf_counter() - t0) * 1000
        diagnostics.fused_candidates = len(fused)

        pool_size = max(
            top_k,
            self.settings.mmr_pool if self.settings.mmr_enabled else 0,
            self.settings.rerank_pool if self.settings.rerank_enabled else 0,
        )
        fused = fused[:pool_size]

        chunk_map = self.store.get_many([f.chunk_id for f in fused])
        # A chunk in an index but not in the store means the two drifted apart;
        # drop it rather than serving a citation that cannot be resolved.
        missing = [f.chunk_id for f in fused if f.chunk_id not in chunk_map]
        if missing:
            log.error("index_store_drift", missing=len(missing), sample=missing[:3])
            fused = [f for f in fused if f.chunk_id in chunk_map]

        if not fused:
            EMPTY_RETRIEVAL.inc()
            diagnostics.low_confidence = True
            diagnostics.latency_ms = {**latency, "total_ms": (time.perf_counter() - started) * 1000}
            return RetrievalResult(query=query, chunks=[], diagnostics=diagnostics)

        upper = rrf_upper_bound(len(ranked_lists), self.settings.rrf_k) or 1.0
        scored = [
            ScoredChunk(
                chunk=chunk_map[f.chunk_id],
                score=f.score,
                stage_scores={
                    **{f"{name}_raw": value for name, value in f.raw_scores.items()},
                    "rrf": f.score,
                    "rrf_normalised": f.score / upper,
                },
                ranks=f.ranks,
            )
            for f in fused
        ]

        # -- stage 3: MMR diversification -------------------------------- #
        if self.settings.mmr_enabled and len(scored) > 1:
            t0 = time.perf_counter()
            with stage_span("retrieval.mmr") as span:
                if query_vector is None:
                    query_vector = self.embedder.embed_one(query)
                pool = scored[: self.settings.mmr_pool]
                vectors = self.vector_index.vectors_for([s.chunk.chunk_id for s in pool])
                # Diversify against the *fused* relevance, not dense-only.
                selected = maximal_marginal_relevance(
                    query_vector=query_vector,
                    candidate_vectors=vectors,
                    candidate_relevance=np.array([s.score for s in pool], dtype=np.float32),
                    lambda_mult=self.settings.mmr_lambda,
                    top_k=min(len(pool), max(top_k, self.settings.rerank_pool)),
                )
                report = redundancy_report(vectors, selected)
                span.update({"selected": len(selected), **report})
                # Reorder the pool into MMR selection order, recording the MMR
                # rank but KEEPING the fused score as the ordering value -- MMR
                # decides membership and order, not relevance magnitude.
                reordered: list[ScoredChunk] = []
                for rank, i in enumerate(selected, start=1):
                    item = pool[i]
                    item.stage_scores["mmr_rank"] = float(rank)
                    item.ranks["mmr"] = rank
                    reordered.append(item)
                scored = reordered
            latency["mmr_ms"] = (time.perf_counter() - t0) * 1000
            diagnostics.after_mmr = len(scored)

        # -- stage 4: cross-encoder reranking ---------------------------- #
        if self.settings.rerank_enabled and len(scored) > 1:
            t0 = time.perf_counter()
            with stage_span("retrieval.rerank") as span:
                pool = scored[: self.settings.rerank_pool]
                ordered = self.reranker.rerank(query, [s.chunk.text for s in pool])
                reranked: list[ScoredChunk] = []
                for rank, (index, score) in enumerate(ordered, start=1):
                    item = pool[index]
                    item.stage_scores["rerank"] = float(score)
                    item.ranks["rerank"] = rank
                    item.score = float(score)
                    reranked.append(item)
                scored = reranked
                span["reranker"] = self.reranker.name
                span["available"] = self.reranker.available
            latency["rerank_ms"] = (time.perf_counter() - t0) * 1000
            diagnostics.reranker_used = self.reranker.available
            diagnostics.after_rerank = len(scored)

        final = scored[:top_k]

        # -- stage 5: confidence gate ------------------------------------ #
        if final:
            diagnostics.top_score = float(final[0].score)
            diagnostics.score_margin = (
                float(final[0].score - final[1].score) if len(final) > 1 else float(final[0].score)
            )
            # The absolute scale depends on which reranker ran, so normalise the
            # decision against the fused score when the reranker is a no-op.
            gate_score = (
                final[0].score
                if diagnostics.reranker_used
                else final[0].stage_scores.get("rrf_normalised", final[0].score)
            )
            diagnostics.low_confidence = gate_score < self.settings.low_confidence_threshold
        else:
            diagnostics.low_confidence = True

        latency["total_ms"] = (time.perf_counter() - started) * 1000
        diagnostics.latency_ms = {k: round(v, 3) for k, v in latency.items()}

        log.info(
            "retrieval_complete",
            mode=mode.value,
            returned=len(final),
            dense=diagnostics.dense_candidates,
            lexical=diagnostics.lexical_candidates,
            reranked=diagnostics.reranker_used,
            top_score=round(diagnostics.top_score, 4),
            low_confidence=diagnostics.low_confidence,
            total_ms=round(latency["total_ms"], 2),
        )
        return RetrievalResult(query=query, chunks=final, diagnostics=diagnostics)

    # ------------------------------------------------------------------ #

    def explain(self, query: str, chunk_id: str) -> dict[str, object]:
        """Why did this chunk score the way it did? Backs `rag explain`."""
        chunk = self.store.get(chunk_id)
        if chunk is None:
            return {"error": f"unknown chunk {chunk_id}"}
        query_vector = self.embedder.embed_one(query)
        chunk_vector = self.vector_index.vectors_for([chunk_id])[0]
        return {
            "chunk_id": chunk_id,
            "source": chunk.source_path,
            "pages": [chunk.span.page_start, chunk.span.page_end],
            "cosine": float(np.dot(query_vector, chunk_vector)),
            "bm25_terms": self.bm25_index.explain(query, chunk_id),
            "preview": chunk.text[:280],
        }
