"""Persistent dense vector index: FAISS HNSW, with an exact fallback.

Why HNSW, and why not always
----------------------------
Three candidate index types for a corpus of this shape:

  IndexFlatIP    Exact brute force. O(N*d) per query. Perfect recall, zero build
                 cost, no parameters to get wrong. At N=10k, d=1024 that is ~10M
                 multiply-adds -- around 3-5 ms on one core. Completely fine.

  IndexIVFFlat   Inverted file: k-means the corpus into `nlist` cells, probe
                 `nprobe` of them. Build requires a training pass over a
                 representative sample, and recall is sensitive to nprobe. Wins
                 on memory at very large N. Its weakness for *this* system is
                 that it needs retraining when the corpus distribution shifts --
                 which happens constantly during incremental ingestion.

  IndexHNSWFlat  Hierarchical Navigable Small World graphs (Malkov & Yashunin,
                 2016). A multi-layer proximity graph; search is a greedy
                 descent from a sparse top layer down to the dense base layer.
                 O(log N) expected hops. Crucially for us it supports
                 *incremental insertion with no training step*, which is what an
                 append-mostly document corpus actually does.

So: HNSW is the production choice, and we build it that way. But below
`hnsw_min_vectors` (default 2000) we deliberately use IndexFlatIP instead,
because at that size the approximate index is *slower* (graph traversal
overhead dominates) AND lossy. Shipping an ANN index on a 300-chunk demo corpus
is cargo-culting; the config makes the crossover explicit.

Metric
------
All providers emit L2-normalised vectors, so inner product == cosine
similarity and we use METRIC_INNER_PRODUCT throughout. Scores are therefore in
[-1, 1] and directly comparable across queries -- which is what makes the
`low_confidence_threshold` in the retrieval settings a meaningful absolute
number rather than a magic constant.

Tuning ef
---------
`efConstruction` (default 200) is the size of the candidate list kept while
building; higher means a better graph and a slower build, and it is paid once.
`efSearch` (default 128) is the same at query time: it is the recall/latency
dial you actually turn in production. efSearch must be >= k or recall collapses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ragscratch.logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class VectorSearchResult:
    chunk_id: str
    score: float


class VectorIndex:
    """Dense index over L2-normalised vectors, keyed by chunk_id."""

    def __init__(
        self,
        dimensions: int,
        hnsw_m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 128,
        hnsw_min_vectors: int = 2000,
    ) -> None:
        self.dimensions = dimensions
        self.hnsw_m = hnsw_m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.hnsw_min_vectors = hnsw_min_vectors

        self._ids: list[str] = []
        self._id_to_ordinal: dict[str, int] = {}
        self._vectors = np.zeros((0, dimensions), dtype=np.float32)
        self._deleted: set[int] = set()
        self._faiss_index: Any = None
        self._faiss_ordinals: list[int] = []
        self._faiss_dirty = True
        self._backend = "flat"

    # ------------------------------------------------------------------ #

    @property
    def size(self) -> int:
        return len(self._ids) - len(self._deleted)

    @property
    def backend(self) -> str:
        return self._backend

    def contains(self, chunk_id: str) -> bool:
        ordinal = self._id_to_ordinal.get(chunk_id)
        return ordinal is not None and ordinal not in self._deleted

    # ------------------------------------------------------------------ #

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
        if vectors.ndim != 2 or vectors.shape[1] != self.dimensions:
            raise ValueError(
                f"expected (n, {self.dimensions}) vectors, got {vectors.shape}. "
                "This is almost always an embedding-model/index mismatch — "
                "delete the index directory and re-ingest."
            )
        if len(chunk_ids) != len(vectors):
            raise ValueError("chunk_ids and vectors must be the same length")

        fresh_ids: list[str] = []
        fresh_vectors: list[np.ndarray] = []
        for chunk_id, vector in zip(chunk_ids, vectors, strict=True):
            existing = self._id_to_ordinal.get(chunk_id)
            if existing is not None:
                # Upsert: overwrite in place, resurrect if tombstoned.
                self._vectors[existing] = vector
                self._deleted.discard(existing)
                continue
            fresh_ids.append(chunk_id)
            fresh_vectors.append(vector)

        if fresh_ids:
            base = len(self._ids)
            self._ids.extend(fresh_ids)
            for offset, chunk_id in enumerate(fresh_ids):
                self._id_to_ordinal[chunk_id] = base + offset
            self._vectors = np.vstack([self._vectors, np.asarray(fresh_vectors, dtype=np.float32)])

        self._faiss_dirty = True

    def delete(self, chunk_ids: list[str]) -> int:
        removed = 0
        for chunk_id in chunk_ids:
            ordinal = self._id_to_ordinal.get(chunk_id)
            if ordinal is not None and ordinal not in self._deleted:
                self._deleted.add(ordinal)
                removed += 1
        if removed:
            self._faiss_dirty = True
        return removed

    # ------------------------------------------------------------------ #

    def _build_faiss(self) -> None:
        self._faiss_index = None
        live = self.size
        if live == 0:
            self._backend = "empty"
            self._faiss_dirty = False
            return

        if live < self.hnsw_min_vectors:
            # Exact search is both faster and lossless at this scale.
            self._backend = "flat-exact"
            self._faiss_dirty = False
            return

        try:
            import faiss  # noqa: PLC0415
        except ImportError:
            log.warning("faiss_unavailable_using_numpy_exact_search")
            self._backend = "numpy-exact"
            self._faiss_dirty = False
            return

        index = faiss.IndexHNSWFlat(self.dimensions, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.ef_construction
        index.hnsw.efSearch = max(self.ef_search, 16)

        ordinals = [i for i in range(len(self._ids)) if i not in self._deleted]
        index.add(np.ascontiguousarray(self._vectors[ordinals]))

        self._faiss_index = index
        self._faiss_ordinals = ordinals
        self._backend = "faiss-hnsw"
        self._faiss_dirty = False
        log.info(
            "vector_index_built",
            backend=self._backend,
            vectors=live,
            m=self.hnsw_m,
            ef_construction=self.ef_construction,
            ef_search=self.ef_search,
        )

    def _ensure_built(self) -> None:
        if self._faiss_dirty:
            self._build_faiss()

    # ------------------------------------------------------------------ #

    def search(self, query_vector: np.ndarray, top_k: int = 20) -> list[VectorSearchResult]:
        if self.size == 0:
            return []
        self._ensure_built()

        query = np.ascontiguousarray(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))
        if query.shape[1] != self.dimensions:
            raise ValueError(
                f"query vector has {query.shape[1]} dimensions, index has {self.dimensions}"
            )

        if self._faiss_index is not None:
            # efSearch must be >= k; FAISS silently under-retrieves otherwise.
            self._faiss_index.hnsw.efSearch = max(self.ef_search, top_k)
            scores, indices = self._faiss_index.search(query, min(top_k, self.size))
            out: list[VectorSearchResult] = []
            for score, idx in zip(scores[0], indices[0], strict=True):
                if idx < 0:
                    continue
                out.append(
                    VectorSearchResult(
                        chunk_id=self._ids[self._faiss_ordinals[idx]], score=float(score)
                    )
                )
            return out

        # Exact path (small corpus, or faiss missing).
        ordinals = np.array(
            [i for i in range(len(self._ids)) if i not in self._deleted], dtype=np.int64
        )
        sims = self._vectors[ordinals] @ query[0]
        k = min(top_k, len(ordinals))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [
            VectorSearchResult(chunk_id=self._ids[int(ordinals[i])], score=float(sims[i]))
            for i in top
        ]

    def vectors_for(self, chunk_ids: list[str]) -> np.ndarray:
        """Fetch stored vectors. MMR needs these to compute pairwise similarity
        without re-embedding anything."""
        rows = []
        for chunk_id in chunk_ids:
            ordinal = self._id_to_ordinal.get(chunk_id)
            rows.append(
                self._vectors[ordinal]
                if ordinal is not None
                else np.zeros(self.dimensions, dtype=np.float32)
            )
        return (
            np.asarray(rows, dtype=np.float32)
            if rows
            else np.zeros((0, self.dimensions), np.float32)
        )

    # ------------------------------------------------------------------ #

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        # Write to temp files and rename: an interrupted save must never leave a
        # half-written index that loads without error but returns garbage.
        np.save(directory / "vectors.npy.tmp", self._vectors)
        (directory / "vectors.npy.tmp.npy").replace(directory / "vectors.npy")
        meta = {
            "dimensions": self.dimensions,
            "ids": self._ids,
            "deleted": sorted(self._deleted),
            "hnsw_m": self.hnsw_m,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
            "hnsw_min_vectors": self.hnsw_min_vectors,
        }
        tmp = directory / "vector_meta.json.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        tmp.replace(directory / "vector_meta.json")

    @classmethod
    def load(cls, directory: Path) -> VectorIndex:
        meta = json.loads((directory / "vector_meta.json").read_text(encoding="utf-8"))
        index = cls(
            dimensions=meta["dimensions"],
            hnsw_m=meta["hnsw_m"],
            ef_construction=meta["ef_construction"],
            ef_search=meta["ef_search"],
            hnsw_min_vectors=meta["hnsw_min_vectors"],
        )
        index._vectors = np.load(directory / "vectors.npy").astype(np.float32)
        index._ids = list(meta["ids"])
        index._id_to_ordinal = {cid: i for i, cid in enumerate(index._ids)}
        index._deleted = set(meta["deleted"])
        if len(index._vectors) != len(index._ids):
            raise ValueError(
                "corrupt vector index: vectors.npy and vector_meta.json disagree on size"
            )
        index._faiss_dirty = True
        return index
