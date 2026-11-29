"""An in-process vector store that is safe for a live workload.

Not a toy. This is what the tests, the offline demo and a single-replica
deployment use, and it has to hold up under the thing that makes a live system
different from a static one: **writes arriving while reads are in flight.**

Three details that a naive dict-plus-numpy implementation gets wrong:

1. **The read path must never see a half-applied write.** An upsert that
   appends to the vector matrix and then updates the id index leaves a window
   where a search can read a row that belongs to nobody. Here the matrix and
   the index are replaced together under a lock, and readers take a snapshot
   reference — so a search either sees the whole upsert or none of it, and
   never blocks behind one.
2. **Deletes must actually free the row.** Tombstoning is cheaper per delete
   and turns a long-running live index into a matrix that is mostly deleted
   rows, which slows every subsequent query. Compaction happens when the dead
   fraction crosses a threshold, amortised.
3. **Ties must break on recency.** Two chunks with identical similarity is not
   a rare case in a live feed — it is what happens when a source republishes
   the same text. Breaking the tie arbitrarily makes ranking non-deterministic
   between runs, which makes every freshness bug unreproducible.
"""

from __future__ import annotations

import threading

import numpy as np

from liverag.models import Chunk

COMPACT_WHEN_DEAD_FRACTION = 0.25


class MemoryStore:
    """Thread-safe, snapshot-read, compacting vector store."""

    name = "memory"

    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._lock = threading.RLock()
        # The snapshot: replaced atomically, never mutated in place.
        self._chunks: list[Chunk] = []
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._index: dict[str, int] = {}
        self._dead: set[int] = set()

    # -- lifecycle ------------------------------------------------------------ #

    def ensure_ready(self) -> None:
        return None

    def count(self) -> int:
        with self._lock:
            return len(self._index)

    def chunks(self) -> list[Chunk]:
        with self._lock:
            return [self._chunks[i] for i in self._index.values()]

    # -- writes --------------------------------------------------------------- #

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if vectors.shape[1] != self._dim:
            raise ValueError(f"expected {self._dim}-dimensional vectors, got {vectors.shape[1]}")
        with self._lock:
            new_chunks = list(self._chunks)
            rows = [np.asarray(vectors, dtype=np.float32)]
            index = dict(self._index)
            dead = set(self._dead)
            offset = len(new_chunks)
            for i, chunk in enumerate(chunks):
                previous = index.get(chunk.chunk_id)
                if previous is not None:
                    dead.add(previous)
                index[chunk.chunk_id] = offset + i
                new_chunks.append(chunk)
            self._chunks = new_chunks
            self._vectors = np.vstack([self._vectors, *rows]) if len(self._vectors) else rows[0]
            self._index = index
            self._dead = dead
            self._maybe_compact()

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            victims = [(cid, row) for cid, row in self._index.items() if self._chunks[row].doc_id == doc_id]
            if not victims:
                return 0
            index = dict(self._index)
            dead = set(self._dead)
            for cid, row in victims:
                del index[cid]
                dead.add(row)
            self._index = index
            self._dead = dead
            self._maybe_compact()
            return len(victims)

    def _maybe_compact(self) -> None:
        """Rebuild without the dead rows once they are a quarter of the matrix.

        Called under the lock. Amortised: compacting on every delete would make
        a burst of updates O(n²) in the index size, which on a live feed is a
        latency cliff that appears hours into a run.
        """
        total = len(self._chunks)
        if total == 0 or len(self._dead) < max(64, int(total * COMPACT_WHEN_DEAD_FRACTION)):
            return
        keep = sorted(self._index.values())
        self._vectors = self._vectors[keep] if keep else np.zeros((0, self._dim), dtype=np.float32)
        self._chunks = [self._chunks[i] for i in keep]
        self._index = {chunk.chunk_id: i for i, chunk in enumerate(self._chunks)}
        self._dead = set()

    # -- reads ---------------------------------------------------------------- #

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[Chunk, float]]:
        # One consistent snapshot, taken under the lock and read outside it: a
        # query must not block ingestion, and ingestion must not mutate what a
        # query is halfway through scoring.
        with self._lock:
            chunks, vectors, rows = self._chunks, self._vectors, list(self._index.values())
        if not rows:
            return []
        live = np.asarray(rows, dtype=np.int64)
        scores = vectors[live] @ np.asarray(vector, dtype=np.float32)
        take = min(limit, len(live))
        top = np.argpartition(-scores, take - 1)[:take] if take < len(live) else np.arange(len(live))
        # Ties break on recency, so ranking is deterministic when a source
        # republishes identical text.
        ordered = sorted(top, key=lambda i: (-float(scores[i]), -chunks[live[i]].published_at.timestamp()))
        return [(chunks[live[i]], float(scores[i])) for i in ordered]

    def revisions(self, chunk_ids: list[str]) -> dict[str, str]:
        with self._lock:
            out = {}
            for cid in chunk_ids:
                row = self._index.get(cid)
                if row is not None:
                    out[cid] = self._chunks[row].revision
            return out
