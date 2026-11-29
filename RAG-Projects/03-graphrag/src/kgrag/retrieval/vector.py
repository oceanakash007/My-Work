"""Dense chunk retrieval: the fallback path, and a baseline worth having.

Two jobs, and they are different.

As the **fallback**, it is what keeps the system honest when the graph has
nothing to offer -- a question about an entity that extraction missed, or a
question whose answer is a number stated in one sentence and never turned into
a relation. Without it, a graph-only system answers "I don't know" to questions
whose answers are sitting in plain text in the corpus, which users correctly
experience as the system being broken.

As a **baseline**, it is what makes the eval meaningful. "Our GraphRAG scores
0.8 on faithfulness" means nothing alone; "our GraphRAG scores 0.8 and plain
vector retrieval over the same chunks scores 0.55 on the same questions" is a
claim about the graph actually contributing something. The eval harness runs
both.

The index carries the embedder's fingerprint and refuses to load against a
different one. Vectors from two different models in one index still return
results and still look healthy -- they just rank by noise. There is no alert
for that, so it has to be impossible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kgrag.embeddings.base import Embedder, Vector
from kgrag.models import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class ChunkIndex:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._chunks: list[Chunk] = []
        self._matrix: Vector = np.zeros((0, embedder.dim), dtype=np.float32)

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def fingerprint(self) -> str:
        return self._embedder.fingerprint

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self._embedder.encode([c.text for c in chunks])
        self._chunks.extend(chunks)
        self._matrix = np.vstack([self._matrix, vectors]) if self._matrix.size else vectors

    def search(self, query: str, top_k: int = 8) -> list[ScoredChunk]:
        if not self._chunks:
            return []
        query_vector = self._embedder.encode([query])[0]
        scores = self._matrix @ query_vector
        # argpartition rather than a full argsort: at 100k chunks the sort
        # costs more than the dot products it is ordering.
        count = min(top_k, len(self._chunks))
        top = np.argpartition(-scores, count - 1)[:count]
        top = top[np.argsort(-scores[top])]
        return [ScoredChunk(self._chunks[i], float(scores[i])) for i in top]

    def by_entity(self, chunk_ids: list[str], query: str, limit: int) -> list[ScoredChunk]:
        """Rank a specific set of chunks against the query.

        Used by local search to attach source text to a subgraph. Ranking
        rather than taking the first N matters: an entity mentioned in twelve
        chunks has one or two that actually address the question, and the
        other ten crowd them out of the context window.
        """
        if not chunk_ids or limit <= 0:
            return []
        wanted = set(chunk_ids)
        positions = [i for i, chunk in enumerate(self._chunks) if chunk.chunk_id in wanted]
        if not positions:
            return []
        query_vector = self._embedder.encode([query])[0]
        scores = self._matrix[positions] @ query_vector
        order = np.argsort(-scores)[:limit]
        return [ScoredChunk(self._chunks[positions[i]], float(scores[i])) for i in order]

    # -- persistence -------------------------------------------------------- #

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self._matrix)
        manifest = {
            "fingerprint": self._embedder.fingerprint,
            "dim": self._embedder.dim,
            "count": len(self._chunks),
            "chunks": [c.dump() for c in self._chunks],
        }
        (path / "index.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
        )

    @staticmethod
    def load(path: Path, embedder: Embedder) -> ChunkIndex:
        manifest = json.loads((path / "index.json").read_text(encoding="utf-8"))
        if manifest["fingerprint"] != embedder.fingerprint:
            raise ValueError(
                f"index was built with embedder {manifest['fingerprint']!r} but the configured "
                f"embedder is {embedder.fingerprint!r}. Serving one against the other returns "
                "results ranked by noise, with no error and no drop in apparent health. "
                "Rebuild the index or restore the original embedding configuration."
            )
        index = ChunkIndex(embedder)
        index._chunks = [Chunk.model_validate(c) for c in manifest["chunks"]]
        index._matrix = np.load(path / "vectors.npy").astype(np.float32)
        if index._matrix.shape[0] != len(index._chunks):
            raise ValueError(
                f"index at {path} is inconsistent: {index._matrix.shape[0]} vectors for "
                f"{len(index._chunks)} chunks"
            )
        return index
