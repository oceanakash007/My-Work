"""The embedding provider interface.

The whole point of this abstraction: swapping `RAG_EMBEDDING__PROVIDER` from
`hashing` to `openai` to `sentence_transformers` must change nothing else in the
codebase. Every provider returns L2-normalised float32 row vectors, so cosine
similarity is a plain dot product everywhere downstream and the index never has
to care which provider produced its vectors.
"""

from __future__ import annotations

import abc

import numpy as np


class EmbeddingProvider(abc.ABC):
    """Base class for all embedding providers."""

    #: Human-readable identifier written into the index manifest.
    name: str = "abstract"

    def __init__(self, model: str, dimensions: int, batch_size: int = 64) -> None:
        self.model = model
        self._dimensions = dimensions
        self.batch_size = batch_size

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def fingerprint(self) -> str:
        """Written into the manifest. Any change here invalidates the index."""
        return f"{self.name}:{self.model}:{self.dimensions}"

    @abc.abstractmethod
    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed one batch. Implementations may assume len(texts) <= batch_size."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed `texts`, returning an (n, d) L2-normalised float32 array."""
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        out: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors = np.asarray(self._embed_batch(batch), dtype=np.float32)
            if vectors.shape != (len(batch), self.dimensions):
                raise ValueError(
                    f"{self.name} returned {vectors.shape}, expected {(len(batch), self.dimensions)}"
                )
            out.append(vectors)
        normalised: np.ndarray = normalise(np.vstack(out))
        return normalised

    def embed_one(self, text: str) -> np.ndarray:
        vector: np.ndarray = self.embed([text])[0]
        return vector

    def health(self) -> tuple[bool, str]:
        """Cheap liveness probe used by /health."""
        try:
            self.embed_one("health check")
        except Exception as exc:
            return False, f"{self.name}: {exc}"
        return True, f"{self.name}: ok"


def normalise(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows; zero rows are left as zeros rather than becoming NaN."""
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    out: np.ndarray = np.asarray(array / norms, dtype=np.float32)
    return out
