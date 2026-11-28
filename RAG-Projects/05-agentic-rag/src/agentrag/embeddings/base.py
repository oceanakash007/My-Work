"""The embedding interface.

Two properties every implementation must hold, both load-bearing elsewhere:

* **Unit norm.** Every vector returned is L2-normalised, so cosine similarity
  is a dot product and the retrieval code never has to normalise defensively.
* **A fingerprint.** ``fingerprint`` identifies the provider, model and
  dimension. It is written into the persisted index; loading an index whose
  fingerprint differs from the live embedder is refused rather than tolerated.
  Silently mixing vectors from two models produces a system that still returns
  results, still looks healthy, and ranks by noise -- the worst failure mode
  available, because nothing alerts.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]


@runtime_checkable
class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    def encode(self, texts: list[str]) -> Vector:
        """Return an (n, dim) float32 array of unit-norm row vectors."""
        ...


def l2_normalise(matrix: Vector) -> Vector:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # A zero vector (empty text) would divide by zero. Returning it unchanged
    # keeps it at distance 0 from nothing, which is the honest behaviour: an
    # empty string should match nothing rather than match everything.
    np.maximum(norms, 1e-12, out=norms)
    normalised: Vector = (matrix / norms).astype(np.float32)
    return normalised


def cosine(a: Vector, b: Vector) -> Vector:
    """Cosine similarity of every row of ``a`` against every row of ``b``."""
    return np.asarray(a @ b.T, dtype=np.float32)
