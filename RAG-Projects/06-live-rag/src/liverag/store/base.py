"""The vector store protocol.

Three operations matter here that a static RAG system never needs:

* **upsert by chunk id**, so a document that changes replaces its own chunks
  rather than accumulating copies of itself;
* **delete by document id**, because a document that shrinks from ten chunks to
  six must not leave four orphans that still answer queries with deleted text —
  the single most common bug in incremental indexing;
* **revision lookup**, so the answer cache can ask "has any chunk I cited
  changed?" without re-running the query.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from liverag.models import Chunk


@runtime_checkable
class VectorStore(Protocol):
    @property
    def name(self) -> str: ...

    def ensure_ready(self) -> None:
        """Create the collection if it does not exist. Idempotent."""
        ...

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Insert or replace by ``chunk_id``."""
        ...

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of a document. Returns how many were removed."""
        ...

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[Chunk, float]]:
        """Nearest neighbours by cosine similarity, newest-first on ties."""
        ...

    def revisions(self, chunk_ids: list[str]) -> dict[str, str]:
        """Current revision of each chunk that still exists."""
        ...

    def count(self) -> int: ...

    def chunks(self) -> list[Chunk]:
        """Every chunk. Used by the dashboard and the eval, never on the query path."""
        ...
