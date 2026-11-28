"""Qdrant in **server** mode.

Embedded Qdrant (`QdrantClient(path=...)`) is deliberately not supported here,
and the reason is specific to this system rather than a general preference: the
embedded client takes an exclusive lock on its storage directory. A live RAG
deployment has an ingestion worker writing continuously and an API process
reading continuously, and those are different processes. With embedded Qdrant
the second one to start simply fails, and the usual "fix" — putting the worker
and the API in one process — removes the ability to scale or restart them
independently, which is most of the reason to have a queue at all.

So: server mode, brought up by docker-compose, and `MemoryStore` for the
single-process offline path. That is an honest split rather than a limitation
discovered in production.

Two Qdrant-specific choices worth recording:

* **Chunk ids are hashed to UUIDs.** Qdrant point ids must be unsigned integers
  or UUIDs; our ids are strings like ``c_1a2b…``. A deterministic UUID5 keeps
  the mapping stable across restarts, which is what makes upsert-by-id work at
  all.
* **`published_at` is indexed as an integer timestamp.** Filtering by recency
  server-side (rather than fetching and discarding) is what keeps the candidate
  fetch cheap once the index holds months of a news feed.
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from liverag.logging_setup import get_logger
from liverag.models import Chunk, SourceKind
from liverag.settings import StoreSettings

log = get_logger(__name__)

NAMESPACE = uuid.UUID("6f1b6d9e-1f5a-4a2a-9a8e-0a4f7b2c5d31")


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, chunk_id))


class QdrantStore:
    """Server-mode Qdrant with upsert-by-id and delete-by-document."""

    name = "qdrant"

    def __init__(self, settings: StoreSettings, dim: int) -> None:
        from qdrant_client import QdrantClient

        self._s = settings
        self._dim = dim
        self._client = QdrantClient(
            url=settings.url,
            api_key=settings.api_key or None,
            timeout=int(settings.timeout_seconds),
        )

    def ensure_ready(self) -> None:
        from qdrant_client import models as qm

        existing = {c.name for c in self._client.get_collections().collections}
        if self._s.collection not in existing:
            self._client.create_collection(
                collection_name=self._s.collection,
                vectors_config=qm.VectorParams(size=self._dim, distance=qm.Distance.COSINE),
            )
        # Payload indexes, created every time because creation is idempotent
        # and a missing index turns every recency filter into a full scan.
        for field, schema in (
            ("doc_id", qm.PayloadSchemaType.KEYWORD),
            ("source", qm.PayloadSchemaType.KEYWORD),
            ("published_ts", qm.PayloadSchemaType.INTEGER),
        ):
            try:
                self._client.create_payload_index(self._s.collection, field_name=field, field_schema=schema)
            except Exception as exc:  # pragma: no cover - already-exists is the normal case
                log.debug("payload_index_exists", field=field, detail=str(exc)[:120])

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client import models as qm

        if not chunks:
            return
        points = [
            qm.PointStruct(id=point_id(chunk.chunk_id), vector=[float(v) for v in vector], payload=_payload(chunk))
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(points), self._s.upsert_batch):
            self._client.upsert(self._s.collection, points=points[start : start + self._s.upsert_batch], wait=True)

    def delete_document(self, doc_id: str) -> int:
        from qdrant_client import models as qm

        # Counted before deleting: Qdrant's delete response does not report how
        # many points matched, and "how many orphans did that clean up?" is the
        # number an operator replaying a fix actually wants.
        selector = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        before = self._client.count(self._s.collection, count_filter=selector, exact=True).count
        if before:
            self._client.delete(self._s.collection, points_selector=qm.FilterSelector(filter=selector), wait=True)
        return int(before)

    def search(self, vector: np.ndarray, limit: int) -> list[tuple[Chunk, float]]:
        found = self._client.query_points(
            self._s.collection,
            query=[float(v) for v in vector],
            limit=limit,
            with_payload=True,
        ).points
        return [(_chunk(point.payload or {}), float(point.score)) for point in found]

    def revisions(self, chunk_ids: list[str]) -> dict[str, str]:
        if not chunk_ids:
            return {}
        records = self._client.retrieve(self._s.collection, ids=[point_id(c) for c in chunk_ids], with_payload=True)
        return {str((r.payload or {}).get("chunk_id", "")): str((r.payload or {}).get("revision", "")) for r in records}

    def count(self) -> int:
        return int(self._client.count(self._s.collection, exact=True).count)

    def chunks(self) -> list[Chunk]:
        out: list[Chunk] = []
        offset = None
        while True:
            points, offset = self._client.scroll(self._s.collection, limit=512, offset=offset, with_payload=True)
            out.extend(_chunk(p.payload or {}) for p in points)
            if offset is None:
                break
        return out


def _payload(chunk: Chunk) -> dict[str, Any]:
    data = chunk.dump()
    # A sortable, filterable integer alongside the ISO string: Qdrant cannot
    # range-filter on a datetime string, and a recency filter is the one filter
    # this system always wants.
    data["published_ts"] = int(chunk.published_at.timestamp())
    data["entities"] = list(chunk.entities)
    return data


def _chunk(payload: dict[str, Any]) -> Chunk:
    data = {k: v for k, v in payload.items() if k != "published_ts"}
    data["entities"] = tuple(data.get("entities") or ())
    data["kind"] = SourceKind(data.get("kind", SourceKind.REFERENCE.value))
    return Chunk.model_validate(data)
