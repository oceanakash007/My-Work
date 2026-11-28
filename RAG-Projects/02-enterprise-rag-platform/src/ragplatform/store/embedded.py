"""Embedded reference vector store: SQLite metadata + numpy vectors.

Why this exists alongside the Milvus and Elasticsearch adapters
--------------------------------------------------------------
It is the *executable specification* of the ACL contract. The conformance suite
runs against every backend, and this one is the backend that is always
available — in unit tests, in CI, on a laptop with no Docker — so a regression
in the shared retrieval or governance code is caught immediately rather than
only when someone spins up a cluster.

It is also a legitimate deployment target for small single-node installations,
and the honest scaling limits are stated in `health()` and in OPERATIONS.md
rather than discovered in production.

How the pre-filter works here
-----------------------------
Chunks are partitioned by `(tenant_id, frozenset(acl))` into *shards*. A search
resolves which shards the scope may read, and only those shards' vectors are
ever multiplied. That is a genuine pre-filter with the same property the
distributed backends have: unauthorised vectors are not scored, not ranked, and
not timed. It is not a post-filter with extra steps.

The shard layout also makes the isolation argument easy to audit: there is one
place where shard keys are selected, and it is six lines long.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from ragplatform.logging_setup import get_logger
from ragplatform.models import Chunk, Role, ScoredChunk
from ragplatform.store.base import SearchFilter, VectorStore

log = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,
    tenant_id      TEXT NOT NULL,
    doc_id         TEXT NOT NULL,
    acl            TEXT NOT NULL,
    text           TEXT NOT NULL,
    chunk_index    INTEGER NOT NULL,
    page           INTEGER NOT NULL,
    content_hash   TEXT NOT NULL,
    classification TEXT NOT NULL,
    metadata_json  TEXT NOT NULL,
    vector         BLOB NOT NULL
);
-- Tenant is the leading column of every index. Any query plan that does not
-- start by narrowing to one tenant is a query plan we do not want to exist.
CREATE INDEX IF NOT EXISTS idx_tenant       ON chunks(tenant_id);
CREATE INDEX IF NOT EXISTS idx_tenant_doc   ON chunks(tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_tenant_acl   ON chunks(tenant_id, acl);
"""

ShardKey = tuple[str, frozenset[Role]]


class EmbeddedVectorStore(VectorStore):
    name = "embedded"

    def __init__(self, path: Path, dimensions: int) -> None:
        self.path = path
        self.dimensions = dimensions
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        with closing(self._conn.cursor()) as cur:
            cur.executescript(SCHEMA)
        self._conn.commit()

        #: shard key -> (chunk_ids, stacked unit vectors)
        self._shards: dict[ShardKey, tuple[list[str], np.ndarray]] = {}
        self._dirty = True

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        if not chunks:
            return 0

        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            array = np.asarray(vector, dtype=np.float32)
            if array.shape != (self.dimensions,):
                raise ValueError(
                    f"vector for {chunk.chunk_id} has shape {array.shape}, "
                    f"store expects ({self.dimensions},) — embedding-model/index mismatch"
                )
            rows.append(
                (
                    chunk.chunk_id,
                    chunk.tenant_id,
                    chunk.doc_id,
                    _encode_acl(chunk.acl),
                    chunk.text,
                    chunk.chunk_index,
                    chunk.page,
                    chunk.content_hash,
                    chunk.classification,
                    json.dumps(chunk.metadata, default=str),
                    array.tobytes(),
                )
            )

        with self._lock, closing(self._conn.cursor()) as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, tenant_id, doc_id, acl, text, chunk_index, "
                "page, content_hash, classification, metadata_json, vector) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(chunk_id) DO UPDATE SET text=excluded.text, acl=excluded.acl, "
                "vector=excluded.vector, metadata_json=excluded.metadata_json, "
                "classification=excluded.classification",
                rows,
            )
            self._conn.commit()
            self._dirty = True
        return len(rows)

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock, closing(self._conn.cursor()) as cur:
            # The tenant predicate is not redundant: it makes a cross-tenant
            # delete impossible even if a doc_id collides across tenants.
            cur.execute(
                "DELETE FROM chunks WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id)
            )
            removed = cur.rowcount
            self._conn.commit()
            self._dirty = True
        return int(removed)

    def delete_tenant(self, tenant_id: str) -> int:
        with self._lock, closing(self._conn.cursor()) as cur:
            cur.execute("DELETE FROM chunks WHERE tenant_id = ?", (tenant_id,))
            removed = cur.rowcount
            self._conn.commit()
            self._dirty = True
        return int(removed)

    def update_document_acl(self, tenant_id: str, doc_id: str, acl: frozenset[Role]) -> int:
        with self._lock, closing(self._conn.cursor()) as cur:
            cur.execute(
                "UPDATE chunks SET acl = ? WHERE tenant_id = ? AND doc_id = ?",
                (_encode_acl(acl), tenant_id, doc_id),
            )
            changed = cur.rowcount
            self._conn.commit()
            self._dirty = True
        return int(changed)

    # ------------------------------------------------------------------ #
    # Shard index
    # ------------------------------------------------------------------ #

    def _rebuild_shards(self) -> None:
        buckets: dict[ShardKey, list[tuple[str, np.ndarray]]] = defaultdict(list)
        with closing(self._conn.cursor()) as cur:
            for row in cur.execute("SELECT chunk_id, tenant_id, acl, vector FROM chunks"):
                key: ShardKey = (row["tenant_id"], _decode_acl(row["acl"]))
                buckets[key].append(
                    (row["chunk_id"], np.frombuffer(row["vector"], dtype=np.float32))
                )

        self._shards = {
            key: ([cid for cid, _ in items], np.vstack([v for _, v in items]))
            for key, items in buckets.items()
            if items
        }
        self._dirty = False
        log.debug(
            "shards_rebuilt",
            shards=len(self._shards),
            chunks=sum(len(c) for c, _ in self._shards.values()),
        )

    def _ensure_shards(self) -> None:
        if self._dirty:
            self._rebuild_shards()

    def _visible_shards(self, flt: SearchFilter) -> list[ShardKey]:
        """The entire access-control decision, in one place.

        A shard is visible iff it belongs to the caller's tenant AND (the caller
        reads tenant-wide OR their roles intersect the shard's ACL).
        """
        return [
            key
            for key in self._shards
            if key[0] == flt.tenant_id and (flt.tenant_wide or bool(flt.roles & key[1]))
        ]

    # ------------------------------------------------------------------ #
    # Read path
    # ------------------------------------------------------------------ #

    def _search_filtered(
        self, query_vector: Sequence[float], flt: SearchFilter, top_k: int
    ) -> list[ScoredChunk]:
        with self._lock:
            self._ensure_shards()
            shards = self._visible_shards(flt)
            if not shards:
                return []

            query = np.asarray(query_vector, dtype=np.float32)
            if query.shape != (self.dimensions,):
                raise ValueError(
                    f"query vector has shape {query.shape}, store expects ({self.dimensions},)"
                )

            scored: list[tuple[float, str]] = []
            for key in shards:
                chunk_ids, matrix = self._shards[key]
                # Only authorised vectors are ever multiplied. This is what
                # makes it a pre-filter rather than a post-filter.
                sims = matrix @ query
                k = min(top_k, len(chunk_ids))
                top = (
                    np.argpartition(-sims, k - 1)[:k]
                    if k < len(chunk_ids)
                    else np.arange(len(chunk_ids))
                )
                scored.extend((float(sims[i]), chunk_ids[i]) for i in top)

            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            best = scored[:top_k]
            if not best:
                return []

            chunks = self._fetch(tuple(cid for _, cid in best))

        out: list[ScoredChunk] = []
        for score, chunk_id in best:
            chunk = chunks.get(chunk_id)
            if chunk is None:
                continue
            # ONLY query narrowing here. Applying `flt.authorises` at this
            # point would silently rescue a bug in `_visible_shards`, which is
            # exactly how a broken backend passes a conformance suite: the
            # post-filter hides the leak instead of the test exposing it.
            if not flt.narrows(chunk):
                continue
            out.append(ScoredChunk(chunk=chunk, score=score, stage_scores={"cosine": score}))
        return out

    def _fetch(self, chunk_ids: tuple[str, ...]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" * len(chunk_ids))
        with closing(self._conn.cursor()) as cur:
            rows = cur.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
            ).fetchall()
        return {row["chunk_id"]: _row_to_chunk(row) for row in rows}

    def get(self, chunk_id: str) -> Chunk | None:
        return self._fetch((chunk_id,)).get(chunk_id)

    def count(self, tenant_id: str | None = None) -> int:
        with closing(self._conn.cursor()) as cur:
            if tenant_id is None:
                row = cur.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
            else:
                row = cur.execute(
                    "SELECT COUNT(*) AS n FROM chunks WHERE tenant_id = ?", (tenant_id,)
                ).fetchone()
        return int(row["n"])

    def iter_chunks(self, tenant_id: str) -> Iterable[Chunk]:
        def _gen() -> Iterator[Chunk]:
            with closing(self._conn.cursor()) as cur:
                for row in cur.execute(
                    "SELECT * FROM chunks WHERE tenant_id = ? ORDER BY doc_id, chunk_index",
                    (tenant_id,),
                ):
                    yield _row_to_chunk(row)

        return _gen()

    def tenants(self) -> list[str]:
        with closing(self._conn.cursor()) as cur:
            return [r["tenant_id"] for r in cur.execute("SELECT DISTINCT tenant_id FROM chunks")]

    # ------------------------------------------------------------------ #

    def health(self) -> tuple[bool, str]:
        total = self.count()
        if total > 500_000:
            return False, (
                f"embedded: {total} chunks exceeds the ~500k single-node guidance; "
                "migrate to the milvus or elasticsearch backend"
            )
        return True, f"embedded: ok ({total} chunks, {len(self._shards)} shards)"

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# --------------------------------------------------------------------------- #


def _encode_acl(acl: frozenset[Role] | set[Role]) -> str:
    """Sorted, delimiter-wrapped so a LIKE '%|legal|%' predicate is exact and a
    role name can never be a prefix of another."""
    return "|" + "|".join(sorted(r.value for r in acl)) + "|"


def _decode_acl(encoded: str) -> frozenset[Role]:
    return frozenset(Role(part) for part in encoded.strip("|").split("|") if part)


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        tenant_id=row["tenant_id"],
        acl=_decode_acl(row["acl"]),
        text=row["text"],
        chunk_index=row["chunk_index"],
        page=row["page"],
        content_hash=row["content_hash"],
        classification=row["classification"],
        metadata=json.loads(row["metadata_json"]),
    )
