"""SQLite chunk store + index manifest.

The manifest is the piece most tutorials omit and every production incident
eventually requires. It records the exact embedding-provider fingerprint and
chunking configuration that produced the on-disk vectors. At startup we compare
it against the live config:

  * identical            -> load and serve
  * different            -> refuse to serve stale vectors; either re-index or
                            fail loudly, never silently mix embedding spaces

Mixing embedding spaces is a genuinely nasty failure because nothing crashes:
the index returns results, the scores look plausible, and answer quality
quietly drops by 30% with no error anywhere. Hence a hard check.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from ragscratch.models import Chunk, ChunkSpan, ChunkStrategy

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL,
    source_path   TEXT NOT NULL,
    chunk_index   INTEGER NOT NULL,
    text          TEXT NOT NULL,
    strategy      TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    span_json     TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);

CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    source_path  TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    n_chunks     INTEGER NOT NULL,
    indexed_at   TEXT NOT NULL
);
"""


class IndexFingerprintMismatch(RuntimeError):
    """The on-disk index was built with a different embedding model or chunking
    config than the one currently configured."""


@dataclass
class Manifest:
    manifest_id: str
    embedding_fingerprint: str
    index_fingerprint: str
    chunking: dict[str, object]
    dimensions: int
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    n_chunks: int = 0
    n_documents: int = 0
    schema_version: int = 1

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.updated_at = datetime.now(UTC).isoformat()
        tmp = directory / "manifest.json.tmp"
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(directory / "manifest.json")

    @classmethod
    def load(cls, directory: Path) -> Manifest | None:
        path = directory / "manifest.json"
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def assert_compatible(self, embedding_fingerprint: str, index_fingerprint: str) -> None:
        problems = []
        if self.embedding_fingerprint != embedding_fingerprint:
            problems.append(
                f"embedding: index built with {self.embedding_fingerprint!r}, "
                f"config wants {embedding_fingerprint!r}"
            )
        if self.index_fingerprint != index_fingerprint:
            problems.append(
                f"chunking/config: index built with {self.index_fingerprint!r}, "
                f"config wants {index_fingerprint!r}"
            )
        if problems:
            raise IndexFingerprintMismatch(
                "on-disk index is incompatible with the current configuration:\n  - "
                + "\n  - ".join(problems)
                + "\n\nFix: re-index with `rag ingest --force`, or revert the config change. "
                "See docs/OPERATIONS.md -> 'Index / embedding-model mismatch'."
            )


class ChunkStore:
    """SQLite-backed chunk text + metadata store."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # WAL lets the API read while an ingest writes.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        with closing(self._conn.cursor()) as cur:
            cur.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ #

    def upsert_chunks(self, chunks: Iterable[Chunk]) -> int:
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.source_path,
                c.chunk_index,
                c.text,
                c.strategy.value,
                c.content_hash,
                c.span.model_dump_json(),
                json.dumps(c.metadata, default=str),
            )
            for c in chunks
        ]
        if not rows:
            return 0
        with closing(self._conn.cursor()) as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, source_path, chunk_index, text, "
                "strategy, content_hash, span_json, metadata_json) "
                "VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(chunk_id) DO UPDATE SET text=excluded.text, "
                "span_json=excluded.span_json, metadata_json=excluded.metadata_json",
                rows,
            )
        self._conn.commit()
        return len(rows)

    def record_document(
        self, doc_id: str, source_path: str, content_hash: str, n_chunks: int
    ) -> None:
        with closing(self._conn.cursor()) as cur:
            cur.execute(
                "INSERT INTO documents (doc_id, source_path, content_hash, n_chunks, indexed_at) "
                "VALUES (?,?,?,?,?) ON CONFLICT(doc_id) DO UPDATE SET "
                "content_hash=excluded.content_hash, n_chunks=excluded.n_chunks, "
                "indexed_at=excluded.indexed_at, source_path=excluded.source_path",
                (doc_id, source_path, content_hash, n_chunks, datetime.now(UTC).isoformat()),
            )
        self._conn.commit()

    def document_hash(self, doc_id: str) -> str | None:
        with closing(self._conn.cursor()) as cur:
            row = cur.execute(
                "SELECT content_hash FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return row["content_hash"] if row else None

    def chunk_ids_for_document(self, doc_id: str) -> list[str]:
        with closing(self._conn.cursor()) as cur:
            rows = cur.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        return [r["chunk_id"] for r in rows]

    def delete_document(self, doc_id: str) -> list[str]:
        removed = self.chunk_ids_for_document(doc_id)
        with closing(self._conn.cursor()) as cur:
            cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        return removed

    def existing_hashes(self, content_hashes: list[str]) -> set[str]:
        """Which of these chunk content hashes are already indexed? Used to skip
        re-embedding unchanged chunks when a document is edited in place."""
        if not content_hashes:
            return set()
        found: set[str] = set()
        for i in range(0, len(content_hashes), 500):
            batch = content_hashes[i : i + 500]
            placeholders = ",".join("?" * len(batch))
            with closing(self._conn.cursor()) as cur:
                rows = cur.execute(
                    f"SELECT DISTINCT content_hash FROM chunks WHERE content_hash IN ({placeholders})",
                    batch,
                ).fetchall()
            found.update(r["content_hash"] for r in rows)
        return found

    # ------------------------------------------------------------------ #

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            source_path=row["source_path"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            span=ChunkSpan.model_validate_json(row["span_json"]),
            strategy=ChunkStrategy(row["strategy"]),
            content_hash=row["content_hash"],
            metadata=json.loads(row["metadata_json"]),
        )

    def get(self, chunk_id: str) -> Chunk | None:
        with closing(self._conn.cursor()) as cur:
            row = cur.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def get_many(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        out: dict[str, Chunk] = {}
        for i in range(0, len(chunk_ids), 500):
            batch = chunk_ids[i : i + 500]
            placeholders = ",".join("?" * len(batch))
            with closing(self._conn.cursor()) as cur:
                rows = cur.execute(
                    f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", batch
                ).fetchall()
            for row in rows:
                out[row["chunk_id"]] = self._row_to_chunk(row)
        return out

    def iter_chunks(self) -> Iterator[Chunk]:
        with closing(self._conn.cursor()) as cur:
            for row in cur.execute("SELECT * FROM chunks ORDER BY doc_id, chunk_index"):
                yield self._row_to_chunk(row)

    def count(self) -> int:
        with closing(self._conn.cursor()) as cur:
            return int(cur.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])

    def document_count(self) -> int:
        with closing(self._conn.cursor()) as cur:
            return int(cur.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"])

    def list_documents(self) -> list[dict[str, object]]:
        with closing(self._conn.cursor()) as cur:
            rows = cur.execute(
                "SELECT doc_id, source_path, content_hash, n_chunks, indexed_at FROM documents ORDER BY indexed_at DESC"
            ).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "source_path": r["source_path"],
                "content_hash": r["content_hash"],
                "n_chunks": r["n_chunks"],
                "indexed_at": r["indexed_at"],
            }
            for r in rows
        ]
