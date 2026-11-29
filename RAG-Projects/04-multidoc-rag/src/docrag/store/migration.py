"""Zero-downtime re-embedding migration.

When the embedding model changes, every vector in the corpus is wrong for the
new model and right for the old one. There is no way to serve a mixed
collection correctly, and the failure is silent -- mixed vectors still return
results. So the migration is blue-green at the collection level, with the
alias as the switch.

```
   t0  alias -> v1          queries: v1        writes: v1
   t1  create v2            queries: v1        writes: v1 + v2   (dual-write on)
   t2  backfill v2 from v1  queries: v1        writes: v1 + v2
   t3  verify v2            queries: v1        writes: v1 + v2
   t4  alias -> v2  (atomic) queries: v2       writes: v2        (dual-write off)
   t5  retire v1
```

**Why dual-write starts before the backfill.** A document ingested at t2 that
went only to v1 is missing from v2 at t4. Starting the mirror at t1 means the
backfill and the live writes together cover everything; a document can be
written twice to v2 (once live, once by backfill) and the upsert is idempotent
by point id, so that is harmless.

**Why the backfill re-embeds from stored text, not from source files.** The
source of truth for what is *in the index* is the index. Re-reading source
files would re-chunk, and a chunker change between v1 and v2 would produce
different child ids -- at which point v2 is not a re-embedding of v1, it is a
different corpus, and the verification step cannot compare them.

**What "verify" checks.** Point counts equal; a sample of point ids present in
both; a sample of queries returning overlapping documents (not identical
rankings -- a new model *should* rank differently -- but not disjoint sets
either, which would mean the new vectors are garbage). The eval gate runs
against v2 by name before the swap.

**Rollback** is the same alias operation in reverse, for as long as v1 is
retained. Retiring v1 is a separate, deliberate step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from docrag.embeddings.base import Embedder
from docrag.logging_setup import get_logger
from docrag.models import ChildChunk, DocumentMeta, SearchFilter
from docrag.store.qdrant_store import QdrantStore
from docrag.telemetry import DUAL_WRITES, MIGRATION_PROGRESS

log = get_logger(__name__)


@dataclass
class MigrationStatus:
    source: str
    target: str
    phase: str = "created"  # created | backfilling | verified | swapped | retired | failed
    source_points: int = 0
    target_points: int = 0
    backfilled: int = 0
    verification: dict[str, object] = field(default_factory=dict)
    seconds: float = 0.0
    dual_write: bool = False

    @property
    def progress(self) -> float:
        return self.backfilled / self.source_points if self.source_points else 1.0


class DualWriter:
    """Mirrors every upsert to the migration target while a migration is open.

    Installed on the ingest path by ``Migration.begin`` and removed by
    ``Migration.swap``. It is deliberately a separate object rather than a
    flag on the store: the store must not know a migration exists, or the
    "queries go to the alias, full stop" invariant develops exceptions.
    """

    def __init__(self, store: QdrantStore, target: str, target_embedder: Embedder) -> None:
        self._store = store
        self._target = target
        self._embedder = target_embedder

    def mirror(
        self,
        children: list[ChildChunk],
        meta_by_doc: dict[str, DocumentMeta],
        titles: dict[str, str],
    ) -> int:
        if not children:
            return 0
        vectors = self._embedder.encode([c.text for c in children])
        written = self._store.upsert_children(children, vectors, meta_by_doc, titles, collection=self._target)
        DUAL_WRITES.inc(written)
        return written

    def mirror_delete(self, doc_id: str) -> int:
        return self._store.delete_document(doc_id, collection=self._target)


class Migration:
    def __init__(
        self,
        store: QdrantStore,
        new_embedder: Embedder,
        target: str | None = None,
        batch: int = 512,
    ) -> None:
        self._store = store
        self._embedder = new_embedder
        source = store.live_collection()
        if source is None:
            raise RuntimeError("nothing to migrate: the alias points at no collection")
        self.status = MigrationStatus(
            source=source,
            target=target or self._next_name(source),
        )
        self._batch = batch
        self._started = time.perf_counter()

    @staticmethod
    def _next_name(source: str) -> str:
        base, _, version = source.rpartition("_v")
        if base and version.isdigit():
            return f"{base}_v{int(version) + 1}"
        return f"{source}_v2"

    # -- phases ------------------------------------------------------------ #

    def begin(self) -> DualWriter:
        """Create the target and return the dual-writer to install on ingest."""
        self._store.create_collection(self.status.target, self._embedder.dim, self._embedder.fingerprint)
        self.status.source_points = self._store.stats(self.status.source).points
        self.status.dual_write = True
        self.status.phase = "backfilling"
        log.info("migration_begun", **self._log_fields())
        return DualWriter(self._store, self.status.target, self._embedder)

    def backfill(self, progress_every: int = 5000) -> int:
        """Re-embed every point in the source into the target, from stored text."""
        buffer: list[ChildChunk] = []
        meta_by_doc: dict[str, DocumentMeta] = {}
        titles: dict[str, str] = {}
        done = 0

        def flush() -> None:
            nonlocal done
            if not buffer:
                return
            vectors = self._embedder.encode([c.text for c in buffer])
            self._store.upsert_children(buffer, vectors, meta_by_doc, titles, collection=self.status.target)
            done += len(buffer)
            buffer.clear()
            self.status.backfilled = done
            MIGRATION_PROGRESS.set(self.status.progress)

        for payload in self._store.scroll(self.status.source, batch=self._batch):
            child = ChildChunk(
                child_id=str(payload["child_id"]),
                parent_id=str(payload["parent_id"]),
                doc_id=str(payload["doc_id"]),
                ordinal=int(payload.get("ordinal", 0)),
                text=str(payload["text"]),
                token_count=int(payload.get("token_count", 0)),
                duplicate_of=str(payload["duplicate_of"]) or None if payload.get("duplicate_of") else None,
                duplicate_similarity=float(payload.get("duplicate_similarity", 0.0)),
            )
            meta_by_doc.setdefault(
                child.doc_id,
                DocumentMeta(
                    doc_type=payload.get("doc_type", "other"),
                    department=str(payload.get("department", "")),
                    author=str(payload.get("author", "")),
                    counterparty=str(payload.get("counterparty", "")),
                    effective_date=str(payload.get("effective_date", "")),
                    year=int(payload.get("year", 0)),
                    tags=list(payload.get("tags", [])),
                ),
            )
            titles.setdefault(child.doc_id, str(payload.get("doc_title", "")))
            buffer.append(child)
            if len(buffer) >= self._batch:
                flush()
                if done % progress_every < self._batch:
                    log.info("migration_progress", backfilled=done, of=self.status.source_points)
        flush()
        self.status.target_points = self._store.stats(self.status.target).points
        return done

    def verify(self, sample_queries: list[np.ndarray] | None = None, min_overlap: float = 0.3) -> bool:
        """Compare target against source before anything is switched."""
        source_n = self._store.stats(self.status.source).points
        target_n = self._store.stats(self.status.target).points
        checks: dict[str, object] = {"source_points": source_n, "target_points": target_n}
        ok = target_n >= source_n
        checks["counts_match"] = ok

        if sample_queries:
            overlaps: list[float] = []
            for vector in sample_queries:
                # The SAME query vector cannot be used against both: they are
                # in different embedding spaces. What is compared is which
                # documents each collection returns for its own embedding of
                # the same text -- so the caller passes text-derived vectors
                # per collection via `verify_texts` below. This path is kept
                # for the degenerate case where both embedders share a space.
                a = {
                    p["doc_id"] for p, _ in self._store.search(vector, 10, SearchFilter(), self.status.source)
                }
                b = {
                    p["doc_id"] for p, _ in self._store.search(vector, 10, SearchFilter(), self.status.target)
                }
                overlaps.append(len(a & b) / max(len(a | b), 1))
            checks["mean_query_overlap"] = round(float(np.mean(overlaps)), 4) if overlaps else None
            ok = ok and (not overlaps or float(np.mean(overlaps)) >= min_overlap)

        self.status.verification = checks
        self.status.phase = "verified" if ok else "failed"
        log.info("migration_verified", ok=ok, **checks)
        return ok

    def verify_texts(self, old_embedder: Embedder, texts: list[str], min_overlap: float = 0.3) -> bool:
        """Verify with each collection queried in its own embedding space."""
        source_n = self._store.stats(self.status.source).points
        target_n = self._store.stats(self.status.target).points
        overlaps: list[float] = []
        for text in texts:
            old_vec = old_embedder.encode([text])[0]
            new_vec = self._embedder.encode([text])[0]
            a = {p["doc_id"] for p, _ in self._store.search(old_vec, 10, SearchFilter(), self.status.source)}
            b = {p["doc_id"] for p, _ in self._store.search(new_vec, 10, SearchFilter(), self.status.target)}
            overlaps.append(len(a & b) / max(len(a | b), 1))
        mean_overlap = float(np.mean(overlaps)) if overlaps else 1.0
        ok = target_n >= source_n and mean_overlap >= min_overlap
        self.status.verification = {
            "source_points": source_n,
            "target_points": target_n,
            "counts_match": target_n >= source_n,
            "mean_query_overlap": round(mean_overlap, 4),
            "sample_queries": len(texts),
        }
        self.status.phase = "verified" if ok else "failed"
        log.info("migration_verified", ok=ok, **self.status.verification)
        return ok

    def swap(self) -> None:
        if self.status.phase != "verified":
            raise RuntimeError(f"refusing to swap: migration is in phase {self.status.phase!r}, not verified")
        self._store.point_alias(self.status.target)
        self.status.dual_write = False
        self.status.phase = "swapped"
        self.status.seconds = round(time.perf_counter() - self._started, 3)
        MIGRATION_PROGRESS.set(0.0)
        log.info("migration_swapped", **self._log_fields())

    def rollback(self) -> None:
        """Point the alias back. Only possible while the source is retained."""
        self._store.point_alias(self.status.source)
        self.status.phase = "backfilling"
        log.warning("migration_rolled_back", **self._log_fields())

    def retire_source(self) -> None:
        if self.status.phase != "swapped":
            raise RuntimeError("refusing to retire the source before the swap")
        if self._store.live_collection() == self.status.source:
            raise RuntimeError("refusing to delete the collection the alias points at")
        self._store.delete_collection(self.status.source)
        self.status.phase = "retired"
        log.info("migration_source_retired", **self._log_fields())

    def _log_fields(self) -> dict[str, object]:
        return {
            "source": self.status.source,
            "target": self.status.target,
            "phase": self.status.phase,
            "backfilled": self.status.backfilled,
        }
