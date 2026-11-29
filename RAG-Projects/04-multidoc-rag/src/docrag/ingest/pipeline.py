"""The ingestion pipeline: idempotent, incremental, parallel.

Three properties, in the order they matter.

**Idempotent.** Ingesting the same document twice does nothing the second
time. The manifest records each document's content hash; an unchanged
document is skipped before it is chunked, embedded or written. This is not an
optimisation -- it is what makes "re-run the ingest" a safe answer to "did it
finish?", and it is what makes the pipeline restartable after a crash without
double-writing.

**Incremental.** A changed document is a delete followed by an insert, in
that order, under the same document id. A deleted document's points are
removed by filter and the removal is confirmed by count. Nothing here ever
rebuilds the collection to apply a change.

**Parallel where it pays.** Chunking and fingerprinting are CPU-cheap;
embedding is the cost. Documents are prepared by a thread pool, then children
are embedded in large batches across documents rather than one document at a
time -- because an embedding API's throughput is set by batch size, and 300
calls of 5 texts are ten times slower than 5 calls of 300. Dedup is the one
step that is deliberately *serial*: the LSH index is order-dependent, and two
workers inserting concurrently would elect two canonicals for one family.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from docrag.embeddings.base import Embedder
from docrag.ingest.chunker import chunk_document
from docrag.ingest.dedup import Deduplicator
from docrag.logging_setup import get_logger
from docrag.models import (
    ChildChunk,
    Document,
    DocumentMeta,
    IngestOutcome,
    IngestRecord,
    IngestReport,
    ParentChunk,
)
from docrag.settings import Settings
from docrag.store.qdrant_store import QdrantStore
from docrag.telemetry import DEDUP_FLAGGED, DOCS_INGESTED, INGEST_LATENCY, stage_span

log = get_logger(__name__)

MANIFEST_VERSION = 1


@dataclass
class Manifest:
    """What has been ingested, by content hash, plus the dedup index.

    One file, written atomically. The dedup signatures live here rather than
    in the vector store because they are ingest-time state that no query
    needs, and keeping them out of the payloads keeps every point smaller.
    """

    documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    parents: dict[str, dict[str, Any]] = field(default_factory=dict)
    dedup_signatures: dict[str, list[int]] = field(default_factory=dict)
    dedup_digits: dict[str, list[str]] = field(default_factory=dict)
    embedder: str = ""
    collection: str = ""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MANIFEST_VERSION,
            "dedup_scheme": Deduplicator.SCHEME,
            "embedder": self.embedder,
            "collection": self.collection,
            "documents": self.documents,
            "parents": self.parents,
            "dedup_signatures": self.dedup_signatures,
            "dedup_digits": self.dedup_digits,
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def load(path: Path) -> Manifest:
        if not path.exists():
            return Manifest()
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != MANIFEST_VERSION:
            raise ValueError(f"manifest at {path} has version {data.get('version')}")
        if data.get("dedup_scheme", Deduplicator.SCHEME) != Deduplicator.SCHEME:
            raise ValueError(
                f"manifest at {path} carries dedup signatures from scheme "
                f"{data.get('dedup_scheme')!r}; this build uses {Deduplicator.SCHEME!r}. "
                "Rebuild with `dr ingest --rebuild`."
            )
        return Manifest(
            documents=data.get("documents", {}),
            parents=data.get("parents", {}),
            dedup_signatures=data.get("dedup_signatures", {}),
            dedup_digits=data.get("dedup_digits", {}),
            embedder=data.get("embedder", ""),
            collection=data.get("collection", ""),
        )


@dataclass
class _Prepared:
    document: Document
    parents: list[ParentChunk]
    children: list[ChildChunk]


class IngestPipeline:
    def __init__(
        self,
        settings: Settings,
        store: QdrantStore,
        embedder: Embedder,
        manifest: Manifest | None = None,
        collection: str | None = None,
    ) -> None:
        self._s = settings
        self._store = store
        self._embedder = embedder
        self._collection = collection
        self.manifest = manifest or Manifest()
        self.dedup = Deduplicator(settings.dedup)
        if self.manifest.dedup_signatures:
            self.dedup.load(self.manifest.dedup_signatures)
            self.dedup.load_digits(self.manifest.dedup_digits)
        if self.manifest.parents:
            store.load_parents(
                {pid: ParentChunk.model_validate(p) for pid, p in self.manifest.parents.items()}
            )

    # -- the entry point ---------------------------------------------------- #

    def ingest(self, documents: list[Document]) -> IngestReport:
        started = time.perf_counter()
        report = IngestReport()

        # 1. Decide what to do with each document, from the manifest alone.
        fresh: list[Document] = []
        updated: set[str] = set()
        for document in documents:
            known = self.manifest.documents.get(document.doc_id)
            if known and known.get("content_hash") == document.content_hash:
                report.records.append(IngestRecord(doc_id=document.doc_id, outcome=IngestOutcome.UNCHANGED))
                DOCS_INGESTED.labels(outcome="unchanged").inc()
                continue
            if known:
                # Changed: delete first. The old chunks' dedup signatures are
                # forgotten too, or the new version would be flagged as a
                # duplicate of its own previous self.
                with stage_span("delete_stale", doc_id=document.doc_id):
                    self._remove(document.doc_id)
                updated.add(document.doc_id)
            fresh.append(document)

        if not fresh:
            report.seconds = round(time.perf_counter() - started, 3)
            return report

        # 2. Chunk in parallel. Pure CPU, independent per document.
        with (
            stage_span("chunk", documents=len(fresh)),
            ThreadPoolExecutor(max_workers=self._s.ingest.workers) as pool,
        ):
            prepared = list(pool.map(self._prepare, fresh))

        # 3. Dedup serially, in a stable order, against the existing index.
        with stage_span("dedup") as span:
            flagged_before = self.dedup.stats.flagged
            for item in sorted(prepared, key=lambda p: p.document.doc_id):
                self.dedup.process(item.children)
            span["flagged"] = self.dedup.stats.flagged - flagged_before
            DEDUP_FLAGGED.inc(self.dedup.stats.flagged - flagged_before)

        # 4. Embed across documents in large batches.
        all_children = [c for item in prepared for c in item.children]
        with stage_span("embed", children=len(all_children)):
            vectors = self._embed(all_children)

        # 5. Write.
        meta_by_doc = {item.document.doc_id: item.document.meta for item in prepared}
        titles = {item.document.doc_id: item.document.title for item in prepared}
        with stage_span("upsert", points=len(all_children)):
            for item in prepared:
                self._store.register_parents(item.parents)
            self._store.upsert_children(
                all_children, vectors, meta_by_doc, titles, collection=self._collection
            )

        # 6. Record.
        for item in prepared:
            # Decided in step 1, before the stale entry was removed. Checking
            # the manifest here reported every update as an add -- caught by
            # the test for exactly that.
            was_update = item.document.doc_id in updated
            self.manifest.documents[item.document.doc_id] = {
                "content_hash": item.document.content_hash,
                "title": item.document.title,
                "meta": item.document.meta.dump(),
                "parent_ids": [p.parent_id for p in item.parents],
                "child_ids": [c.child_id for c in item.children],
            }
            for parent in item.parents:
                self.manifest.parents[parent.parent_id] = parent.dump()
            outcome = IngestOutcome.UPDATED if was_update else IngestOutcome.ADDED
            DOCS_INGESTED.labels(outcome=outcome.value).inc()
            report.records.append(
                IngestRecord(
                    doc_id=item.document.doc_id,
                    outcome=outcome,
                    parents=len(item.parents),
                    children=len(item.children),
                    duplicates=sum(1 for c in item.children if c.is_duplicate),
                )
            )
        self.manifest.dedup_signatures = self.dedup.export()
        self.manifest.dedup_digits = self.dedup.export_digits()
        self.manifest.embedder = self._embedder.fingerprint
        self.manifest.collection = self._collection or self._store.live_collection() or ""

        report.seconds = round(time.perf_counter() - started, 3)
        INGEST_LATENCY.observe(report.seconds)
        log.info("ingest_complete", summary=report.summary)
        return report

    def delete(self, doc_ids: list[str]) -> IngestReport:
        started = time.perf_counter()
        report = IngestReport()
        for doc_id in doc_ids:
            if doc_id not in self.manifest.documents:
                report.records.append(
                    IngestRecord(doc_id=doc_id, outcome=IngestOutcome.FAILED, error="unknown document")
                )
                continue
            removed = self._remove(doc_id)
            DOCS_INGESTED.labels(outcome="deleted").inc()
            report.records.append(
                IngestRecord(doc_id=doc_id, outcome=IngestOutcome.DELETED, children=removed)
            )
        self.manifest.dedup_signatures = self.dedup.export()
        self.manifest.dedup_digits = self.dedup.export_digits()
        report.seconds = round(time.perf_counter() - started, 3)
        return report

    def confirm_purged(self, doc_id: str) -> bool:
        """The check an operator runs after a delete: no points, no manifest entry."""
        return (
            self._store.count_document(doc_id, collection=self._collection) == 0
            and doc_id not in self.manifest.documents
            and not any(p.get("doc_id") == doc_id for p in self.manifest.parents.values())
        )

    # -- internals ---------------------------------------------------------- #

    def _prepare(self, document: Document) -> _Prepared:
        parents, children = chunk_document(document.doc_id, document.text, self._s.chunk)
        return _Prepared(document, parents, children)

    def _embed(self, children: list[ChildChunk]) -> np.ndarray:
        if not children:
            return np.zeros((0, self._embedder.dim), dtype=np.float32)
        batches = [
            [c.text for c in children[i : i + self._s.ingest.embed_batch]]
            for i in range(0, len(children), self._s.ingest.embed_batch)
        ]
        # Embedding batches run in parallel too: for an API embedder the
        # limit is round-trip latency, not CPU, and four in flight is four
        # times the throughput. For the hashing embedder it is harmless.
        with ThreadPoolExecutor(max_workers=self._s.ingest.workers) as pool:
            parts = list(pool.map(self._embedder.encode, batches))
        return np.vstack(parts)

    def _remove(self, doc_id: str) -> int:
        entry = self.manifest.documents.pop(doc_id, None)
        removed = self._store.delete_document(doc_id, collection=self._collection)
        if entry:
            for parent_id in entry.get("parent_ids", []):
                self.manifest.parents.pop(parent_id, None)
            self.dedup.forget(entry.get("child_ids", []))
        return removed


def document_meta_from(payload: dict[str, Any]) -> DocumentMeta:
    return DocumentMeta.model_validate(payload)
