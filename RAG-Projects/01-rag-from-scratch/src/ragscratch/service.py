"""The RagService: owns the index lifecycle and wires every stage together.

This is the object both the API and the CLI construct. Keeping the assembly in
one place is what makes "the CLI and the service behave identically" true
rather than aspirational -- there is exactly one code path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragscratch.embeddings import build_embedding_provider
from ragscratch.embeddings.base import EmbeddingProvider
from ragscratch.generation.base import LLMProvider
from ragscratch.generation.generator import Generator
from ragscratch.generation.providers import build_llm_provider
from ragscratch.index.bm25 import BM25Index
from ragscratch.index.store import ChunkStore, IndexFingerprintMismatch, Manifest
from ragscratch.index.vector import VectorIndex
from ragscratch.ingestion.chunking import chunk_document
from ragscratch.ingestion.loaders import load_directory, load_document
from ragscratch.logging_setup import get_logger
from ragscratch.models import Chunk, IngestResponse, SourceDocument
from ragscratch.retrieval.pipeline import HybridRetriever
from ragscratch.retrieval.rerank import build_reranker
from ragscratch.security import screen_context
from ragscratch.settings import Settings, get_settings
from ragscratch.telemetry import INDEXED_CHUNKS, INGEST_DURATION, stage_span
from ragscratch.textutils import term_variants

log = get_logger(__name__)


@dataclass
class IndexPaths:
    root: Path

    @property
    def sqlite(self) -> Path:
        return self.root / "chunks.sqlite3"

    @property
    def bm25(self) -> Path:
        return self.root / "bm25.json"

    @property
    def vectors(self) -> Path:
        return self.root


class RagService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.paths = IndexPaths(self.settings.resolved_path(self.settings.index.dir))
        self.paths.root.mkdir(parents=True, exist_ok=True)

        self.embedder: EmbeddingProvider = build_embedding_provider(self.settings)
        self.llm: LLMProvider = build_llm_provider(self.settings)
        self.store = ChunkStore(self.paths.sqlite)

        self.manifest = self._load_or_create_manifest()
        self.vector_index = self._load_or_create_vector_index()
        self.bm25_index = self._load_or_create_bm25_index()

        self.reranker = build_reranker(
            self.settings.retrieval.rerank_model, enabled=self.settings.retrieval.rerank_enabled
        )
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_index=self.vector_index,
            bm25_index=self.bm25_index,
            store=self.store,
            reranker=self.reranker,
            settings=self.settings.retrieval,
        )
        self.generator = Generator(self.retriever, self.llm, self.settings)
        self._refresh_idf()
        INDEXED_CHUNKS.set(self.store.count())

        log.info(
            "service_ready",
            env=self.settings.env,
            embedding=self.embedder.fingerprint,
            llm=f"{self.llm.name}:{self.llm.model}",
            reranker=self.reranker.name,
            chunks=self.store.count(),
            index_backend=self.vector_index.backend,
        )

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    def _load_or_create_manifest(self) -> Manifest:
        existing = Manifest.load(self.paths.root)
        want_embedding = self.embedder.fingerprint
        want_index = self.settings.index_fingerprint

        if existing is None:
            manifest = Manifest(
                manifest_id=f"{want_index}-{int(time.time())}",
                embedding_fingerprint=want_embedding,
                index_fingerprint=want_index,
                chunking=self.settings.chunking.model_dump(mode="json"),
                dimensions=self.embedder.dimensions,
            )
            manifest.save(self.paths.root)
            return manifest

        # This raises rather than silently rebuilding: an accidental config
        # change must not quietly throw away a large, expensive index, and an
        # accidental *revert* must not quietly serve vectors from the wrong
        # model. The operator decides.
        existing.assert_compatible(want_embedding, want_index)
        return existing

    def _load_or_create_vector_index(self) -> VectorIndex:
        if (self.paths.root / "vector_meta.json").exists():
            try:
                index = VectorIndex.load(self.paths.root)
                if index.dimensions != self.embedder.dimensions:
                    raise IndexFingerprintMismatch(
                        f"index has {index.dimensions} dimensions, embedder produces "
                        f"{self.embedder.dimensions}"
                    )
                index.ef_search = self.settings.index.hnsw_ef_search
                index.hnsw_min_vectors = self.settings.index.hnsw_min_vectors
                return index
            except IndexFingerprintMismatch:
                raise
            except Exception as exc:
                log.error("vector_index_load_failed_rebuilding", error=str(exc))

        return VectorIndex(
            dimensions=self.embedder.dimensions,
            hnsw_m=self.settings.index.hnsw_m,
            ef_construction=self.settings.index.hnsw_ef_construction,
            ef_search=self.settings.index.hnsw_ef_search,
            hnsw_min_vectors=self.settings.index.hnsw_min_vectors,
        )

    def _load_or_create_bm25_index(self) -> BM25Index:
        if self.paths.bm25.exists():
            try:
                return BM25Index.load(self.paths.bm25)
            except Exception as exc:
                log.error("bm25_load_failed_rebuilding", error=str(exc))
        return BM25Index(
            k1=self.settings.bm25.k1,
            b=self.settings.bm25.b,
            min_token_len=self.settings.bm25.min_token_len,
            use_stopwords=self.settings.bm25.use_stopwords,
        )

    def _refresh_idf(self) -> None:
        """Publish corpus IDF to components that score text lexically.

        Only the offline extractive provider consumes it today, but keeping it
        on the service (rather than recomputing it per call) means the term
        weights the generator uses are always the same ones the BM25 retriever
        used to rank -- there is one notion of "rare" in the system.
        """
        consumers = [c for c in (self.llm, self.reranker) if hasattr(c, "idf")]
        if not consumers:
            return
        stemmed: dict[str, float] = {}
        for term in self.bm25_index.postings:
            value = self.bm25_index.idf(term)
            for variant in term_variants(term) | {term}:
                stemmed[variant] = max(stemmed.get(variant, 0.0), value)
        for consumer in consumers:
            consumer.idf = stemmed

    def persist(self) -> None:
        self.vector_index.save(self.paths.root)
        self.bm25_index.save(self.paths.bm25)
        self.manifest.n_chunks = self.store.count()
        self.manifest.n_documents = self.store.document_count()
        self.manifest.save(self.paths.root)
        INDEXED_CHUNKS.set(self.manifest.n_chunks)

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #

    def _embed_for_chunking(self, texts: list[str]) -> np.ndarray:
        return self.embedder.embed(texts)

    def ingest_path(self, path: str | Path, force: bool = False) -> IngestResponse:
        """Ingest a file or directory. Idempotent: unchanged documents are
        skipped entirely by content hash, so re-running costs almost nothing."""
        started = time.perf_counter()
        target = Path(path)
        if not target.is_absolute():
            data_root = self.settings.resolved_path(self.settings.data_dir)
            candidate = data_root / target
            target = candidate if candidate.exists() else self.settings.resolved_path(target)

        if not target.exists():
            raise FileNotFoundError(f"no such path: {target}")

        docs = (
            [load_document(target, root=target.parent)]
            if target.is_file()
            else list(load_directory(target))
        )

        seen = indexed = skipped = 0
        chunks_added = chunks_reused = 0

        with INGEST_DURATION.time():
            for doc in docs:
                seen += 1
                previous_hash = self.store.document_hash(doc.doc_id)
                if previous_hash == doc.content_hash and not force:
                    skipped += 1
                    log.debug("document_unchanged", doc_id=doc.doc_id)
                    continue

                added, reused = self._index_document(doc, replace=previous_hash is not None)
                chunks_added += added
                chunks_reused += reused
                indexed += 1

        self._refresh_idf()
        self.persist()
        duration_ms = (time.perf_counter() - started) * 1000
        log.info(
            "ingest_complete",
            seen=seen,
            indexed=indexed,
            skipped=skipped,
            chunks_added=chunks_added,
            duration_ms=round(duration_ms, 1),
        )
        return IngestResponse(
            documents_seen=seen,
            documents_indexed=indexed,
            documents_skipped_unchanged=skipped,
            chunks_added=chunks_added,
            chunks_reused=chunks_reused,
            duration_ms=round(duration_ms, 2),
            manifest_id=self.manifest.manifest_id,
        )

    def _index_document(self, doc: SourceDocument, replace: bool) -> tuple[int, int]:
        with stage_span("ingest.chunk", doc_id=doc.doc_id) as span:
            chunks: list[Chunk] = chunk_document(
                doc, self.settings.chunking, embed=self._embed_for_chunking
            )
            span["chunks"] = len(chunks)

        if not chunks:
            log.warning("document_produced_no_chunks", doc_id=doc.doc_id)
            return 0, 0

        # Neutralise indirect prompt injection at ingest time, once, rather than
        # on every retrieval.
        flagged = 0
        cleaned: list[Chunk] = []
        for chunk in chunks:
            result = screen_context(chunk.text)
            if result.reasons:
                flagged += 1
                screened = chunk.model_copy(
                    update={
                        "text": result.sanitised,
                        "metadata": {**chunk.metadata, "injection_flags": result.reasons},
                    }
                )
            elif result.sanitised != chunk.text:
                screened = chunk.model_copy(update={"text": result.sanitised})
            else:
                screened = chunk
            cleaned.append(screened)
        if flagged:
            log.warning("ingest_injection_flags", doc_id=doc.doc_id, chunks_flagged=flagged)
        chunks = cleaned

        if replace:
            stale = self.store.delete_document(doc.doc_id)
            if stale:
                self.vector_index.delete(stale)
                for chunk_id in stale:
                    self.bm25_index.remove(chunk_id)

        with stage_span("ingest.embed", doc_id=doc.doc_id) as span:
            vectors = self.embedder.embed([c.text for c in chunks])
            span["vectors"] = len(vectors)

        self.vector_index.add([c.chunk_id for c in chunks], vectors)
        self.bm25_index.add_many([(c.chunk_id, c.text) for c in chunks])
        self.store.upsert_chunks(chunks)
        self.store.record_document(doc.doc_id, doc.path, doc.content_hash, len(chunks))
        return len(chunks), 0

    def delete_document(self, doc_id: str) -> int:
        removed = self.store.delete_document(doc_id)
        self.vector_index.delete(removed)
        for chunk_id in removed:
            self.bm25_index.remove(chunk_id)
        self.bm25_index.compact()
        self.persist()
        log.info("document_deleted", doc_id=doc_id, chunks=len(removed))
        return len(removed)

    def list_documents(self) -> list[dict[str, object]]:
        return self.store.list_documents()

    # ------------------------------------------------------------------ #

    def health(self) -> tuple[bool, list[str]]:
        detail: list[str] = []
        ok = True

        embed_ok, embed_msg = self.embedder.health()
        detail.append(embed_msg)
        ok = ok and embed_ok

        if self.store.count() == 0:
            detail.append("index is empty — run `rag ingest data/`")
            ok = False

        if self.settings.retrieval.rerank_enabled and not self.reranker.available:
            detail.append(
                f"reranker '{self.reranker.name}' unavailable — serving un-reranked results"
            )

        if self.vector_index.size != self.store.count():
            detail.append(
                f"index/store drift: {self.vector_index.size} vectors vs {self.store.count()} chunks"
            )
            ok = False

        return ok, detail
