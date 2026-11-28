"""The vector store, and the decision about when to rebuild it.

Chroma persists to disk, which makes startup fast and makes a stale index
possible: edit a document, restart, and the service answers confidently from
text that is no longer there. So the collection carries the corpus fingerprint
in its metadata and is rebuilt when it stops matching. Cheap for a corpus this
size; for a large one, `lca reindex` does it deliberately and the fingerprint
check becomes a *warning* rather than a rebuild.
"""

from __future__ import annotations

import shutil
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document

from lcagent.llm.embeddings import build_embeddings
from lcagent.logging_setup import get_logger
from lcagent.retrieval.ingest import corpus_chunks, corpus_fingerprint
from lcagent.settings import Settings
from lcagent.telemetry import CHUNKS, DOCUMENTS, INDEX_SECONDS

log = get_logger(__name__)

FINGERPRINT_KEY = "lcagent_corpus_fingerprint"


def build_vector_store(settings: Settings, force: bool = False) -> tuple[Chroma, list[Document]]:
    """Return a ready collection and the chunks that went into it."""
    started = time.perf_counter()
    chunks = corpus_chunks(settings)
    fingerprint = corpus_fingerprint(settings)
    embeddings = build_embeddings(settings)
    persist_dir = settings.resolved_path(settings.ingest.persist_dir)

    if settings.memory.checkpointer == "memory" or settings.env == "test":
        # In-memory Chroma for tests: no directory to leak between runs, and no
        # chance of a test reading an index another test built.
        store = Chroma(
            collection_name=settings.ingest.collection,
            embedding_function=embeddings,
            collection_metadata={FINGERPRINT_KEY: fingerprint, "hnsw:space": "cosine"},
        )
        store.add_documents(chunks)
        _record(chunks, started)
        return store, chunks

    if force and persist_dir.exists():
        shutil.rmtree(persist_dir)

    store = Chroma(
        collection_name=settings.ingest.collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_metadata={FINGERPRINT_KEY: fingerprint, "hnsw:space": "cosine"},
    )
    existing = store.get(include=[])
    stored_fingerprint = (store._collection.metadata or {}).get(FINGERPRINT_KEY)  # noqa: SLF001
    if existing["ids"] and stored_fingerprint == fingerprint:
        log.info("index_reused", chunks=len(existing["ids"]), fingerprint=fingerprint[:12])
        return store, chunks

    if existing["ids"]:
        log.warning(
            "index_stale",
            reason="corpus fingerprint changed",
            was=str(stored_fingerprint)[:12],
            now=fingerprint[:12],
        )
        shutil.rmtree(persist_dir)
        store = Chroma(
            collection_name=settings.ingest.collection,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
            collection_metadata={FINGERPRINT_KEY: fingerprint, "hnsw:space": "cosine"},
        )

    store.add_documents(chunks)
    _record(chunks, started)
    return store, chunks


def _record(chunks: list[Document], started: float) -> None:
    sources = {chunk.metadata.get("doc_id") for chunk in chunks}
    DOCUMENTS.inc(len(sources))
    CHUNKS.inc(len(chunks))
    elapsed = time.perf_counter() - started
    INDEX_SECONDS.observe(elapsed)
    log.info("index_built", documents=len(sources), chunks=len(chunks), seconds=round(elapsed, 3))
