"""Zero-downtime re-embedding: queries are served throughout, and the swap is
atomic, verified, and reversible."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest

from docrag.embeddings import HashingEmbedder
from docrag.models import Document, SearchFilter
from docrag.service import DocRagService
from docrag.settings import Settings
from docrag.store.migration import Migration


def test_migration_serves_queries_during_backfill_and_after_swap(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents)
    source = svc.store.live_collection()
    assert source == "docrag_v1"

    new_embedder = HashingEmbedder(dim=512)
    migration = Migration(svc.store, new_embedder, batch=64)
    svc.dual_writer = migration.begin()
    assert svc.store.live_collection() == source, "the alias has not moved"

    # Queries run on a background thread the whole time. Each must succeed and
    # must be answered from the collection the alias points at.
    failures: list[str] = []
    served = 0
    stop = threading.Event()

    def hammer() -> None:
        nonlocal served
        while not stop.is_set():
            try:
                groups, _, _ = svc.searcher.search("termination notice period")
                if not groups:
                    failures.append("empty result")
                served += 1
            except Exception as exc:
                failures.append(repr(exc))

    thread = threading.Thread(target=hammer)
    thread.start()
    try:
        migration.backfill()
        assert migration.status.backfilled == svc.store.stats(source).points
        texts = ["termination notice period", "governing law", "annual fees", "confidentiality obligations"]
        assert migration.verify_texts(svc.embedder, texts, min_overlap=0.2)
        migration.swap()
    finally:
        stop.set()
        thread.join()

    assert not failures, failures[:3]
    assert served > 0
    assert svc.store.live_collection() == migration.status.target
    assert svc.store.stats().embedder == new_embedder.fingerprint
    # The old collection is retained for rollback until explicitly retired.
    assert source in svc.store.collections()


def test_dual_write_mirrors_ingests_that_happen_mid_migration(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:10])
    migration = Migration(svc.store, HashingEmbedder(dim=384), batch=64)
    svc.dual_writer = migration.begin()
    migration.backfill()

    late = documents[10:]
    svc.ingest(late)
    for d in late:
        assert svc.store.count_document(
            d.doc_id, collection=migration.status.target
        ) == svc.store.count_document(d.doc_id)

    svc.delete([late[0].doc_id])
    assert svc.store.count_document(late[0].doc_id, collection=migration.status.target) == 0


def test_swap_refuses_before_verification(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    migration = Migration(svc.store, HashingEmbedder(dim=384))
    migration.begin()
    migration.backfill()
    with pytest.raises(RuntimeError, match="not verified"):
        migration.swap()


def test_verification_fails_on_a_short_target(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    migration = Migration(svc.store, HashingEmbedder(dim=384))
    migration.begin()
    # No backfill: the target is empty, and the check must say so.
    assert not migration.verify_texts(svc.embedder, ["termination"])
    assert migration.status.phase == "failed"


def test_rollback_points_the_alias_back(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    source = svc.store.live_collection()
    migration = Migration(svc.store, HashingEmbedder(dim=384))
    migration.begin()
    migration.backfill()
    assert migration.verify_texts(svc.embedder, ["termination"], min_overlap=0.0)
    migration.swap()
    migration.rollback()
    assert svc.store.live_collection() == source


def test_retire_refuses_to_delete_the_live_collection(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    migration = Migration(svc.store, HashingEmbedder(dim=384))
    migration.begin()
    migration.backfill()
    assert migration.verify_texts(svc.embedder, ["termination"], min_overlap=0.0)
    migration.swap()
    migration.rollback()
    migration.status.phase = "swapped"  # lie about the phase; the store check still holds
    with pytest.raises(RuntimeError, match="alias points at"):
        migration.retire_source()


def test_the_service_refuses_a_collection_built_with_another_embedder(
    fresh_service: Callable[..., DocRagService], documents: list[Document], settings: Settings
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    with pytest.raises(ValueError, match="built with embedder"):
        DocRagService.open(settings.model_copy(update={"embedding_dim": 512}), store=svc.store)


def test_alias_is_the_only_thing_queries_know(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    groups, _, _ = svc.searcher.search("termination", SearchFilter())
    assert groups
    assert svc.store.alias == "docrag"
