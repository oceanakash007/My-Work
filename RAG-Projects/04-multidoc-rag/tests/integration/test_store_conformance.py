"""The store contract, run against local mode always and a server when one is
reachable. Same tests, same assertions: the point is that the two backends
agree, so that what the test suite proves about local mode holds in
production."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from qdrant_client import QdrantClient

from docrag.embeddings import HashingEmbedder
from docrag.models import ChildChunk, DocType, DocumentMeta, ParentChunk, SearchFilter
from docrag.settings import StoreSettings
from docrag.store.qdrant_store import QdrantStore

SERVER_URL = os.environ.get("DOCRAG_TEST_QDRANT_URL", "")


def _server_reachable() -> bool:
    if not SERVER_URL:
        return False
    try:
        QdrantClient(url=SERVER_URL, timeout=2).get_collections()
        return True
    except Exception:
        return False


@pytest.fixture(params=["local", pytest.param("server", marks=pytest.mark.server)])
def store(request: pytest.FixtureRequest) -> Iterator[QdrantStore]:
    if request.param == "server":
        if not _server_reachable():
            pytest.skip("no Qdrant server at DOCRAG_TEST_QDRANT_URL")
        alias = f"conformance_{os.getpid()}"
        s = QdrantStore(StoreSettings(backend="server", url=SERVER_URL, collection_alias=alias))
        yield s
        for name in s.collections():
            if name.startswith(alias):
                s.delete_collection(name)
        return
    yield QdrantStore(StoreSettings(backend="local", path=":memory:", collection_alias="conformance"))


EMB = HashingEmbedder(dim=64)


def _children(
    doc_id: str, texts: list[str], dup_of: str | None = None
) -> tuple[ParentChunk, list[ChildChunk]]:
    parent = ParentChunk.make(doc_id, 0, "Section", " ".join(texts), 50)
    kids = [ChildChunk.make(doc_id, parent.parent_id, i, t, 10) for i, t in enumerate(texts)]
    if dup_of:
        kids[0].duplicate_of = dup_of
        kids[0].duplicate_similarity = 0.95
    return parent, kids


def _load(store: QdrantStore) -> dict[str, list[ChildChunk]]:
    store.create_collection(f"{store.alias}_v1", EMB.dim, EMB.fingerprint)
    store.point_alias(f"{store.alias}_v1")
    out: dict[str, list[ChildChunk]] = {}
    metas = {
        "a": DocumentMeta(doc_type=DocType.CONTRACT, department="finance", year=2024, tags=["msa"]),
        "b": DocumentMeta(doc_type=DocType.CONTRACT, department="legal", year=2025, tags=["msa", "critical"]),
        "c": DocumentMeta(doc_type=DocType.POLICY, department="legal", year=2023),
    }
    pa, ka = _children("a", ["termination notice period is thirty days", "fees are due monthly"])
    pb, kb = _children(
        "b", ["termination notice period is thirty days", "governing law is Delaware"], dup_of=ka[0].child_id
    )
    pc, kc = _children("c", ["records are retained for seven years"])
    for parent, kids in ((pa, ka), (pb, kb), (pc, kc)):
        store.register_parents([parent])
        store.upsert_children(
            kids,
            EMB.encode([k.text for k in kids]),
            {kids[0].doc_id: metas[kids[0].doc_id]},
            {kids[0].doc_id: kids[0].doc_id.upper()},
        )
        out[kids[0].doc_id] = kids
    return out


def test_alias_points_at_the_created_collection(store: QdrantStore) -> None:
    _load(store)
    assert store.live_collection() == f"{store.alias}_v1"
    assert store.collection_embedder(f"{store.alias}_v1") == EMB.fingerprint


def test_search_returns_payloads_with_scores(store: QdrantStore) -> None:
    _load(store)
    hits = store.search(EMB.encode(["termination notice"])[0], 5, SearchFilter())
    assert hits and all(isinstance(score, float) for _, score in hits)
    assert all("child_id" in payload and "doc_id" in payload for payload, _ in hits)


def test_unscoped_search_excludes_duplicates_and_scoped_search_includes_them(store: QdrantStore) -> None:
    kids = _load(store)
    dup_id = kids["b"][0].child_id
    unscoped = {
        p["child_id"] for p, _ in store.search(EMB.encode(["termination notice"])[0], 10, SearchFilter())
    }
    assert dup_id not in unscoped
    scoped = {
        p["child_id"]
        for p, _ in store.search(EMB.encode(["termination notice"])[0], 10, SearchFilter(doc_ids=["b"]))
    }
    assert dup_id in scoped
    explicit = {
        p["child_id"]
        for p, _ in store.search(
            EMB.encode(["termination notice"])[0], 10, SearchFilter(include_duplicates=True)
        )
    }
    assert dup_id in explicit


@pytest.mark.parametrize(
    ("flt", "expected"),
    [
        (SearchFilter(doc_types=[DocType.POLICY]), {"c"}),
        (SearchFilter(departments=["legal"]), {"b", "c"}),
        (SearchFilter(year_from=2024), {"a", "b"}),
        (SearchFilter(year_from=2024, year_to=2024), {"a"}),
        (SearchFilter(tags=["critical"]), {"b"}),
        (SearchFilter(doc_ids=["a", "c"]), {"a", "c"}),
        (SearchFilter(departments=["finance"], doc_types=[DocType.POLICY]), set()),
    ],
)
def test_metadata_filters(store: QdrantStore, flt: SearchFilter, expected: set[str]) -> None:
    _load(store)
    hits = store.search(EMB.encode(["anything"])[0], 10, flt)
    assert {p["doc_id"] for p, _ in hits} == expected


def test_the_sentinel_never_surfaces(store: QdrantStore) -> None:
    _load(store)
    for flt in (SearchFilter(), SearchFilter(include_duplicates=True), SearchFilter(doc_ids=["a"])):
        assert all(
            not p.get("_sentinel") for p, _ in store.search(np.zeros(EMB.dim, dtype=np.float32), 50, flt)
        )


def test_delete_document_removes_only_that_document(store: QdrantStore) -> None:
    _load(store)
    assert store.delete_document("a") == 2
    assert store.count_document("a") == 0 and store.count_document("b") == 2
    assert store.stats().points == 3


def test_stats_count_points_and_duplicates(store: QdrantStore) -> None:
    _load(store)
    s = store.stats()
    assert s.points == 5 and s.duplicates == 1 and s.documents == 3 and s.is_live


def test_scroll_yields_every_point_once(store: QdrantStore) -> None:
    _load(store)
    ids = [p["child_id"] for p in store.scroll(batch=2)]
    assert len(ids) == 5 and len(set(ids)) == 5


def test_alias_swap_is_atomic_and_reversible(store: QdrantStore) -> None:
    _load(store)
    store.create_collection(f"{store.alias}_v2", EMB.dim, "other:64")
    store.point_alias(f"{store.alias}_v2")
    assert store.live_collection() == f"{store.alias}_v2"
    assert {f"{store.alias}_v1", f"{store.alias}_v2"} <= set(store.collections())
    store.point_alias(f"{store.alias}_v1")
    assert store.live_collection() == f"{store.alias}_v1"


def test_upsert_is_idempotent(store: QdrantStore) -> None:
    kids = _load(store)
    ka = kids["a"]
    store.upsert_children(ka, EMB.encode([k.text for k in ka]), {"a": DocumentMeta()}, {"a": "A"})
    assert store.count_document("a") == 2


# -- test the test ---------------------------------------------------------- #


def test_the_suite_fails_against_a_store_that_ignores_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """If filters were silently dropped, `test_metadata_filters` must fail."""
    s = QdrantStore(StoreSettings(backend="local", path=":memory:", collection_alias="vacuous"))
    _load(s)
    monkeypatch.setattr(QdrantStore, "build_filter", lambda self, search: None)
    hits = s.search(EMB.encode(["anything"])[0], 10, SearchFilter(doc_types=[DocType.POLICY]))
    assert {p.get("doc_id") for p, _ in hits} != {"c"}


def test_a_transient_search_failure_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """The REST client fails 2 in 1,000 searches under concurrency with a bad
    file descriptor; the next attempt succeeds. One retry must absorb it."""
    s = QdrantStore(StoreSettings(backend="local", path=":memory:", collection_alias="retry"))
    _load(s)
    real = s.client.query_points
    calls = {"n": 0}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(9, "Bad file descriptor")
        return real(*args, **kwargs)

    monkeypatch.setattr(s.client, "query_points", flaky)
    monkeypatch.setattr("docrag.resilience.time.sleep", lambda _: None)
    hits = s.search(EMB.encode(["termination"])[0], 3, SearchFilter())
    assert hits and calls["n"] == 2
