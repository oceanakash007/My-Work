"""Ingestion: idempotent, incremental, and deletion is confirmed."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from docrag.ingest.pipeline import Manifest
from docrag.models import DocType, Document, DocumentMeta, IngestOutcome, SearchFilter
from docrag.service import DocRagService
from docrag.settings import Settings


def doc(doc_id: str, text: str, **meta: object) -> Document:
    return Document(doc_id=doc_id, title=doc_id, text=text, meta=DocumentMeta(**meta))  # type: ignore[arg-type]


BODY = (
    """# Agreement

## 1. Services

Vendor shall provide managed hosting services under statements of work. """
    + ("The services are described in each statement of work. " * 12)
    + """

## 2. Term

The initial term is 24 months and the agreement renews automatically unless notice is given 30 days before expiry. """
    + ("Renewal terms are set out here. " * 10)
    + """
"""
)


def test_ingest_is_idempotent(fresh_service: Callable[..., DocRagService], documents: list[Document]) -> None:
    svc = fresh_service()
    first = svc.ingest(documents)
    second = svc.ingest(documents)
    assert all(r.outcome is IngestOutcome.ADDED for r in first.records)
    assert all(r.outcome is IngestOutcome.UNCHANGED for r in second.records)
    assert svc.store.stats().points == sum(r.children for r in first.records)


def test_a_changed_document_is_replaced_not_duplicated(fresh_service: Callable[..., DocRagService]) -> None:
    svc = fresh_service()
    svc.ingest([doc("x", BODY, doc_type=DocType.CONTRACT)])
    before = svc.store.count_document("x")
    changed = BODY.replace("24 months", "36 months")
    report = svc.ingest([doc("x", changed, doc_type=DocType.CONTRACT)])
    assert report.records[0].outcome is IngestOutcome.UPDATED
    assert svc.store.count_document("x") == before
    groups, _, _ = svc.searcher.search("initial term", SearchFilter(doc_ids=["x"]))
    text = " ".join(h.child.text for g in groups for h in g.hits)
    assert "36 months" in text and "24 months" not in text


def test_delete_removes_every_point_and_confirm_purged_agrees(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents)
    assert svc.store.count_document("vendor-iris") > 0
    report = svc.delete(["vendor-iris"])
    assert report.records[0].outcome is IngestOutcome.DELETED
    assert svc.store.count_document("vendor-iris") == 0
    assert svc.pipeline.confirm_purged("vendor-iris")
    assert "vendor-iris" not in svc.manifest.documents
    assert not any(p["doc_id"] == "vendor-iris" for p in svc.manifest.parents.values())
    groups, _, _ = svc.searcher.search("product design services", SearchFilter(doc_ids=["vendor-iris"]))
    assert groups == []


def test_confirm_purged_is_false_while_anything_remains(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    """The check must be able to say no, or it is decoration."""
    svc = fresh_service()
    svc.ingest(documents)
    svc.manifest.documents.pop("vendor-iris")  # manifest says gone; the store still has it
    assert not svc.pipeline.confirm_purged("vendor-iris")


def test_deleting_an_unknown_document_is_reported_not_raised(
    fresh_service: Callable[..., DocRagService],
) -> None:
    svc = fresh_service()
    report = svc.delete(["nope"])
    assert report.records[0].outcome is IngestOutcome.FAILED


def test_reingesting_a_deleted_document_makes_it_a_duplicate_of_the_survivors(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    """Dedup state survives the delete: the re-added contract's boilerplate is
    flagged against the eight contracts still present, not re-elected canonical."""
    svc = fresh_service()
    svc.ingest(documents)
    svc.delete(["vendor-iris"])
    iris = next(d for d in documents if d.doc_id == "vendor-iris")
    report = svc.ingest([iris])
    assert report.records[0].outcome is IngestOutcome.ADDED
    assert report.records[0].duplicates > 0


def test_manifest_round_trips(
    tmp_path: Path, fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    svc.ingest(documents[:3])
    path = tmp_path / "m.json"
    svc.manifest.save(path)
    loaded = Manifest.load(path)
    assert loaded.documents.keys() == svc.manifest.documents.keys()
    assert loaded.dedup_signatures == svc.manifest.dedup_signatures
    assert loaded.embedder == svc.embedder.fingerprint


def test_manifest_from_another_dedup_scheme_is_refused(tmp_path: Path) -> None:
    import json

    import pytest

    path = tmp_path / "m.json"
    path.write_text(json.dumps({"version": 1, "dedup_scheme": "sha1", "documents": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="dedup signatures from scheme"):
        Manifest.load(path)


def test_an_orphaned_manifest_is_reset_not_trusted(tmp_path: Path, settings: Settings) -> None:
    """A manifest left on disk from a previous store would make every document
    'unchanged' and the empty collection would stay empty."""
    manifest_path = tmp_path / "m.json"
    stale = Manifest(
        documents={
            "ghost": {"content_hash": "x", "title": "", "meta": {}, "parent_ids": [], "child_ids": []}
        },
        collection="docrag_v1",
    )
    stale.save(manifest_path)
    svc = DocRagService.open(settings.model_copy(update={"manifest_path": str(manifest_path)}))
    assert svc.manifest.documents == {}


def test_ingest_report_summary_counts(
    fresh_service: Callable[..., DocRagService], documents: list[Document]
) -> None:
    svc = fresh_service()
    report = svc.ingest(documents)
    assert report.summary.startswith("13 added")
    assert "158 children" in report.summary
