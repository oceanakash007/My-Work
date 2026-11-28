"""Incremental ingestion: what is incremental, what is not, and what stays stable.

The Definition-of-Done requirement is that adding a document does not rebuild
the graph from zero. The tests that matter are therefore about *stability* --
that existing entity ids survive an ingest -- rather than about speed, because
an incremental path that silently renumbers entities is worse than a rebuild:
every stored citation, every dashboard link and every relation pointing at the
old id breaks, and it looks like the entity was deleted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kgrag.ingest.incremental import IncrementalIngestor
from kgrag.models import Document, RetrievalMode
from kgrag.service import GraphRagService

NEW_DOCUMENT = """---
doc_id: "900"
title: "Helion Dynamics signs a second cobalt supplier"
source: "Meridian Industry Wire"
published: "2026-06-02"
---

# Helion Dynamics signs a second cobalt supplier

RIDGEPORT — Helion Dynamics has signed a supply agreement with Quarry Metals,
ending a single-source arrangement that ran for two years.

Marisol Vance, the chief executive of Helion Dynamics, said Quarry Metals will
provide about 30 percent of refined cobalt from 2027.

Quarry Metals is a mining and refining company headquartered in Brantford. The
company operates the Brantford Refinery.

Vance said Calder Minerals remains the larger supplier. Helion Dynamics buys
refined cobalt from Calder Minerals under a contract signed in 2024.
"""


@pytest.fixture
def ingestor(fresh_service: GraphRagService) -> IncrementalIngestor:
    return IncrementalIngestor(
        fresh_service.settings,
        fresh_service.store,
        fresh_service.index,
        fresh_service.embedder,
        fresh_service.model,
    )


def write(tmp_path: Path, text: str, name: str = "900-new.md") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_new_document_adds_entities_without_a_rebuild(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    before = {e.entity_id: e.name for e in fresh_service.store.all_entities()}
    report = ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)])

    after = {e.entity_id: e.name for e in fresh_service.store.all_entities()}
    assert "Quarry Metals" in after.values()
    assert report.new_entities > 0

    # Every entity that existed before must still exist, under the same id.
    missing = {eid: name for eid, name in before.items() if eid not in after}
    assert not missing, f"incremental ingestion lost existing entities: {missing}"


def test_existing_entities_are_matched_not_duplicated(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    """The new document mentions Helion Dynamics and Calder Minerals again."""
    ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)])
    names = [e.name for e in fresh_service.store.all_entities()]
    assert names.count("Helion Dynamics") == 1
    assert names.count("Calder Minerals") == 1


def test_new_provenance_is_added_to_an_existing_entity(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)])
    helion = next(e for e in fresh_service.store.all_entities() if e.name == "Helion Dynamics")
    assert "900" in helion.doc_ids, "the new document is not cited by the entity it describes"


def test_reingesting_an_unchanged_document_is_a_no_op(
    ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    path = write(tmp_path, NEW_DOCUMENT)
    ingestor.ingest_paths([path])
    second = ingestor.ingest_paths([path])
    assert second.skipped == ["900"]
    assert second.new_entities == 0


def test_an_edited_document_replaces_its_old_facts(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    """A changed document is a delete followed by an insert.

    Adding new mentions without removing the old ones leaves the graph
    asserting both versions of every fact the edit changed -- a contradiction
    nothing downstream can detect.
    """
    path = write(tmp_path, NEW_DOCUMENT)
    ingestor.ingest_paths([path])
    assert any(e.name == "Quarry Metals" for e in fresh_service.store.all_entities())

    edited = NEW_DOCUMENT.replace("Quarry Metals", "Brantford Metals")
    path.write_text(edited, encoding="utf-8")
    ingestor.ingest_paths([path])

    names = {e.name for e in fresh_service.store.all_entities()}
    assert "Brantford Metals" in names
    assert "Quarry Metals" not in names, "the superseded entity survived the edit"


def test_staleness_rises_with_new_entities_and_resets_on_recompute(
    ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    assert ingestor.staleness() == 0.0
    report = ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)], recompute_threshold=None)
    assert report.staleness_after > 0.0
    assert not report.communities_recomputed

    ingestor.recompute_communities()
    assert ingestor.staleness() == 0.0


def test_communities_recompute_when_staleness_crosses_the_threshold(
    ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    report = ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)], recompute_threshold=0.001)
    assert report.communities_recomputed
    assert report.staleness_after == 0.0


def test_the_new_entities_are_summarised_after_recompute(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    """Until recompute runs, global search cannot see the new documents at all.

    This is the honest limit of incremental ingestion, and the test states it
    in both directions.
    """
    ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)], recompute_threshold=None)
    summaries_before = " ".join(c.summary for c in fresh_service.store.communities())
    assert "Quarry Metals" not in summaries_before

    ingestor.recompute_communities()
    summaries_after = " ".join(c.summary for c in fresh_service.store.communities())
    assert "Quarry Metals" in summaries_after


def test_the_new_document_is_queryable_immediately(
    fresh_service: GraphRagService, ingestor: IncrementalIngestor, tmp_path: Path
) -> None:
    """Local search works right after ingest -- only global search waits."""
    ingestor.ingest_paths([write(tmp_path, NEW_DOCUMENT)], recompute_threshold=None)
    answer = fresh_service.answer("Who is Quarry Metals?", RetrievalMode.LOCAL)
    assert "Quarry Metals" in " ".join(u.text for u in answer.context_units)


def test_ingesting_nothing_changes_nothing(ingestor: IncrementalIngestor) -> None:
    report = ingestor.ingest([])
    assert report.documents == []
    assert report.new_entities == 0


def test_a_document_with_no_extractable_content_does_not_crash(
    ingestor: IncrementalIngestor,
) -> None:
    report = ingestor.ingest(
        [Document(doc_id="901", title="Empty", text="   \n\n   ")], recompute_threshold=None
    )
    assert report.new_entities == 0
