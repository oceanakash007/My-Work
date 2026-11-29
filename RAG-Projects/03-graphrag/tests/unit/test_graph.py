"""The graph store, the hierarchy, and community quality against ground truth."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from kgrag.graph.hierarchy import build_weighted_graph
from kgrag.graph.leiden import is_internally_connected
from kgrag.graph.memory import MemoryGraphStore
from kgrag.models import Entity, EntityType, Relation
from kgrag.settings import REPO_ROOT

TRUTH = REPO_ROOT / "data" / "labels" / "community_truth.yaml"


def make_entity(name: str, entity_type: EntityType = EntityType.ORGANISATION) -> Entity:
    entity = Entity.make(name, entity_type)
    entity.doc_ids = ["d1"]
    entity.chunk_ids = ["c1"]
    entity.mention_ids = ["m1"]
    return entity


def make_relation(subject: Entity, predicate: str, obj: Entity, docs: list[str]) -> Relation:
    relation = Relation.make(subject.entity_id, predicate, obj.entity_id)
    relation.doc_ids = list(docs)
    relation.chunk_ids = [f"c-{d}" for d in docs]
    return relation


# --------------------------------------------------------------------------- #
# the store
# --------------------------------------------------------------------------- #


def test_a_relation_to_an_unknown_entity_is_refused() -> None:
    """networkx would create the endpoint as a bare node with no Entity record.

    It would then be invisible to `all_entities`, counted by `stats`, and shown
    in traversals as an id with no name.
    """
    store = MemoryGraphStore()
    helion = make_entity("Helion Dynamics")
    store.upsert_entities([helion])
    orphan = Relation.make(helion.entity_id, "SUPPLIES", "e_missing")
    store.upsert_relations([orphan])
    assert store.stats().relations == 0
    assert store.stats().entities == 1


def test_upserting_an_entity_twice_merges_provenance() -> None:
    """Overwriting would drop the documents contributed by earlier batches."""
    store = MemoryGraphStore()
    first = make_entity("Helion Dynamics")
    second = make_entity("Helion Dynamics")
    second.doc_ids = ["d2"]
    second.aliases = ["Helion"]
    store.upsert_entities([first, second])
    stored = store.get_entity(first.entity_id)
    assert stored is not None
    assert sorted(stored.doc_ids) == ["d1", "d2"]
    assert "Helion" in stored.aliases


def test_deleting_a_document_keeps_entities_other_documents_support() -> None:
    """A retracted article must not delete the company it was about."""
    store = MemoryGraphStore()
    helion = make_entity("Helion Dynamics")
    helion.doc_ids = ["d1", "d2"]
    calder = make_entity("Calder Minerals")
    calder.doc_ids = ["d1"]
    store.upsert_entities([helion, calder])
    store.upsert_relations([make_relation(calder, "SUPPLIES", helion, ["d1"])])

    removed = store.delete_document("d1")
    assert removed == 1, "only the entity supported solely by d1 should go"
    assert store.get_entity(helion.entity_id) is not None
    assert store.get_entity(calder.entity_id) is None
    assert store.stats().relations == 0


def test_k_hop_expands_by_distance() -> None:
    store = MemoryGraphStore()
    chain = [make_entity(f"E{i}") for i in range(5)]
    store.upsert_entities(chain)
    store.upsert_relations(
        [make_relation(chain[i], "LINKS", chain[i + 1], ["d1"]) for i in range(4)]
    )
    ids, _ = store.k_hop([chain[0].entity_id], hops=2, max_entities=50)
    names = {store.get_entity(i).name for i in ids}  # type: ignore[union-attr]
    assert names == {"E0", "E1", "E2"}


def test_k_hop_respects_the_entity_budget() -> None:
    store = MemoryGraphStore()
    hub = make_entity("Hub")
    spokes = [make_entity(f"S{i}") for i in range(20)]
    store.upsert_entities([hub, *spokes])
    store.upsert_relations([make_relation(hub, "LINKS", s, ["d1"]) for s in spokes])
    ids, relations = store.k_hop([hub.entity_id], hops=2, max_entities=5)
    assert len(ids) <= 5
    present = set(ids)
    for relation in relations:
        assert relation.subject_id in present and relation.object_id in present


def test_density_uses_the_simple_graph() -> None:
    """Parallel edges (two entities linked by two predicates) would push density above 1."""
    store = MemoryGraphStore()
    a, b = make_entity("A"), make_entity("B")
    store.upsert_entities([a, b])
    store.upsert_relations(
        [make_relation(a, "SUPPLIES", b, ["d1"]), make_relation(a, "AGREEMENT_WITH", b, ["d1"])]
    )
    stats = store.stats()
    assert stats.relations == 2
    assert 0.0 <= stats.density <= 1.0


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #


def test_the_graph_round_trips_through_disk(store, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """The defect: computed fields were written and then rejected on load.

    `model_dump` includes `@computed_field` values; `extra="forbid"` rejects
    them coming back. The graph serialised perfectly and the service could not
    start. Only a save-then-load path catches it.
    """
    store.save(tmp_path)
    reloaded = MemoryGraphStore.load(tmp_path)
    assert reloaded.stats().entities == store.stats().entities
    assert reloaded.stats().relations == store.stats().relations
    assert reloaded.stats().communities == store.stats().communities
    assert [e.entity_id for e in reloaded.all_entities()] == [
        e.entity_id for e in store.all_entities()
    ]


def test_loading_a_graph_with_a_wrong_schema_version_is_refused(store, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import json  # noqa: PLC0415 - test-only path

    store.save(tmp_path)
    target = tmp_path / "graph.json"
    payload = json.loads(target.read_text())
    payload["schema_version"] = 999
    target.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema version"):
        MemoryGraphStore.load(tmp_path)


def test_loading_a_missing_graph_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="kg build"):
        MemoryGraphStore.load(tmp_path)


# --------------------------------------------------------------------------- #
# edge weighting
# --------------------------------------------------------------------------- #


def test_edge_weight_is_relation_support() -> None:
    """A relation corroborated by six articles must hold a community together
    more firmly than one stated once in passing."""
    a, b, c = make_entity("A"), make_entity("B"), make_entity("C")
    strong = make_relation(a, "SUPPLIES", b, ["d1", "d2", "d3"])
    weak = make_relation(a, "SUPPLIES", c, ["d1"])
    graph, order, index = build_weighted_graph([a, b, c], [strong, weak])
    assert graph.adjacency[index[a.entity_id]][index[b.entity_id]] == pytest.approx(3.0)
    assert graph.adjacency[index[a.entity_id]][index[c.entity_id]] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# the hierarchy over the real corpus
# --------------------------------------------------------------------------- #


def test_every_community_is_connected_in_the_real_graph(result) -> None:  # type: ignore[no-untyped-def]
    graph, order, index = build_weighted_graph(result.entities, result.relations)
    for level in sorted({c.level for c in result.communities}):
        membership = [0] * graph.size
        for community in result.communities:
            if community.level != level:
                continue
            for entity_id in community.entity_ids:
                membership[index[entity_id]] = hash(community.community_id) % 10_000_019
        assert is_internally_connected(graph, membership), f"level {level} is disconnected"


def test_the_hierarchy_nests(result) -> None:  # type: ignore[no-untyped-def]
    """Every child's entities must be a subset of its parent's."""
    by_id = {c.community_id: c for c in result.communities}
    for community in result.communities:
        if community.parent_id is None:
            continue
        parent = by_id[community.parent_id]
        assert set(community.entity_ids) <= set(parent.entity_ids)
        assert community.level + 1 == parent.level


def test_every_entity_belongs_to_exactly_one_community_per_level(result) -> None:  # type: ignore[no-untyped-def]
    for level in sorted({c.level for c in result.communities}):
        seen: dict[str, str] = {}
        for community in result.communities:
            if community.level != level:
                continue
            for entity_id in community.entity_ids:
                assert entity_id not in seen, f"{entity_id} is in two communities at level {level}"
                seen[entity_id] = community.community_id
        assert len(seen) == len(result.entities)


def test_communities_match_the_designed_blocks(result, store) -> None:  # type: ignore[no-untyped-def]
    """Ground truth, not modularity.

    Modularity is the algorithm's own objective, so a high value says only that
    the optimiser worked. The corpus was written around four thematic blocks,
    so there is a correct answer to compare against -- and unlike modularity it
    cannot be improved by tuning the objective.
    """
    truth = yaml.safe_load(TRUTH.read_text(encoding="utf-8"))
    block_of: dict[str, str] = {}
    for block, payload in truth["blocks"].items():
        for name in payload["entities"]:
            block_of[name] = block
    unassigned = set(truth.get("unassigned", []))

    level = max(c.level for c in result.communities)
    name_of = {e.entity_id: e.name for e in result.entities}

    def spread(members: list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for community in result.communities:
            if community.level != level:
                continue
            hits = sum(1 for e in community.entity_ids if name_of.get(e) in members)
            if hits:
                counts[community.community_id] = hits
        return counts

    # Cohesive blocks: the majority of each block's entities must share one
    # community. Exact equality is the wrong bar, since finer levels
    # legitimately subdivide a block.
    for block, payload in truth["blocks"].items():
        if payload.get("expected_to_split"):
            continue
        members = [n for n in payload["entities"] if n not in unassigned]
        counts = spread(members)
        assert counts, f"block {block} is absent from the graph entirely"
        assert max(counts.values()) / sum(counts.values()) >= 0.6, (
            f"block {block!r} is scattered: {max(counts.values())}/{sum(counts.values())} "
            "of its present entities share a community"
        )


def test_the_cross_cutting_block_is_distributed_not_cohesive(result) -> None:  # type: ignore[no-untyped-def]
    """Governance entities should land in the blocks they regulate.

    Asserted positively rather than by exempting the block from the cohesion
    check. A regulator whose edges all point into industry belongs, on the
    evidence the corpus provides, with that industry -- and a partition that
    grouped it with the statute instead would be ignoring the graph in favour
    of the topic label. This is the case where topic and structure genuinely
    disagree, and the graph follows structure.
    """
    truth = yaml.safe_load(TRUTH.read_text(encoding="utf-8"))
    block = truth["blocks"]["governance"]
    assert block.get("expected_to_split"), "the label file no longer marks this block as splitting"

    level = max(c.level for c in result.communities)
    name_of = {e.entity_id: e.name for e in result.entities}
    members = set(block["entities"])
    homes = {
        c.community_id
        for c in result.communities
        if c.level == level and any(name_of.get(e) in members for e in c.entity_ids)
    }
    assert len(homes) >= 2, (
        "the governance entities all landed together, which means community detection "
        "is not following the edges -- or the corpus changed and this label is stale"
    )


def test_the_cross_links_are_present(result) -> None:  # type: ignore[no-untyped-def]
    """The edges that make the graph connected without making it one blob."""
    truth = yaml.safe_load(TRUTH.read_text(encoding="utf-8"))
    names = {e.entity_id: e.name for e in result.entities}
    edges = {
        (names[r.subject_id], r.predicate, names[r.object_id])
        for r in result.relations
        if r.subject_id in names and r.object_id in names
    }
    for subject, obj, predicate, note in truth["cross_links"]:
        assert (subject, predicate, obj) in edges, (
            f"missing cross-link ({note}): {subject} {predicate} {obj}"
        )


def test_the_graph_is_mostly_one_component(result) -> None:  # type: ignore[no-untyped-def]
    """A fragmented graph means extraction is failing, not that the corpus is."""
    assert result.stats.largest_component / result.stats.entities > 0.85


def test_isolated_entities_stay_rare(result) -> None:  # type: ignore[no-untyped-def]
    assert result.stats.isolated_entities / result.stats.entities < 0.15
