"""Backend conformance: the Neo4j store must behave like the memory store.

Every assertion here is written against the ``GraphStore`` interface and is
run against BOTH backends. That is the point: two implementations of one
interface drift the moment they are tested separately, and the drift shows up
as "it works locally" rather than as a failing test.

These tests are SKIPPED unless ``RAG_GRAPH__NEO4J_URI`` names a reachable
server. ``docker compose up -d neo4j`` provides one. They have not been run
green in this repository -- see the honest status note in ``neo4j_store.py``
and in the README -- so a first run against a live server should be expected
to find something.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator

import pytest

from kgrag.graph.base import GraphStore
from kgrag.graph.memory import MemoryGraphStore
from kgrag.models import Community, Entity, EntityType, Relation

NEO4J_URI = os.environ.get("RAG_GRAPH__NEO4J_URI", "")
NEO4J_PASSWORD = os.environ.get("RAG_NEO4J_PASSWORD", "")

requires_neo4j = pytest.mark.skipif(
    not NEO4J_URI or not NEO4J_PASSWORD,
    reason="set RAG_GRAPH__NEO4J_URI and RAG_NEO4J_PASSWORD to run the Neo4j conformance suite",
)


def fixture_graph() -> tuple[list[Entity], list[Relation], list[Community]]:
    """A small graph exercising every property the interface promises.

    Deliberately includes: an entity in two documents (deletion must keep it),
    an entity in one (deletion must remove it), two predicates between the same
    pair (parallel edges), a three-hop chain (traversal depth), and an isolated
    node (statistics).
    """

    def entity(
        name: str, docs: list[str], entity_type: EntityType = EntityType.ORGANISATION
    ) -> Entity:
        e = Entity.make(name, entity_type)
        e.doc_ids = list(docs)
        e.chunk_ids = [f"c-{d}" for d in docs]
        e.mention_ids = [f"m-{name}-{d}" for d in docs]
        return e

    def relation(s: Entity, predicate: str, o: Entity, docs: list[str]) -> Relation:
        r = Relation.make(s.entity_id, predicate, o.entity_id, f"{s.name} {predicate} {o.name}")
        r.doc_ids = list(docs)
        r.chunk_ids = [f"c-{d}" for d in docs]
        return r

    calder = entity("Calder Minerals", ["d1", "d2"])
    helion = entity("Helion Dynamics", ["d1", "d3"])
    northwind = entity("Northwind Motors", ["d3"])
    orphan = entity("Porthaven", ["d1"], EntityType.LOCATION)
    only_d1 = entity("Transient Ltd", ["d1"])

    entities = [calder, helion, northwind, orphan, only_d1]
    relations = [
        relation(calder, "SUPPLIES", helion, ["d1", "d2"]),
        relation(calder, "AGREEMENT_WITH", helion, ["d2"]),
        relation(helion, "SUPPLIES", northwind, ["d3"]),
        relation(calder, "SUPPLIES", only_d1, ["d1"]),
    ]
    communities = [
        Community(
            community_id="k_test_0",
            level=0,
            entity_ids=sorted(e.entity_id for e in (calder, helion, northwind)),
            title="supply chain",
            summary="Calder supplies Helion which supplies Northwind.",
            rank=3.0,
        )
    ]
    return entities, relations, communities


def load(store: GraphStore) -> tuple[list[Entity], list[Relation], list[Community]]:
    entities, relations, communities = fixture_graph()
    store.upsert_entities(entities)
    store.upsert_relations(relations)
    store.set_communities(communities)
    return entities, relations, communities


# --------------------------------------------------------------------------- #
# the conformance assertions, as plain functions over the interface
# --------------------------------------------------------------------------- #


def assert_reads_back(store: GraphStore) -> None:
    entities, relations, _ = load(store)
    assert len(store.all_entities()) == len(entities)
    assert len(store.all_relations()) == len(relations)
    first = store.get_entity(entities[0].entity_id)
    assert first is not None
    assert first.name == entities[0].name
    assert sorted(first.doc_ids) == sorted(entities[0].doc_ids)


def assert_parallel_edges_are_kept(store: GraphStore) -> None:
    entities, _, _ = load(store)
    calder = entities[0]
    predicates = {relation.predicate for relation, _ in store.neighbours(calder.entity_id)}
    assert {"SUPPLIES", "AGREEMENT_WITH"} <= predicates, (
        "two entities can be related in more than one way; collapsing that loses a fact"
    )


def assert_neighbours_are_ranked_by_support(store: GraphStore) -> None:
    entities, _, _ = load(store)
    pairs = store.neighbours(entities[0].entity_id)
    # Non-emptiness first. An empty list is trivially sorted, so the ordering
    # assertion alone passes against a backend that stores nothing -- which is
    # precisely how a conformance suite ends up certifying a broken adapter.
    assert len(pairs) >= 3, f"expected at least 3 neighbours, got {len(pairs)}"
    supports = [r.support for r, _ in pairs]
    assert supports == sorted(supports, reverse=True)


def assert_k_hop_respects_depth(store: GraphStore) -> None:
    entities, _, _ = load(store)
    calder, _helion, northwind = entities[0], entities[1], entities[2]
    one_hop, _ = store.k_hop([calder.entity_id], hops=1, max_entities=50)
    assert northwind.entity_id not in one_hop, "a two-hop node was reached in one hop"
    two_hop, _ = store.k_hop([calder.entity_id], hops=2, max_entities=50)
    assert northwind.entity_id in two_hop, "a two-hop node was not reached in two hops"


def assert_k_hop_subgraph_is_consistent(store: GraphStore) -> None:
    entities, _, _ = load(store)
    ids, relations = store.k_hop([entities[0].entity_id], hops=2, max_entities=3)
    present = set(ids)
    assert entities[0].entity_id in present, "the seed itself was not returned"
    assert 1 < len(ids) <= 3, f"expected the budget to bind at 3, got {len(ids)}"
    assert relations, "a connected seed returned no relations"
    for relation in relations:
        assert relation.subject_id in present
        assert relation.object_id in present


def assert_deleting_a_document_is_selective(store: GraphStore) -> None:
    entities, _, _ = load(store)
    calder, transient = entities[0], entities[4]
    removed = store.delete_document("d1")
    assert removed >= 1
    assert store.get_entity(calder.entity_id) is not None, (
        "an entity supported by another document was deleted"
    )
    assert store.get_entity(transient.entity_id) is None, (
        "an entity supported only by the deleted document survived"
    )


def assert_communities_round_trip(store: GraphStore) -> None:
    _, _, communities = load(store)
    stored = store.communities(0)
    assert len(stored) == 1
    assert stored[0].community_id == communities[0].community_id
    assert set(stored[0].entity_ids) == set(communities[0].entity_ids)
    assert stored[0].summary == communities[0].summary
    # A community whose members are not in the store is a dangling reference,
    # and every global answer drawn from it cites entities that do not exist.
    for entity_id in stored[0].entity_ids:
        assert store.get_entity(entity_id) is not None, (
            f"community references {entity_id}, which the store does not have"
        )


def assert_membership_is_queryable(store: GraphStore) -> None:
    entities, _, _ = load(store)
    found = store.community_of(entities[0].entity_id, 0)
    assert found is not None
    assert found.title == "supply chain"
    assert store.get_entity(entities[0].entity_id) is not None, (
        "membership resolved for an entity the store does not hold"
    )


def assert_stats_are_sane(store: GraphStore) -> None:
    entities, relations, _ = load(store)
    stats = store.stats()
    assert stats.entities == len(entities)
    assert stats.relations == len(relations)
    assert stats.isolated_entities == 1, "the deliberately isolated node was not counted"


CONFORMANCE: tuple[Callable[[GraphStore], None], ...] = (
    assert_reads_back,
    assert_parallel_edges_are_kept,
    assert_neighbours_are_ranked_by_support,
    assert_k_hop_respects_depth,
    assert_k_hop_subgraph_is_consistent,
    assert_deleting_a_document_is_selective,
    assert_communities_round_trip,
    assert_membership_is_queryable,
    assert_stats_are_sane,
)


# --------------------------------------------------------------------------- #
# memory backend: always run
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("check", CONFORMANCE, ids=lambda f: f.__name__)
def test_memory_backend_is_conformant(check: Callable[[GraphStore], None]) -> None:
    check(MemoryGraphStore())


def test_the_conformance_suite_has_teeth() -> None:
    """Test the test.

    A suite that passes against a backend that does nothing is not a suite. A
    store returning empty results for every read must fail at least one check
    -- otherwise "conformant" means nothing, which is a lesson learned the
    expensive way on an earlier system in this playbook.
    """

    class DoesNothing(MemoryGraphStore):
        def upsert_entities(self, entities: list[Entity]) -> None:
            return

        def upsert_relations(self, relations: list[Relation]) -> None:
            return

    failures = 0
    for check in CONFORMANCE:
        try:
            check(DoesNothing())
        except AssertionError:
            failures += 1
        except Exception:  # a crash is also a failure to conform
            failures += 1
    assert failures == len(CONFORMANCE), (
        f"only {failures} of {len(CONFORMANCE)} checks noticed a backend that stores nothing; "
        "the ones that passed are checking a property that holds vacuously"
    )


# --------------------------------------------------------------------------- #
# neo4j backend: opt in
# --------------------------------------------------------------------------- #


@pytest.fixture
def neo4j_store() -> Iterator[GraphStore]:  # pragma: no cover - requires a server
    from kgrag.graph.neo4j_store import Neo4jGraphStore  # noqa: PLC0415 - optional extra

    store = Neo4jGraphStore(
        uri=NEO4J_URI,
        user=os.environ.get("RAG_GRAPH__NEO4J_USER", "neo4j"),
        password=NEO4J_PASSWORD,
        database=os.environ.get("RAG_GRAPH__NEO4J_DATABASE", "neo4j"),
    )
    store._run("MATCH (n) DETACH DELETE n")
    try:
        yield store
    finally:
        store._run("MATCH (n) DETACH DELETE n")
        store.close()


@requires_neo4j
@pytest.mark.neo4j
@pytest.mark.parametrize("check", CONFORMANCE, ids=lambda f: f.__name__)
def test_neo4j_backend_is_conformant(
    neo4j_store: GraphStore, check: Callable[[GraphStore], None]
) -> None:  # pragma: no cover - requires a server
    check(neo4j_store)
