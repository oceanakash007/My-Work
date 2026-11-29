"""The graph store interface.

Two backends implement it: an in-process networkx store (the default, and what
the tests and quickstart use) and a Neo4j store. Keeping the interface narrow
is what makes that honest -- every method here is something both backends can
do efficiently, and anything one backend could do far better than the other
(streaming Cypher, whole-graph algorithms server-side) is deliberately absent
rather than emulated badly.

The one method worth arguing about is ``k_hop``. It could be expressed as
repeated ``neighbours`` calls, which would make the interface smaller. It is
not, because on Neo4j that is N+1 round trips per query and a single Cypher
traversal instead -- the difference between 400 ms and 8 ms on a graph of any
size. An interface that forces the fast backend to be slow is the wrong
interface.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from kgrag.models import Community, Entity, GraphStats, Relation


@runtime_checkable
class GraphStore(Protocol):
    # -- writes ------------------------------------------------------------ #
    def upsert_entities(self, entities: list[Entity]) -> None: ...

    def upsert_relations(self, relations: list[Relation]) -> None: ...

    def set_communities(self, communities: list[Community]) -> None: ...

    def delete_document(self, doc_id: str) -> int:
        """Remove one document's contribution.

        Returns the number of entities removed outright. An entity mentioned
        by other documents keeps its node and loses only this document's
        provenance -- deleting it would silently destroy edges that other
        documents still support.
        """
        ...

    # -- reads ------------------------------------------------------------- #
    def get_entity(self, entity_id: str) -> Entity | None: ...

    def all_entities(self) -> list[Entity]: ...

    def all_relations(self) -> list[Relation]: ...

    def neighbours(self, entity_id: str) -> list[tuple[Relation, str]]: ...

    def degree(self, entity_id: str) -> int: ...

    def k_hop(
        self, seed_ids: list[str], hops: int, max_entities: int
    ) -> tuple[list[str], list[Relation]]:
        """Breadth-first neighbourhood around the seeds.

        Must expand *by hop*, not by any cheaper order: truncating at
        ``max_entities`` part-way through hop 1 and never reaching hop 2 gives
        a subgraph whose shape depends on iteration order rather than on
        distance, and local answers then vary between runs for no visible
        reason.
        """
        ...

    def communities(self, level: int | None = None) -> list[Community]: ...

    def community_of(self, entity_id: str, level: int) -> Community | None: ...

    def stats(self) -> GraphStats: ...
