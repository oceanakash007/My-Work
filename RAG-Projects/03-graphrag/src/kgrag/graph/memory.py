"""In-process graph store backed by networkx, persisted as JSON.

The default backend. It is not a toy: it holds the whole graph in memory, which
is the right trade below roughly a million edges (a few hundred megabytes), and
it makes the entire pipeline runnable, testable and reproducible with no
external service. Above that, or when several processes must share one graph,
the Neo4j backend is the answer and the interface is identical.

Persistence is plain JSON rather than pickle. Pickle would be faster and would
save the code that follows, and it would also make the graph unreadable by
anything but this exact version of this package -- a property that is fine
until the day an operator needs to look at what is actually stored.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import networkx as nx

from kgrag.logging_setup import get_logger
from kgrag.models import Community, Entity, GraphStats, Relation
from kgrag.telemetry import (
    GRAPH_DENSITY,
    GRAPH_ENTITIES,
    GRAPH_ISOLATED,
    GRAPH_LARGEST_COMPONENT,
    GRAPH_RELATIONS,
)

log = get_logger(__name__)

SCHEMA_VERSION = 1


class MemoryGraphStore:
    def __init__(self) -> None:
        self._graph: nx.MultiGraph[str] = nx.MultiGraph()
        self._entities: dict[str, Entity] = {}
        self._relations: dict[str, Relation] = {}
        self._communities: dict[str, Community] = {}
        self._by_level: dict[int, list[str]] = defaultdict(list)
        self._membership: dict[int, dict[str, str]] = defaultdict(dict)
        # doc_id -> content hash of the document AS INGESTED.
        #
        # Deriving this from the chunk index was tried first and is not
        # possible: a chunk's text is the document's text plus a prefixed
        # headline plus overlap from its neighbour, so no function of the
        # chunks reproduces the hash of the document. The derivation silently
        # never matched, and every "unchanged" document was re-extracted on
        # every ingest -- the exact cost incremental ingestion exists to
        # avoid, hidden behind a correct-looking result.
        self._document_hashes: dict[str, str] = {}

    # -- writes ------------------------------------------------------------ #

    def upsert_entities(self, entities: list[Entity]) -> None:
        for entity in entities:
            existing = self._entities.get(entity.entity_id)
            if existing is None:
                self._entities[entity.entity_id] = entity
            else:
                # Merge provenance rather than replace. An incremental ingest
                # that overwrote the entity would drop the chunk and document
                # ids contributed by every earlier batch, and the entity would
                # quietly stop being citable from the documents that
                # introduced it.
                for field_name in ("aliases", "mention_ids", "chunk_ids", "doc_ids"):
                    merged = list(
                        dict.fromkeys(getattr(existing, field_name) + getattr(entity, field_name))
                    )
                    setattr(existing, field_name, merged)
                if len(entity.description) > len(existing.description):
                    existing.description = entity.description
            self._graph.add_node(entity.entity_id)

    def upsert_relations(self, relations: list[Relation]) -> None:
        for relation in relations:
            if (
                relation.subject_id not in self._entities
                or relation.object_id not in self._entities
            ):
                # networkx would create the missing endpoint as a bare node.
                # That node then has no Entity record, so it is invisible to
                # `all_entities` but counted by `stats`, it cannot be
                # summarised, and it appears in traversals as an id with no
                # name. Refusing the edge keeps the two views of the graph in
                # agreement; the caller's contract is entities before
                # relations.
                log.warning(
                    "relation_dropped_unknown_endpoint",
                    relation_id=relation.relation_id,
                    subject=relation.subject_id,
                    object=relation.object_id,
                )
                continue
            existing = self._relations.get(relation.relation_id)
            if existing is None:
                self._relations[relation.relation_id] = relation
            else:
                existing.chunk_ids = list(dict.fromkeys(existing.chunk_ids + relation.chunk_ids))
                existing.doc_ids = list(dict.fromkeys(existing.doc_ids + relation.doc_ids))
                if len(relation.description) > len(existing.description):
                    existing.description = relation.description
                continue
            self._graph.add_edge(
                relation.subject_id,
                relation.object_id,
                key=relation.relation_id,
                predicate=relation.predicate,
            )

    def record_document(self, doc_id: str, content_hash: str) -> None:
        self._document_hashes[doc_id] = content_hash

    def document_hashes(self) -> dict[str, str]:
        return dict(self._document_hashes)

    def set_communities(self, communities: list[Community]) -> None:
        self._communities = {c.community_id: c for c in communities}
        self._by_level = defaultdict(list)
        self._membership = defaultdict(dict)
        for community in communities:
            self._by_level[community.level].append(community.community_id)
            for entity_id in community.entity_ids:
                self._membership[community.level][entity_id] = community.community_id

    def delete_document(self, doc_id: str) -> int:
        """Remove a document's contribution to the graph.

        An entity or relation supported ONLY by this document is deleted; one
        supported by others keeps its node and loses this document from its
        provenance. That asymmetry is the whole point -- a naive "delete every
        entity mentioned in this document" removes Helion Dynamics because one
        article about it was retracted.
        """
        removed = 0
        self._document_hashes.pop(doc_id, None)
        for relation_id, relation in list(self._relations.items()):
            if doc_id not in relation.doc_ids:
                continue
            relation.doc_ids = [d for d in relation.doc_ids if d != doc_id]
            if not relation.doc_ids:
                del self._relations[relation_id]
                if self._graph.has_edge(relation.subject_id, relation.object_id, key=relation_id):
                    self._graph.remove_edge(
                        relation.subject_id, relation.object_id, key=relation_id
                    )

        for entity_id, entity in list(self._entities.items()):
            if doc_id not in entity.doc_ids:
                continue
            entity.doc_ids = [d for d in entity.doc_ids if d != doc_id]
            if not entity.doc_ids:
                del self._entities[entity_id]
                if self._graph.has_node(entity_id):
                    self._graph.remove_node(entity_id)
                removed += 1
        return removed

    # -- reads ------------------------------------------------------------- #

    def get_entity(self, entity_id: str) -> Entity | None:
        return self._entities.get(entity_id)

    def all_entities(self) -> list[Entity]:
        return sorted(self._entities.values(), key=lambda e: e.entity_id)

    def all_relations(self) -> list[Relation]:
        return sorted(self._relations.values(), key=lambda r: r.relation_id)

    def neighbours(self, entity_id: str) -> list[tuple[Relation, str]]:
        if entity_id not in self._graph:
            return []
        out: list[tuple[Relation, str]] = []
        for _, other, key in self._graph.edges(entity_id, keys=True):
            relation = self._relations.get(key)
            if relation is not None:
                out.append((relation, other))
        return sorted(out, key=lambda pair: (-pair[0].support, pair[0].relation_id))

    def degree(self, entity_id: str) -> int:
        return int(self._graph.degree(entity_id)) if entity_id in self._graph else 0

    def k_hop(
        self, seed_ids: list[str], hops: int, max_entities: int
    ) -> tuple[list[str], list[Relation]]:
        seen: dict[str, int] = {}
        queue: deque[tuple[str, int]] = deque()
        for seed in seed_ids:
            if seed in self._graph and seed not in seen:
                seen[seed] = 0
                queue.append((seed, 0))

        relations: dict[str, Relation] = {}
        while queue:
            node, depth = queue.popleft()
            if depth >= hops:
                continue
            # Highest-support edges first, so a budget-truncated subgraph keeps
            # the best-corroborated relations rather than an arbitrary slice.
            for relation, other in self.neighbours(node):
                relations[relation.relation_id] = relation
                if other not in seen:
                    if len(seen) >= max_entities:
                        # Stop admitting new entities, but finish this node's
                        # edge list: an edge between two already-admitted
                        # entities costs nothing and dropping it would leave
                        # visible holes in the subgraph.
                        continue
                    seen[other] = depth + 1
                    queue.append((other, depth + 1))

        # Edges whose far end never made it into the budget are dropped, so the
        # returned subgraph is internally consistent: every relation's two
        # endpoints are present.
        kept = {
            rid: r for rid, r in relations.items() if r.subject_id in seen and r.object_id in seen
        }
        ordered = sorted(seen, key=lambda e: (seen[e], e))
        return ordered, sorted(kept.values(), key=lambda r: (-r.support, r.relation_id))

    def communities(self, level: int | None = None) -> list[Community]:
        if level is None:
            return sorted(self._communities.values(), key=lambda c: (c.level, c.community_id))
        return sorted(
            (self._communities[cid] for cid in self._by_level.get(level, [])),
            key=lambda c: c.community_id,
        )

    def community_of(self, entity_id: str, level: int) -> Community | None:
        community_id = self._membership.get(level, {}).get(entity_id)
        return self._communities.get(community_id) if community_id else None

    def levels(self) -> list[int]:
        return sorted(self._by_level)

    def stats(self) -> GraphStats:
        entities = len(self._entities)
        relations = len(self._relations)
        isolated = sum(1 for e in self._entities if self._graph.degree(e) == 0)
        components = (
            max((len(c) for c in nx.connected_components(self._graph)), default=0)
            if entities
            else 0
        )
        # Density on the SIMPLE graph: counting parallel edges (two entities
        # can be linked by SUPPLIES and AGREEMENT_WITH) makes density exceed 1
        # and makes the metric useless as a drift signal.
        simple: nx.Graph[str] = nx.Graph(self._graph)
        density = nx.density(simple) if entities > 1 else 0.0
        mean_degree = (2 * simple.number_of_edges() / entities) if entities else 0.0

        GRAPH_ENTITIES.set(entities)
        GRAPH_RELATIONS.set(relations)
        GRAPH_ISOLATED.set(isolated)
        GRAPH_DENSITY.set(density)
        GRAPH_LARGEST_COMPONENT.set(components / entities if entities else 0.0)

        return GraphStats(
            entities=entities,
            relations=relations,
            communities=len(self._communities),
            levels=len(self._by_level),
            isolated_entities=isolated,
            mean_degree=round(mean_degree, 3),
            density=round(density, 5),
            largest_component=components,
        )

    # -- persistence -------------------------------------------------------- #

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            # `.dump()`, not `model_dump()`: computed fields must not be
            # written, or the file cannot be read back (extra="forbid").
            "entities": [e.dump() for e in self.all_entities()],
            "relations": [r.dump() for r in self.all_relations()],
            "communities": [c.dump() for c in self.communities()],
            "document_hashes": dict(sorted(self._document_hashes.items())),
        }
        target = path / "graph.json"
        # Write to a temporary file and rename. A crash half-way through a
        # direct write leaves a truncated graph.json that loads as valid JSON
        # right up to the point it does not, and the failure appears at query
        # time rather than at write time.
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(target)
        log.info("graph_saved", path=str(target), entities=len(self._entities))

    @staticmethod
    def load(path: Path) -> MemoryGraphStore:
        target = path / "graph.json"
        if not target.exists():
            raise FileNotFoundError(f"no graph at {target}; run `kg build` first")
        payload = json.loads(target.read_text(encoding="utf-8"))
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"graph at {target} has schema version {version}, this build expects "
                f"{SCHEMA_VERSION}; rebuild with `kg build --rebuild`"
            )
        store = MemoryGraphStore()
        store.upsert_entities([Entity.model_validate(e) for e in payload["entities"]])
        store.upsert_relations([Relation.model_validate(r) for r in payload["relations"]])
        store.set_communities([Community.model_validate(c) for c in payload["communities"]])
        store._document_hashes = dict(payload.get("document_hashes", {}))
        return store
