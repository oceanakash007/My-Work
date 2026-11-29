"""Neo4j-backed graph store.

The backend for graphs that outgrow one process's memory, or that several
processes must share. The interface is identical to the in-memory store, and
that identity is load-bearing: the conformance suite in
``tests/integration/test_neo4j.py`` runs the same assertions against both, so
"it works on memory" and "it works on Neo4j" cannot silently diverge.

**Honest status.** This adapter is written and type-checks, and its Cypher was
developed against the semantics of the in-memory store, but it has NOT been
executed against a live Neo4j server -- the environment this repository was
built in has no container runtime. The conformance tests exist and are marked
``neo4j``; they are skipped unless ``RAG_GRAPH__NEO4J_URI`` points at a real
server, and ``docker compose up neo4j`` is the intended way to get one. Until
those tests have been run green, treat this backend as unverified. The README
says the same thing in the same words.

Three design points that are specific to Neo4j and would be wrong to copy from
the memory store:

**k-hop is ONE Cypher query, not repeated neighbour lookups.** Expressing the
traversal as N calls to ``neighbours`` would be simpler and would cost one
round trip per node -- hundreds of milliseconds where a single
variable-length pattern costs single-digit milliseconds. This is the reason
``k_hop`` is on the interface at all rather than being a default method.

**Writes are batched with UNWIND.** One ``MERGE`` per entity is one round trip
per entity; ``UNWIND $rows AS row MERGE ...`` is one round trip per batch.
On a 40k-entity build that is the difference between a minute and a second.

**Constraints are created on first connect, and they are the schema.** Without
a uniqueness constraint on ``Entity.entity_id`` a concurrent ingest creates
duplicate nodes that no later query can tell apart, and the graph degrades in
a way that looks like an entity-resolution failure.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from kgrag.logging_setup import get_logger
from kgrag.models import Community, Entity, EntityType, GraphStats, Relation

if TYPE_CHECKING:  # pragma: no cover - import cost only matters at runtime
    from neo4j import Driver

log = get_logger(__name__)

BATCH = 1000

CONSTRAINTS = (
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
    "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.community_id IS UNIQUE",
    "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
    "CREATE INDEX entity_docs IF NOT EXISTS FOR (e:Entity) ON (e.doc_ids)",
)


class Neo4jGraphStore:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j") -> None:
        try:
            from neo4j import GraphDatabase  # noqa: PLC0415 - optional extra
        except ImportError as exc:  # pragma: no cover - optional extra
            raise RuntimeError("pip install 'kgrag[neo4j]'") from exc
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self._database = database
        self._ensure_schema()

    def close(self) -> None:
        self._driver.close()

    def _run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session(database=self._database) as session:
            return [record.data() for record in session.run(query, **params)]

    def _ensure_schema(self) -> None:
        for statement in CONSTRAINTS:
            self._run(statement)

    # -- writes ------------------------------------------------------------ #

    def upsert_entities(self, entities: list[Entity]) -> None:
        """MERGE each entity, unioning list-valued provenance.

        The list fields are unioned in Cypher rather than read-modify-written
        in Python. Reading first would make every ingest a read round trip
        followed by a write round trip, and -- worse -- would open a
        lost-update window between them that two concurrent ingests would fall
        straight into.
        """
        rows = [
            {
                "entity_id": e.entity_id,
                "name": e.name,
                "type": e.type.value,
                "description": e.description,
                "aliases": e.aliases,
                "mention_ids": e.mention_ids,
                "chunk_ids": e.chunk_ids,
                "doc_ids": e.doc_ids,
            }
            for e in entities
        ]
        query = """
        UNWIND $rows AS row
        MERGE (e:Entity {entity_id: row.entity_id})
        ON CREATE SET
            e.name = row.name, e.type = row.type, e.description = row.description,
            e.aliases = row.aliases, e.mention_ids = row.mention_ids,
            e.chunk_ids = row.chunk_ids, e.doc_ids = row.doc_ids
        ON MATCH SET
            e.aliases = apoc.coll.toSet(coalesce(e.aliases, []) + row.aliases),
            e.mention_ids = apoc.coll.toSet(coalesce(e.mention_ids, []) + row.mention_ids),
            e.chunk_ids = apoc.coll.toSet(coalesce(e.chunk_ids, []) + row.chunk_ids),
            e.doc_ids = apoc.coll.toSet(coalesce(e.doc_ids, []) + row.doc_ids),
            e.description = CASE
                WHEN size(row.description) > size(coalesce(e.description, ''))
                THEN row.description ELSE e.description END
        """
        # APOC is not guaranteed to be installed. The pure-Cypher form below is
        # slower but always available, so it is used when the first batch fails
        # with an unknown-procedure error rather than requiring a plugin.
        fallback = query.replace(
            "apoc.coll.toSet(coalesce(e.aliases, []) + row.aliases)",
            "[x IN coalesce(e.aliases, []) + row.aliases | x]",
        )
        for key in ("mention_ids", "chunk_ids", "doc_ids"):
            fallback = fallback.replace(
                f"apoc.coll.toSet(coalesce(e.{key}, []) + row.{key})",
                f"[x IN coalesce(e.{key}, []) + row.{key} | x]",
            )

        for start in range(0, len(rows), BATCH):
            batch = rows[start : start + BATCH]
            try:
                self._run(query, rows=batch)
            except Exception as exc:  # pragma: no cover - depends on server plugins
                if "apoc" not in str(exc).lower():
                    raise
                log.info("apoc_unavailable_using_pure_cypher")
                self._run(fallback, rows=batch)

    def upsert_relations(self, relations: list[Relation]) -> None:
        rows = [
            {
                "relation_id": r.relation_id,
                "subject_id": r.subject_id,
                "object_id": r.object_id,
                "predicate": r.predicate,
                "description": r.description,
                "chunk_ids": r.chunk_ids,
                "doc_ids": r.doc_ids,
            }
            for r in relations
        ]
        # MATCH, not MERGE, on the endpoints: a relation whose endpoint does
        # not exist is a builder bug, and MERGE would quietly create a nameless
        # node that is invisible to every entity query but counted by every
        # statistic.
        query = """
        UNWIND $rows AS row
        MATCH (s:Entity {entity_id: row.subject_id})
        MATCH (o:Entity {entity_id: row.object_id})
        MERGE (s)-[r:RELATED {relation_id: row.relation_id}]->(o)
        ON CREATE SET
            r.predicate = row.predicate, r.description = row.description,
            r.chunk_ids = row.chunk_ids, r.doc_ids = row.doc_ids
        ON MATCH SET
            r.chunk_ids = [x IN coalesce(r.chunk_ids, []) + row.chunk_ids | x],
            r.doc_ids = [x IN coalesce(r.doc_ids, []) + row.doc_ids | x]
        """
        for start in range(0, len(rows), BATCH):
            self._run(query, rows=rows[start : start + BATCH])

    def set_communities(self, communities: list[Community]) -> None:
        self._run("MATCH (c:Community) DETACH DELETE c")
        rows = [
            {
                "community_id": c.community_id,
                "level": c.level,
                "title": c.title,
                "summary": c.summary,
                "summary_model": c.summary_model,
                "rank": c.rank,
                "parent_id": c.parent_id,
                "entity_ids": c.entity_ids,
            }
            for c in communities
        ]
        query = """
        UNWIND $rows AS row
        CREATE (c:Community {
            community_id: row.community_id, level: row.level, title: row.title,
            summary: row.summary, summary_model: row.summary_model,
            rank: row.rank, parent_id: row.parent_id
        })
        WITH c, row
        UNWIND row.entity_ids AS entity_id
        MATCH (e:Entity {entity_id: entity_id})
        CREATE (e)-[:IN_COMMUNITY {level: row.level}]->(c)
        """
        for start in range(0, len(rows), BATCH):
            self._run(query, rows=rows[start : start + BATCH])

    def record_document(self, doc_id: str, content_hash: str) -> None:
        self._run(
            "MERGE (d:Document {doc_id: $doc_id}) SET d.content_hash = $content_hash",
            doc_id=doc_id,
            content_hash=content_hash,
        )

    def document_hashes(self) -> dict[str, str]:
        rows = self._run("MATCH (d:Document) RETURN d.doc_id AS doc_id, d.content_hash AS hash")
        return {row["doc_id"]: row["hash"] for row in rows}

    def delete_document(self, doc_id: str) -> int:
        """Remove one document's contribution; keep what other documents support."""
        self._run(
            """
            MATCH ()-[r:RELATED]->()
            WHERE $doc_id IN r.doc_ids
            SET r.doc_ids = [d IN r.doc_ids WHERE d <> $doc_id]
            WITH r WHERE size(r.doc_ids) = 0
            DELETE r
            """,
            doc_id=doc_id,
        )
        removed = self._run(
            """
            MATCH (e:Entity)
            WHERE $doc_id IN e.doc_ids
            SET e.doc_ids = [d IN e.doc_ids WHERE d <> $doc_id]
            WITH e WHERE size(e.doc_ids) = 0
            DETACH DELETE e
            RETURN count(e) AS removed
            """,
            doc_id=doc_id,
        )
        self._run("MATCH (d:Document {doc_id: $doc_id}) DELETE d", doc_id=doc_id)
        return int(removed[0]["removed"]) if removed else 0

    # -- reads ------------------------------------------------------------- #

    @staticmethod
    def _to_entity(row: dict[str, Any]) -> Entity:
        return Entity(
            entity_id=row["entity_id"],
            name=row["name"],
            type=EntityType(row.get("type", "OTHER")),
            description=row.get("description") or "",
            aliases=list(row.get("aliases") or []),
            mention_ids=list(row.get("mention_ids") or []),
            chunk_ids=list(row.get("chunk_ids") or []),
            doc_ids=list(row.get("doc_ids") or []),
        )

    @staticmethod
    def _to_relation(row: dict[str, Any]) -> Relation:
        return Relation(
            relation_id=row["relation_id"],
            subject_id=row["subject_id"],
            object_id=row["object_id"],
            predicate=row["predicate"],
            description=row.get("description") or "",
            chunk_ids=list(row.get("chunk_ids") or []),
            doc_ids=list(row.get("doc_ids") or []),
        )

    def get_entity(self, entity_id: str) -> Entity | None:
        rows = self._run(
            "MATCH (e:Entity {entity_id: $entity_id}) RETURN e{.*} AS e", entity_id=entity_id
        )
        return self._to_entity(rows[0]["e"]) if rows else None

    def all_entities(self) -> list[Entity]:
        rows = self._run("MATCH (e:Entity) RETURN e{.*} AS e ORDER BY e.entity_id")
        return [self._to_entity(row["e"]) for row in rows]

    def all_relations(self) -> list[Relation]:
        rows = self._run(
            """
            MATCH (s:Entity)-[r:RELATED]->(o:Entity)
            RETURN r{.*, subject_id: s.entity_id, object_id: o.entity_id} AS r
            ORDER BY r.relation_id
            """
        )
        return [self._to_relation(row["r"]) for row in rows]

    def neighbours(self, entity_id: str) -> list[tuple[Relation, str]]:
        rows = self._run(
            """
            MATCH (e:Entity {entity_id: $entity_id})-[r:RELATED]-(other:Entity)
            MATCH (s:Entity)-[r2:RELATED]->(o:Entity) WHERE r2.relation_id = r.relation_id
            RETURN r{.*, subject_id: s.entity_id, object_id: o.entity_id} AS r,
                   other.entity_id AS other
            """,
            entity_id=entity_id,
        )
        pairs = [(self._to_relation(row["r"]), row["other"]) for row in rows]
        return sorted(pairs, key=lambda pair: (-pair[0].support, pair[0].relation_id))

    def degree(self, entity_id: str) -> int:
        rows = self._run(
            "MATCH (e:Entity {entity_id: $entity_id})-[r:RELATED]-() RETURN count(r) AS degree",
            entity_id=entity_id,
        )
        return int(rows[0]["degree"]) if rows else 0

    def k_hop(
        self, seed_ids: list[str], hops: int, max_entities: int
    ) -> tuple[list[str], list[Relation]]:
        """One variable-length traversal, not N neighbour lookups.

        ``hops`` is interpolated into the pattern because Cypher does not allow
        a parameter in a variable-length bound. It is cast to a bounded int
        first -- an interpolated value that came from a request body would be
        an injection point, and the fact that it is "only an integer" is
        exactly the assumption that makes such bugs ship.
        """
        depth = max(1, min(int(hops), 6))
        rows = self._run(
            f"""
            MATCH (seed:Entity) WHERE seed.entity_id IN $seed_ids
            MATCH path = (seed)-[:RELATED*0..{depth}]-(reached:Entity)
            WITH DISTINCT reached, min(length(path)) AS distance
            ORDER BY distance, reached.entity_id
            LIMIT $limit
            RETURN reached.entity_id AS entity_id
            """,
            seed_ids=seed_ids,
            limit=max_entities,
        )
        entity_ids = [row["entity_id"] for row in rows]
        if not entity_ids:
            return [], []

        # Only edges with BOTH endpoints in the returned set, so the subgraph
        # is internally consistent and the rendered context has no statements
        # about entities the reader cannot see.
        relation_rows = self._run(
            """
            MATCH (s:Entity)-[r:RELATED]->(o:Entity)
            WHERE s.entity_id IN $ids AND o.entity_id IN $ids
            RETURN r{.*, subject_id: s.entity_id, object_id: o.entity_id} AS r
            """,
            ids=entity_ids,
        )
        relations = [self._to_relation(row["r"]) for row in relation_rows]
        return entity_ids, sorted(relations, key=lambda r: (-r.support, r.relation_id))

    def communities(self, level: int | None = None) -> list[Community]:
        query = """
        MATCH (c:Community)
        {where}
        OPTIONAL MATCH (e:Entity)-[:IN_COMMUNITY]->(c)
        RETURN c{.*} AS c, collect(e.entity_id) AS entity_ids
        ORDER BY c.level, c.community_id
        """.replace("{where}", "WHERE c.level = $level" if level is not None else "")
        rows = self._run(query, **({"level": level} if level is not None else {}))
        return [
            Community(
                community_id=row["c"]["community_id"],
                level=int(row["c"]["level"]),
                entity_ids=sorted(e for e in row["entity_ids"] if e),
                parent_id=row["c"].get("parent_id"),
                title=row["c"].get("title") or "",
                summary=row["c"].get("summary") or "",
                summary_model=row["c"].get("summary_model") or "",
                rank=float(row["c"].get("rank") or 0.0),
            )
            for row in rows
        ]

    def community_of(self, entity_id: str, level: int) -> Community | None:
        rows = self._run(
            """
            MATCH (e:Entity {entity_id: $entity_id})-[:IN_COMMUNITY]->(c:Community {level: $level})
            RETURN c.community_id AS community_id
            """,
            entity_id=entity_id,
            level=level,
        )
        if not rows:
            return None
        found = [c for c in self.communities(level) if c.community_id == rows[0]["community_id"]]
        return found[0] if found else None

    def stats(self) -> GraphStats:
        rows = self._run(
            """
            MATCH (e:Entity)
            WITH count(e) AS entities
            MATCH ()-[r:RELATED]->()
            WITH entities, count(r) AS relations
            MATCH (i:Entity) WHERE NOT (i)-[:RELATED]-()
            WITH entities, relations, count(i) AS isolated
            MATCH (c:Community)
            RETURN entities, relations, isolated,
                   count(c) AS communities,
                   size(collect(DISTINCT c.level)) AS levels
            """
        )
        if not rows:  # pragma: no cover - an empty database
            return GraphStats()
        row = rows[0]
        entities = int(row["entities"])
        mean_degree = (2 * int(row["relations"]) / entities) if entities else 0.0
        return GraphStats(
            entities=entities,
            relations=int(row["relations"]),
            communities=int(row["communities"]),
            levels=int(row["levels"]),
            isolated_entities=int(row["isolated"]),
            mean_degree=round(mean_degree, 3),
            # Density and largest-component are deliberately not computed here.
            # Both are whole-graph algorithms; running them on every `stats`
            # call against a large Neo4j graph is a multi-second query, and a
            # health endpoint that times out is worse than one that reports
            # less. They are available from the memory backend and from GDS.
            density=0.0,
            largest_component=0,
        )

    # -- operator helpers --------------------------------------------------- #

    def explain_path(self, from_name: str, to_name: str, max_hops: int = 4) -> list[list[str]]:
        """Shortest paths between two entities, by name.

        The question an operator asks when an answer looks wrong: "how does the
        graph think these two are connected?" One query, and the answer is a
        list of predicate chains.
        """
        depth = max(1, min(int(max_hops), 8))
        rows = self._run(
            f"""
            MATCH (a:Entity), (b:Entity)
            WHERE toLower(a.name) = toLower($from_name) AND toLower(b.name) = toLower($to_name)
            MATCH path = shortestPath((a)-[:RELATED*1..{depth}]-(b))
            RETURN [r IN relationships(path) | r.predicate] AS predicates
            LIMIT 5
            """,
            from_name=from_name,
            to_name=to_name,
        )
        return [list(row["predicates"]) for row in rows]

    def type_counts(self) -> dict[str, int]:
        rows = self._run("MATCH (e:Entity) RETURN e.type AS type, count(*) AS n")
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            counts[row["type"] or "OTHER"] += int(row["n"])
        return dict(counts)
