"""LOCAL search: entity linking, k-hop traversal, subgraph as context.

The question this mode answers is "what does the corpus say about X and the
things immediately around X". It is the mode where a knowledge graph obviously
beats vector retrieval, and the reason is specific: the facts about X are
scattered across a dozen chunks in several documents, and no single chunk
contains the join. The graph has already done the join.

Three things here are less obvious than the traversal itself.

**The subgraph is converted to text, and the conversion is the prompt.** A
subgraph is not context; a list of sentences is. Relations are rendered as
statements with their support count, entities as name-type-description lines,
and both are ordered by support so that truncation keeps the best-corroborated
material.

**Source chunks are attached, ranked against the query.** The graph carries
structure but drops numbers, dates and qualifications -- "12 gigawatt-hours
per year through 2029" survives nowhere in a SUPPLIES edge. Attaching the
chunks behind the top entities is what lets a local answer be specific, and
ranking them against the query is what stops twelve chunks about one company
crowding out the two that answer the question.

**Confidence is computed and returned.** A traversal that starts from a weak
link is the failure mode that matters -- a coherent neighbourhood of the wrong
entity -- and it is indistinguishable from success by inspection of the
context alone. The score combines link quality with how much structure was
actually found, and the router uses it to decide whether to fall back.
"""

from __future__ import annotations

from dataclasses import dataclass

from kgrag.graph.base import GraphStore
from kgrag.models import ContextUnit, Entity, Relation, RetrievalMode
from kgrag.retrieval.link import EntityLinker, LinkedEntity
from kgrag.retrieval.vector import ChunkIndex
from kgrag.settings import RetrievalSettings


@dataclass
class LocalResult:
    units: list[ContextUnit]
    seed_ids: list[str]
    entity_ids: list[str]
    relations: list[Relation]
    confidence: float
    reason: str


class LocalSearcher:
    def __init__(
        self,
        store: GraphStore,
        linker: EntityLinker,
        settings: RetrievalSettings,
        index: ChunkIndex | None = None,
    ) -> None:
        self._store = store
        self._linker = linker
        self._s = settings
        self._index = index

    def search(self, question: str, links: list[LinkedEntity] | None = None) -> LocalResult:
        links = (
            links
            if links is not None
            else self._linker.link(
                question, self._s.max_seed_entities, self._s.entity_link_min_score
            )
        )
        if not links:
            return LocalResult([], [], [], [], 0.0, "no entity in the question linked to the graph")

        seed_ids = [link.entity.entity_id for link in links]
        entity_ids, relations = self._store.k_hop(
            seed_ids, self._s.hops, self._s.max_subgraph_entities
        )
        if not entity_ids:
            return LocalResult(
                [], seed_ids, [], [], 0.0, "linked entities have no edges in the graph"
            )

        confidence, reason = self._confidence(links, entity_ids, relations)
        units = self._to_units(question, links, entity_ids, relations)
        return LocalResult(units, seed_ids, entity_ids, relations, confidence, reason)

    def _confidence(
        self, links: list[LinkedEntity], entity_ids: list[str], relations: list[Relation]
    ) -> tuple[float, str]:
        """How much to trust this subgraph.

        Three factors, multiplied rather than averaged. Multiplying means any
        one of them being near zero sinks the result, which is the behaviour
        wanted: a perfect link into a node with no edges is useless, and so is
        a rich neighbourhood reached through a guess.
        """
        best_link = max(link.score for link in links)
        structure = min(1.0, len(relations) / 4.0)
        breadth = min(1.0, len(entity_ids) / 6.0)
        score = best_link * (0.45 + 0.35 * structure + 0.20 * breadth)

        if best_link < 0.7:
            reason = f"weak entity link ({best_link:.2f}); the seed may be the wrong entity"
        elif not relations:
            reason = "seed entities are isolated in the graph"
        elif len(relations) < 3:
            reason = f"thin neighbourhood ({len(relations)} relations)"
        else:
            reason = f"{len(entity_ids)} entities and {len(relations)} relations around the seeds"
        return round(score, 4), reason

    def _to_units(
        self,
        question: str,
        links: list[LinkedEntity],
        entity_ids: list[str],
        relations: list[Relation],
    ) -> list[ContextUnit]:
        entities: dict[str, Entity] = {}
        for entity_id in entity_ids:
            entity = self._store.get_entity(entity_id)
            if entity is not None:
                entities[entity_id] = entity

        seeds = {link.entity.entity_id: link.score for link in links}
        units: list[ContextUnit] = []

        for entity_id, entity in entities.items():
            description = entity.description
            if description.startswith(f"{entity.name}:"):
                description = description.split(":", 1)[1].strip()
            text = f"{entity.name} ({entity.type.value})"
            if description and description != entity.name:
                text += f" -- {description}"
            if entity.aliases:
                text += f" [also written: {', '.join(sorted(entity.aliases)[:3])}]"
            units.append(
                ContextUnit(
                    kind="entity",
                    ref_id=entity_id,
                    text=text,
                    # Seeds sort above their neighbourhood; within the
                    # neighbourhood, better-connected entities first.
                    score=seeds.get(entity_id, 0.0) + 0.001 * self._store.degree(entity_id),
                    doc_ids=list(entity.doc_ids),
                )
            )

        for relation in relations:
            subject = entities.get(relation.subject_id)
            obj = entities.get(relation.object_id)
            if subject is None or obj is None:
                continue
            statement = f"{subject.name} {relation.predicate.replace('_', ' ').lower()} {obj.name}"
            if relation.description:
                statement += f". Source sentence: {relation.description}"
            units.append(
                ContextUnit(
                    kind="relation",
                    ref_id=relation.relation_id,
                    text=statement,
                    score=1.0 + relation.support,
                    doc_ids=list(relation.doc_ids),
                )
            )

        if self._index is not None and self._s.include_source_chunks:
            wanted: list[str] = []
            for entity_id in list(seeds) + entity_ids:
                entity = entities.get(entity_id)
                if entity is not None:
                    wanted.extend(entity.chunk_ids)
            budget = self._s.chunks_per_entity * max(len(seeds), 1)
            for scored in self._index.by_entity(list(dict.fromkeys(wanted)), question, budget):
                units.append(
                    ContextUnit(
                        kind="chunk",
                        ref_id=scored.chunk.chunk_id,
                        text=scored.chunk.text,
                        score=scored.score,
                        doc_ids=[scored.chunk.doc_id],
                    )
                )

        # Relations first (they are the graph's contribution), then entities,
        # then raw text. Within each kind, by score. A generator reading
        # top-down therefore sees the joined structure before the prose, which
        # is what makes the answer describe relationships rather than recite a
        # passage.
        rank = {"relation": 0, "entity": 1, "chunk": 2}
        units.sort(key=lambda u: (rank[u.kind], -u.score, u.ref_id))
        return units[: self._s.max_context_units]


LOCAL_MODE = RetrievalMode.LOCAL
