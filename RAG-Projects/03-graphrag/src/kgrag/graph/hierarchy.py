"""Turning a Leiden partition hierarchy into ``Community`` objects.

Three things happen here that the algorithm itself does not do.

**Parent links.** Leiden gives independent partitions per level; the nesting is
implied but not expressed. Since every level is a coarsening of the one below,
each level-k community sits inside exactly one level-(k+1) community, and that
link is what lets global search start coarse and drill down. It is computed by
looking up where a community's entities land at the next level -- and checked,
because if a community's members land in two different parents the hierarchy
is not a hierarchy and a silent ``[0]`` would hide it.

**Rank.** Global search cannot afford to embed and score every community
summary on every query once there are thousands. Rank is a cheap, query-
independent prior on how much a community is worth looking at, and it is
computed from structure alone: size, internal edge weight, and the number of
distinct documents the community draws on. Document spread is in there
deliberately -- a community assembled from eleven sources is describing
something real about the corpus, while one assembled from a single article is
usually describing that article.

**Trivial-community suppression.** Below ``min_community_size`` a community is
a node or two and its summary would restate the entity description. These are
kept in the graph (they are real, and an entity must belong somewhere) but are
not summarised and not offered to global search.
"""

from __future__ import annotations

import math
from collections import defaultdict

from kgrag.graph.leiden import LeidenResult, WeightedGraph, leiden
from kgrag.models import Community, Entity, Relation, stable_id
from kgrag.settings import CommunitySettings
from kgrag.telemetry import COMMUNITIES, MODULARITY


def build_weighted_graph(
    entities: list[Entity], relations: list[Relation]
) -> tuple[WeightedGraph, list[str], dict[str, int]]:
    """Project the knowledge graph onto the integer graph Leiden consumes.

    Two decisions are folded in here and both change the communities that come
    out:

    *Edges are undirected and their weights are summed.* Community structure is
    about association, not about who supplies whom; keeping direction would
    split a supplier and its customer into different communities whenever the
    trade is one-way, which is always.

    *Weight is relation support -- the number of distinct chunks asserting the
    relation -- not a constant 1.* A relation corroborated by six articles
    should hold a community together more firmly than one stated once in
    passing, and with unit weights it does not.
    """
    index = {
        entity.entity_id: i for i, entity in enumerate(sorted(entities, key=lambda e: e.entity_id))
    }
    order = sorted(index, key=lambda eid: index[eid])
    edges: list[tuple[int, int, float]] = []
    for relation in relations:
        left = index.get(relation.subject_id)
        right = index.get(relation.object_id)
        if left is None or right is None or left == right:
            continue
        edges.append((left, right, float(max(relation.support, 1))))
    return WeightedGraph.from_edges(len(index), edges), order, index


def detect_communities(
    entities: list[Entity], relations: list[Relation], settings: CommunitySettings
) -> tuple[LeidenResult, list[str]]:
    graph, order, _ = build_weighted_graph(entities, relations)
    result = leiden(
        graph,
        resolution=settings.resolution,
        seed=settings.seed,
        max_levels=settings.levels,
        max_iterations=settings.max_iterations,
        randomness=settings.randomness,
    )
    for level, value in enumerate(result.modularities):
        MODULARITY.labels(level=str(level)).set(value)
    return result, order


def assemble_hierarchy(
    result: LeidenResult,
    order: list[str],
    entities: list[Entity],
    relations: list[Relation],
) -> list[Community]:
    by_id = {e.entity_id: e for e in entities}
    relations_by_entity: dict[str, list[Relation]] = defaultdict(list)
    for relation in relations:
        relations_by_entity[relation.subject_id].append(relation)
        relations_by_entity[relation.object_id].append(relation)

    per_level: list[dict[int, Community]] = []
    for level in range(result.depth):
        membership = result.levels[level]
        groups: dict[int, list[str]] = defaultdict(list)
        for node, label in enumerate(membership):
            groups[label].append(order[node])

        level_communities: dict[int, Community] = {}
        for label, members in sorted(groups.items()):
            entity_ids = sorted(members)
            community = Community(
                community_id=stable_id("k", str(level), *entity_ids),
                level=level,
                entity_ids=entity_ids,
                rank=_rank(entity_ids, by_id, relations_by_entity),
                title=_provisional_title(entity_ids, by_id),
            )
            level_communities[label] = community
        per_level.append(level_communities)
        COMMUNITIES.labels(level=str(level)).set(len(level_communities))

    # Parent links, derived from where each community's entities land one level up.
    for level in range(result.depth - 1):
        upper = result.levels[level + 1]
        node_of = {entity_id: i for i, entity_id in enumerate(order)}
        for community in per_level[level].values():
            parent_labels = {upper[node_of[eid]] for eid in community.entity_ids}
            if len(parent_labels) != 1:
                # Levels that do not nest mean the projection is wrong, and
                # every "drill down from the parent" path would silently
                # return the wrong entities. Fail loudly at build time.
                raise ValueError(
                    f"community {community.community_id} at level {level} spans "
                    f"{len(parent_labels)} communities at level {level + 1}; the "
                    "hierarchy does not nest"
                )
            parent = per_level[level + 1][parent_labels.pop()]
            community.parent_id = parent.community_id
            parent.child_ids.append(community.community_id)

    out: list[Community] = []
    for level_communities in per_level:
        for community in level_communities.values():
            community.child_ids = sorted(community.child_ids)
            out.append(community)
    return out


def _rank(
    entity_ids: list[str],
    by_id: dict[str, Entity],
    relations_by_entity: dict[str, list[Relation]],
) -> float:
    """A structural prior on how informative a community is.

    Log-scaled in every term. Without it, one community with 400 entities
    dominates the ranking so completely that a global query never looks at
    anything else, which is the opposite of what community-based global search
    is for.
    """
    inside = set(entity_ids)
    internal_support = 0
    documents: set[str] = set()
    for entity_id in entity_ids:
        entity = by_id.get(entity_id)
        if entity is not None:
            documents.update(entity.doc_ids)
        for relation in relations_by_entity.get(entity_id, ()):
            if relation.subject_id in inside and relation.object_id in inside:
                internal_support += relation.support
    return round(
        math.log1p(len(entity_ids))
        + 0.6 * math.log1p(internal_support / 2)
        + 0.8 * math.log1p(len(documents)),
        4,
    )


def _provisional_title(entity_ids: list[str], by_id: dict[str, Entity]) -> str:
    """A title available before any summary has been generated.

    The three highest-support entities. Used in logs, in the CLI and as the
    fallback when summarisation is unavailable, so that a community is never
    displayed as a bare hash.
    """
    named = [by_id[eid] for eid in entity_ids if eid in by_id]
    top = sorted(named, key=lambda e: (-e.support, e.name))[:3]
    return ", ".join(e.name for e in top) if top else "(empty community)"
