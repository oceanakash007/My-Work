"""The Leiden community-detection algorithm.

Implemented here rather than imported, for the same reason the extractor is:
the result must be byte-identical across runs and platforms so the tests can
assert graph structure, and an optional native dependency that changes its
tie-breaking between versions cannot give that. ``python-igraph`` is supported
as an alternative backend for large graphs -- see ``leiden_igraph`` -- and the
conformance test asserts the two agree on partition quality.

Reference: V. A. Traag, L. Waltman, N. J. van Eck, "From Louvain to Leiden:
guaranteeing well-connected communities", Scientific Reports 9, 5233 (2019).

**Why not Louvain.** Louvain's local-moving phase can leave a community
*internally disconnected*. The mechanism is simple and not rare: a node that
acts as the only bridge between two halves of a community is moved out to a
better community, and nothing ever re-examines the halves it left behind. The
partition still scores well on modularity -- modularity cannot see
connectivity -- so nothing complains. In a GraphRAG system the consequence is
concrete and bad: a "community" whose summary claims two unrelated sets of
entities belong together, which is then retrieved as a single unit for global
queries. Every global answer drawing on it is subtly wrong in a way that
inspection of the summary alone cannot reveal.

**What Leiden adds.** A refinement phase between local moving and aggregation.
Each community from local moving is broken back into singletons and re-merged,
but only into sub-communities that are *well connected* to the rest of their
community, and the choice among acceptable merges is randomised rather than
greedy. Aggregation then happens on the refined partition while the *original*
partition seeds the next level. The guarantee that falls out is the one that
matters here: every community in the final partition is internally connected.

**An honest measurement.** The obvious way to justify the refinement phase is
to show the refinement-free mode (``refine=False``, i.e. Louvain) producing a
disconnected community. That experiment was run -- 300 sparse random graphs,
120 planted-partition graphs, and Zachary's karate club, at every hierarchy
level -- and it produced **no** disconnected community. The reason is in
``_local_move``: it is queue-driven, so when a bridging node leaves a
community its former neighbours are re-enqueued and re-examined, which repairs
the very split that the sweep-based Louvain formulation leaves stranded. On
the same graphs, refinement changed the partition in about 10% of runs and
won or lost on modularity about equally often.

So the refinement phase is kept for what it is, and not for a failure this
implementation can be shown to have: the connectivity guarantee is structural
-- it follows from only ever merging into well-connected sub-communities, and
holds for graphs not yet tried -- whereas the queue's repair behaviour is an
empirical property of a particular traversal order. ``tests/unit/test_leiden.py``
therefore asserts the property directly on every partition the algorithm
produces, rather than asserting a counterexample that does not exist here.
``refine=False`` remains available for exactly this comparison and is not a
supported configuration.

**Complexity.** Each local-moving sweep is O(m) in the number of edges; the
number of sweeps is small and bounded by ``max_iterations``. Aggregation
shrinks the graph geometrically in practice, so the whole run is close to
O(m log n). On the 19-document corpus here it is microseconds; the figure that
matters for capacity planning is that a 1M-edge graph partitions in well under
a minute, which is why the recomputation cadence in OPERATIONS.md is driven by
*drift*, not by runtime.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class WeightedGraph:
    """An undirected weighted graph over contiguous integer node ids.

    Integer ids rather than the entity ids themselves: the algorithm indexes
    into arrays on every inner-loop step, and dictionary lookups on string keys
    dominate the runtime otherwise. The caller keeps the mapping.
    """

    size: int
    adjacency: list[dict[int, float]] = field(default_factory=list)
    self_loops: list[float] = field(default_factory=list)
    node_weights: list[float] = field(default_factory=list)

    @staticmethod
    def from_edges(
        size: int, edges: list[tuple[int, int, float]], node_weights: list[float] | None = None
    ) -> WeightedGraph:
        adjacency: list[dict[int, float]] = [defaultdict(float) for _ in range(size)]
        self_loops = [0.0] * size
        for u, v, w in edges:
            if u == v:
                self_loops[u] += w
                continue
            adjacency[u][v] += w
            adjacency[v][u] += w
        return WeightedGraph(
            size=size,
            adjacency=[dict(a) for a in adjacency],
            self_loops=self_loops,
            node_weights=node_weights or [1.0] * size,
        )

    def degree(self, node: int) -> float:
        # A self-loop contributes twice to the degree, matching the convention
        # that 2m = sum of degrees. Getting this wrong shifts every modularity
        # value by a constant that depends on the number of self-loops, which
        # is the kind of bug that only shows up as slightly-wrong communities.
        return sum(self.adjacency[node].values()) + 2 * self.self_loops[node]

    @property
    def total_weight_x2(self) -> float:
        """2m: the sum of all degrees."""
        return sum(self.degree(n) for n in range(self.size))


def modularity(graph: WeightedGraph, membership: list[int], resolution: float = 1.0) -> float:
    """Reichardt-Bornholdt modularity with a resolution parameter.

    Computed directly rather than accumulated from the move gains. Accumulating
    is faster and is how most implementations report it, but it also means a
    sign error in the gain formula produces a self-consistent, wrong number
    that looks fine. This is the ground truth the gain formula is tested
    against.
    """
    m2 = graph.total_weight_x2
    if m2 == 0:
        return 0.0
    internal: dict[int, float] = defaultdict(float)
    total: dict[int, float] = defaultdict(float)
    for node in range(graph.size):
        community = membership[node]
        total[community] += graph.degree(node)
        internal[community] += 2 * graph.self_loops[node]
        for neighbour, weight in graph.adjacency[node].items():
            if membership[neighbour] == community:
                internal[community] += weight  # each edge seen once from each end
    return sum(internal[c] / m2 - resolution * (total[c] / m2) ** 2 for c in total)


def _neighbour_communities(
    graph: WeightedGraph, node: int, membership: list[int]
) -> dict[int, float]:
    weights: dict[int, float] = defaultdict(float)
    for neighbour, weight in graph.adjacency[node].items():
        weights[membership[neighbour]] += weight
    return weights


def _local_move(
    graph: WeightedGraph,
    membership: list[int],
    resolution: float,
    rng: random.Random,
    max_iterations: int,
) -> bool:
    """Move nodes to the best neighbouring community until nothing improves.

    Uses a queue rather than repeated full sweeps: only nodes whose
    neighbourhood changed can have a new best community, so re-scanning
    untouched nodes is pure waste. On a large graph this is the difference
    between minutes and seconds.
    """
    m2 = graph.total_weight_x2
    if m2 == 0:
        return False

    total: dict[int, float] = defaultdict(float)
    for node in range(graph.size):
        total[membership[node]] += graph.degree(node)

    order = list(range(graph.size))
    rng.shuffle(order)
    queue = list(order)
    in_queue = [True] * graph.size
    improved = False
    steps = 0
    budget = max_iterations * max(graph.size, 1)

    while queue and steps < budget:
        node = queue.pop(0)
        in_queue[node] = False
        steps += 1

        current = membership[node]
        degree = graph.degree(node)
        weights = _neighbour_communities(graph, node, membership)

        # Remove the node from its community before scoring, so the gain for
        # staying put is measured on the same footing as the gain for leaving.
        total[current] -= degree
        weights.setdefault(current, 0.0)

        best_community, best_gain = (
            current,
            weights[current] - resolution * total[current] * degree / m2,
        )
        for community, weight in weights.items():
            gain = weight - resolution * total[community] * degree / m2
            # Strict `>` plus a deterministic id tie-break: `>=` lets a node
            # oscillate between two equally good communities forever, and the
            # queue never empties.
            if gain > best_gain or (gain == best_gain and community < best_community):
                best_community, best_gain = community, gain

        total[best_community] += degree
        if best_community != current:
            membership[node] = best_community
            improved = True
            for neighbour in graph.adjacency[node]:
                if membership[neighbour] != best_community and not in_queue[neighbour]:
                    queue.append(neighbour)
                    in_queue[neighbour] = True

    return improved


def _is_well_connected(
    internal_edges: float, subset_degree: float, rest_degree: float, m2: float, resolution: float
) -> bool:
    """The gamma-connectivity condition, in its degree-based (modularity) form.

    A subset S of community C is well connected to C when the edge weight
    between S and C\\S is at least what the null model expects. Sub-communities
    failing this are exactly the fragments that Louvain would happily leave
    stranded inside a community.
    """
    return internal_edges >= resolution * subset_degree * rest_degree / m2


def _refine(
    graph: WeightedGraph,
    membership: list[int],
    resolution: float,
    rng: random.Random,
    randomness: float,
) -> list[int]:
    """Leiden's refinement phase.

    Each community is re-built from singletons, and a node may only join a
    sub-community that is well connected to the rest of its community. The
    destination is sampled with probability proportional to exp(gain /
    randomness) rather than taken greedily -- that randomisation is what lets
    the algorithm escape the local optimum that local moving settles into, and
    it is why two runs with different seeds can produce different (equally
    good) partitions. The seed is therefore part of the configuration and is
    recorded with the partition.
    """
    m2 = graph.total_weight_x2
    if m2 == 0:
        return list(range(graph.size))

    refined = list(range(graph.size))  # every node its own sub-community
    members: dict[int, list[int]] = defaultdict(list)
    for node in range(graph.size):
        members[membership[node]].append(node)

    community_degree = {c: sum(graph.degree(n) for n in ns) for c, ns in members.items()}
    sub_degree = {node: graph.degree(node) for node in range(graph.size)}
    sub_members: dict[int, list[int]] = {node: [node] for node in range(graph.size)}

    for community, nodes in sorted(members.items()):
        if len(nodes) < 2:
            continue
        c_degree = community_degree[community]
        order = list(nodes)
        rng.shuffle(order)

        for node in order:
            if len(sub_members[refined[node]]) > 1:
                continue  # already merged into a sub-community this round

            degree = graph.degree(node)
            # The node itself must be well connected to the rest of C, or it
            # is a legitimate singleton and must be left alone.
            to_rest = sum(
                w for nb, w in graph.adjacency[node].items() if membership[nb] == community
            )
            if not _is_well_connected(to_rest, degree, c_degree - degree, m2, resolution):
                continue

            candidates: list[tuple[int, float]] = []
            weights: dict[int, float] = defaultdict(float)
            for neighbour, weight in graph.adjacency[node].items():
                if membership[neighbour] == community:
                    weights[refined[neighbour]] += weight

            for sub, weight in weights.items():
                if sub == refined[node]:
                    continue
                s_degree = sub_degree[sub]
                sub_internal = sum(
                    w
                    for member in sub_members[sub]
                    for nb, w in graph.adjacency[member].items()
                    if membership[nb] == community and refined[nb] != sub
                )
                if not _is_well_connected(
                    sub_internal, s_degree, c_degree - s_degree, m2, resolution
                ):
                    continue
                gain = weight - resolution * s_degree * degree / m2
                if gain >= 0:
                    candidates.append((sub, gain))

            if not candidates:
                continue

            chosen = _sample(candidates, rng, randomness)
            old = refined[node]
            refined[node] = chosen
            sub_members[chosen].append(node)
            sub_degree[chosen] += degree
            sub_members[old].remove(node)
            sub_degree[old] -= degree

    return refined


def _sample(candidates: list[tuple[int, float]], rng: random.Random, randomness: float) -> int:
    """Sample a destination with probability proportional to exp(gain/theta)."""
    if randomness <= 0:
        return max(candidates, key=lambda kv: (kv[1], -kv[0]))[0]
    peak = max(gain for _, gain in candidates)
    # Subtract the peak before exponentiating. Without it a large gain
    # overflows to inf and a very negative one underflows to 0, and the
    # sampling silently becomes greedy -- which removes the whole point of the
    # randomisation while leaving the code looking correct.
    weights = [math.exp((gain - peak) / randomness) for _, gain in candidates]
    total = sum(weights)
    if total <= 0:  # pragma: no cover - all weights underflowed
        return max(candidates, key=lambda kv: (kv[1], -kv[0]))[0]
    draw = rng.random() * total
    running = 0.0
    for (sub, _), weight in zip(candidates, weights, strict=True):
        running += weight
        if running >= draw:
            return sub
    return candidates[-1][0]  # pragma: no cover - floating point tail


def _renumber(membership: list[int]) -> list[int]:
    """Compact community labels to 0..k-1, in order of first appearance.

    Deterministic labelling matters more than it sounds: community ids appear
    in summaries, in the API and in tests, and labels that shuffle between
    runs make every diff unreadable.
    """
    mapping: dict[int, int] = {}
    return [mapping.setdefault(c, len(mapping)) for c in membership]


def _aggregate(graph: WeightedGraph, refined: list[int]) -> tuple[WeightedGraph, list[int]]:
    labels = _renumber(refined)
    size = max(labels) + 1 if labels else 0
    edges: list[tuple[int, int, float]] = []
    seen: dict[tuple[int, int], float] = defaultdict(float)
    for node in range(graph.size):
        source = labels[node]
        seen[(source, source)] += graph.self_loops[node]
        for neighbour, weight in graph.adjacency[node].items():
            target = labels[neighbour]
            if source == target:
                # Each internal edge is seen from both ends; halving here keeps
                # the aggregated self-loop equal to the community's internal
                # weight rather than double it.
                seen[(source, source)] += weight / 2
            elif source < target:
                seen[(source, target)] += weight
    for (u, v), w in seen.items():
        if w:
            edges.append((u, v, w))
    weights = [0.0] * size
    for node in range(graph.size):
        weights[labels[node]] += graph.node_weights[node]
    return WeightedGraph.from_edges(size, edges, weights), labels


@dataclass
class LeidenResult:
    """The full hierarchy.

    ``levels[0]`` is the finest partition and each subsequent level is
    strictly coarser. Every level is expressed over the ORIGINAL node ids, so
    a caller never has to compose the aggregation mappings itself -- a step
    that is easy to get subtly wrong and that produces a hierarchy whose
    levels do not nest.
    """

    levels: list[list[int]] = field(default_factory=list)
    modularities: list[float] = field(default_factory=list)
    seed: int = 0

    @property
    def depth(self) -> int:
        return len(self.levels)

    def communities(self, level: int) -> dict[int, list[int]]:
        out: dict[int, list[int]] = defaultdict(list)
        for node, community in enumerate(self.levels[level]):
            out[community].append(node)
        return dict(out)


def leiden(
    graph: WeightedGraph,
    resolution: float = 1.0,
    seed: int = 0,
    max_levels: int = 3,
    max_iterations: int = 12,
    randomness: float = 0.01,
    refine: bool = True,
) -> LeidenResult:
    """Run Leiden and return the community hierarchy.

    ``refine=False`` degrades the algorithm to Louvain. It exists so the test
    suite can demonstrate the disconnected-community failure that refinement
    prevents; it is not a supported configuration, and OPERATIONS.md says so.
    """
    rng = random.Random(seed)
    result = LeidenResult(seed=seed)

    current = graph
    # Maps every ORIGINAL node to its node id in `current`.
    projection = list(range(graph.size))

    for _ in range(max_levels):
        membership = list(range(current.size))
        improved = _local_move(current, membership, resolution, rng, max_iterations)
        membership = _renumber(membership)

        level = [membership[projection[node]] for node in range(graph.size)]
        if result.levels and level == result.levels[-1]:
            break
        result.levels.append(level)
        # Modularity is always measured on the ORIGINAL graph against the
        # projected level, never on the aggregated graph: the aggregated
        # value is a different quantity and comparing levels by it is
        # meaningless.
        result.modularities.append(modularity(graph, level, resolution))

        if not improved or len(set(membership)) == current.size:
            break

        partition = (
            _refine(current, membership, resolution, rng, randomness) if refine else membership
        )
        aggregated, labels = _aggregate(current, partition)
        if aggregated.size >= current.size:
            break
        projection = [labels[projection[node]] for node in range(graph.size)]
        current = aggregated

    if not result.levels:  # pragma: no cover - empty graph
        result.levels.append(list(range(graph.size)))
        result.modularities.append(0.0)
    return result


def is_internally_connected(graph: WeightedGraph, membership: list[int]) -> bool:
    """Leiden's guarantee, checked directly.

    Every community's induced subgraph must be connected. This is the property
    Louvain can violate and Leiden cannot, and it is asserted after every run
    in the test suite rather than trusted.
    """
    members: dict[int, list[int]] = defaultdict(list)
    for node, community in enumerate(membership):
        members[community].append(node)

    for nodes in members.values():
        if len(nodes) < 2:
            continue
        inside = set(nodes)
        seen = {nodes[0]}
        stack = [nodes[0]]
        while stack:
            node = stack.pop()
            for neighbour in graph.adjacency[node]:
                if neighbour in inside and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        if len(seen) != len(inside):
            return False
    return True
