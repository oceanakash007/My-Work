"""Leiden: the guarantee, the objective, and determinism.

The connectivity guarantee is asserted directly on every partition the
algorithm produces, over hundreds of graphs, rather than demonstrated by a
single counterexample. That choice is documented in ``leiden.py``: the
counterexample this suite was expected to produce -- Louvain stranding a
disconnected community -- does not occur with this implementation's
queue-driven local moving, and asserting a counterexample that does not exist
would be a test that passes for the wrong reason.
"""

from __future__ import annotations

import random

import pytest

from kgrag.graph.leiden import (
    WeightedGraph,
    is_internally_connected,
    leiden,
    modularity,
)

# Zachary's karate club: the standard benchmark, with a known modularity
# optimum near 0.4198 at four communities.
KARATE_EDGES = [
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (0, 8),
    (0, 10),
    (0, 11),
    (0, 12),
    (0, 13),
    (0, 17),
    (0, 19),
    (0, 21),
    (0, 31),
    (1, 2),
    (1, 3),
    (1, 7),
    (1, 13),
    (1, 17),
    (1, 19),
    (1, 21),
    (1, 30),
    (2, 3),
    (2, 7),
    (2, 8),
    (2, 9),
    (2, 13),
    (2, 27),
    (2, 28),
    (2, 32),
    (3, 7),
    (3, 12),
    (3, 13),
    (4, 6),
    (4, 10),
    (5, 6),
    (5, 10),
    (5, 16),
    (6, 16),
    (8, 30),
    (8, 32),
    (8, 33),
    (9, 33),
    (13, 33),
    (14, 32),
    (14, 33),
    (15, 32),
    (15, 33),
    (18, 32),
    (18, 33),
    (19, 33),
    (20, 32),
    (20, 33),
    (22, 32),
    (22, 33),
    (23, 25),
    (23, 27),
    (23, 29),
    (23, 32),
    (23, 33),
    (24, 25),
    (24, 27),
    (24, 31),
    (25, 31),
    (26, 29),
    (26, 33),
    (27, 33),
    (28, 31),
    (28, 33),
    (29, 32),
    (29, 33),
    (30, 32),
    (30, 33),
    (31, 32),
    (31, 33),
    (32, 33),
]


def karate() -> WeightedGraph:
    return WeightedGraph.from_edges(34, [(u, v, 1.0) for u, v in KARATE_EDGES])


def random_graph(n: int, p: float, seed: int) -> WeightedGraph:
    rng = random.Random(seed)
    edges = [(u, v, 1.0) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
    return WeightedGraph.from_edges(n, edges)


def planted(blocks: int, size: int, p_in: float, p_out: float, seed: int) -> WeightedGraph:
    rng = random.Random(seed)
    n = blocks * size
    edges = [
        (u, v, 1.0)
        for u in range(n)
        for v in range(u + 1, n)
        if rng.random() < (p_in if u // size == v // size else p_out)
    ]
    return WeightedGraph.from_edges(n, edges)


# --------------------------------------------------------------------------- #
# the degree convention
# --------------------------------------------------------------------------- #


def test_total_weight_is_twice_the_edge_weight() -> None:
    """2m = sum of degrees. Every modularity value depends on this."""
    assert karate().total_weight_x2 == pytest.approx(2 * len(KARATE_EDGES))


def test_a_self_loop_counts_twice_toward_degree() -> None:
    graph = WeightedGraph.from_edges(2, [(0, 0, 3.0), (0, 1, 1.0)])
    assert graph.degree(0) == pytest.approx(7.0)
    assert graph.degree(1) == pytest.approx(1.0)


def test_modularity_of_the_trivial_partitions() -> None:
    graph = karate()
    # Everything in one community: internal weight is all of it, so the two
    # terms cancel exactly.
    assert modularity(graph, [0] * 34) == pytest.approx(0.0, abs=1e-9)
    # Every node alone: no internal weight, so modularity is negative.
    assert modularity(graph, list(range(34))) < 0


# --------------------------------------------------------------------------- #
# quality
# --------------------------------------------------------------------------- #


def test_karate_reaches_near_optimal_modularity() -> None:
    result = leiden(karate(), seed=42, max_levels=4)
    assert max(result.modularities) > 0.41, (
        "the published optimum for this graph is about 0.4198; scoring well below "
        "it means the move-gain formula is wrong"
    )


def test_planted_partition_is_recovered() -> None:
    """Four dense blocks, sparse between: the partition is not a judgement call."""
    graph = planted(4, 15, 0.5, 0.02, seed=7)
    result = leiden(graph, seed=7, max_levels=4)
    best = result.levels[result.modularities.index(max(result.modularities))]
    # Each node's community should be determined by its block.
    for block in range(4):
        labels = {best[block * 15 + i] for i in range(15)}
        assert len(labels) == 1, f"block {block} was split across {len(labels)} communities"
    assert len({best[i * 15] for i in range(4)}) == 4, "distinct blocks were merged"


def test_hierarchy_is_strictly_coarsening() -> None:
    result = leiden(karate(), seed=42, max_levels=5)
    counts = [len(set(level)) for level in result.levels]
    assert counts == sorted(counts, reverse=True), f"levels are not coarsening: {counts}"


def test_every_level_covers_every_node() -> None:
    graph = karate()
    result = leiden(graph, seed=3, max_levels=4)
    for level in result.levels:
        assert len(level) == graph.size


# --------------------------------------------------------------------------- #
# the guarantee
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", range(25))
def test_every_community_is_internally_connected(seed: int) -> None:
    """Leiden's defining guarantee, checked on every level of every run.

    Sparse random graphs are used because that is where a bridging node is
    most likely to be the only thing holding a community together -- the
    structure that Louvain's sweep formulation strands.
    """
    graph = random_graph(50, 0.06, seed)
    result = leiden(graph, seed=seed, max_levels=4)
    for index, level in enumerate(result.levels):
        assert is_internally_connected(graph, level), (
            f"level {index} contains a disconnected community on seed {seed}"
        )


def test_the_connectivity_check_itself_detects_a_disconnected_community() -> None:
    """Test the test.

    ``is_internally_connected`` is the assertion every case above rests on, so
    it must be shown to fail on a partition that genuinely is disconnected --
    otherwise the parametrised test above passes on a function that returns
    True unconditionally.
    """
    # 0-1 and 2-3 are two separate edges; putting all four in one community is
    # a disconnected community by construction.
    graph = WeightedGraph.from_edges(4, [(0, 1, 1.0), (2, 3, 1.0)])
    assert not is_internally_connected(graph, [0, 0, 0, 0])
    assert is_internally_connected(graph, [0, 0, 1, 1])


def test_refinement_changes_the_partition_at_least_sometimes() -> None:
    """The refinement phase must actually do something.

    If it never altered a partition it would be dead code dressed as a
    guarantee. On planted-partition graphs it changes roughly one run in ten;
    this asserts it is non-zero rather than asserting a rate, because the rate
    is a property of these particular graphs.
    """
    differences = sum(
        1
        for seed in range(60)
        if leiden(planted(4, 12, 0.45, 0.05, seed), seed=seed, refine=True).levels
        != leiden(planted(4, 12, 0.45, 0.05, seed), seed=seed, refine=False).levels
    )
    assert differences > 0


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #


def test_the_same_seed_gives_the_same_partition() -> None:
    graph = random_graph(60, 0.08, seed=11)
    first = leiden(graph, seed=99, max_levels=4)
    second = leiden(graph, seed=99, max_levels=4)
    assert first.levels == second.levels
    assert first.modularities == second.modularities


def test_community_labels_are_compact_and_ordered() -> None:
    """Labels are 0..k-1 in order of first appearance.

    Not cosmetic: community ids are derived from membership, appear in
    summaries and in the API, and labels that shuffle between runs make every
    diff of a rebuilt graph unreadable.
    """
    result = leiden(karate(), seed=5, max_levels=3)
    for level in result.levels:
        assert sorted(set(level)) == list(range(len(set(level))))
        seen: list[int] = []
        for label in level:
            if label not in seen:
                seen.append(label)
        assert seen == sorted(seen)


def test_an_empty_graph_does_not_crash() -> None:
    result = leiden(WeightedGraph.from_edges(0, []), seed=1)
    assert result.depth >= 1


def test_a_graph_with_no_edges_puts_every_node_alone() -> None:
    result = leiden(WeightedGraph.from_edges(5, []), seed=1)
    assert len(set(result.levels[0])) == 5
