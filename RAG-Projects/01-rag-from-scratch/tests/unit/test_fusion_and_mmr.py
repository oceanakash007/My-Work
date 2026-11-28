"""RRF and MMR: the properties the module docstrings claim."""

from __future__ import annotations

import numpy as np
import pytest

from ragscratch.retrieval.fusion import reciprocal_rank_fusion, rrf_upper_bound
from ragscratch.retrieval.mmr import maximal_marginal_relevance, redundancy_report

# --------------------------------------------------------------------------- #
# Reciprocal Rank Fusion
# --------------------------------------------------------------------------- #


def test_rrf_score_matches_the_formula() -> None:
    fused = reciprocal_rank_fusion({"a": [("x", 9.0), ("y", 1.0)]}, k=60)
    by_id = {f.chunk_id: f.score for f in fused}
    assert by_id["x"] == pytest.approx(1 / 61)
    assert by_id["y"] == pytest.approx(1 / 62)


def test_rrf_ignores_raw_score_magnitude() -> None:
    """The whole point: BM25's 40.0 and cosine's 0.8 must not be compared."""
    small = reciprocal_rank_fusion({"a": [("x", 0.001), ("y", 0.0005)]})
    large = reciprocal_rank_fusion({"a": [("x", 4000.0), ("y", 2000.0)]})
    assert [f.chunk_id for f in small] == [f.chunk_id for f in large]
    assert small[0].score == pytest.approx(large[0].score)


def test_rrf_rewards_agreement_over_a_single_first_place() -> None:
    """A document ranked 3rd by both retrievers beats one ranked 1st by one and
    missing from the other. This is the core behaviour hybrid search buys."""
    fused = reciprocal_rank_fusion(
        {
            "dense": [("solo", 1.0), ("pad1", 0.9), ("both", 0.8)],
            "lexical": [("pad2", 5.0), ("pad3", 4.0), ("both", 3.0)],
        },
        k=60,
    )
    ranking = [f.chunk_id for f in fused]
    assert ranking[0] == "both"
    assert ranking.index("both") < ranking.index("solo")


def test_k_sets_how_deep_agreement_still_wins() -> None:
    """Agreement at rank r beats a lone rank-1 exactly when k > r - 2.

    With `both` at rank 5 the crossover is k = 3, so k=1 must favour the lone
    first place and k=60 must favour the agreeing pair.
    """
    lists = {
        "dense": [("solo", 1.0), ("p1", 0.9), ("p2", 0.8), ("p3", 0.7), ("both", 0.6)],
        "lexical": [("p4", 5.0), ("p5", 4.0), ("p6", 3.0), ("p7", 2.0), ("both", 1.0)],
    }

    def score_of(k: int, chunk_id: str) -> float:
        return next(f.score for f in reciprocal_rank_fusion(lists, k=k) if f.chunk_id == chunk_id)

    # Compare the two documents directly: at k=1 the lone first place wins, at
    # k=60 the pair that both retrievers found at rank 5 wins.
    assert score_of(1, "solo") > score_of(1, "both")
    assert score_of(60, "both") > score_of(60, "solo")


def test_large_k_flattens_toward_a_vote_count() -> None:
    lists = {
        "dense": [("a", 1.0), ("b", 0.9)],
        "lexical": [("b", 5.0), ("a", 4.0)],
    }
    fused = reciprocal_rank_fusion(lists, k=100_000)
    scores = [f.score for f in fused]
    assert scores[0] == pytest.approx(scores[1], rel=1e-3)


def test_rrf_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion({"a": [("x", 1.0)]}, k=0)


def test_rrf_deduplicates_within_one_list() -> None:
    """A retriever emitting the same id twice must not double-vote."""
    fused = reciprocal_rank_fusion({"a": [("x", 1.0), ("x", 0.5), ("y", 0.4)]}, k=60)
    by_id = {f.chunk_id: f for f in fused}
    assert by_id["x"].score == pytest.approx(1 / 61)
    assert by_id["y"].ranks["a"] == 2


def test_rrf_weights_shift_the_ranking() -> None:
    lists = {"dense": [("d", 1.0)], "lexical": [("l", 1.0)]}
    assert reciprocal_rank_fusion(lists, weights={"lexical": 2.0})[0].chunk_id == "l"
    assert reciprocal_rank_fusion(lists, weights={"dense": 2.0})[0].chunk_id == "d"


def test_rrf_is_deterministic_under_ties() -> None:
    lists = {"a": [("x", 1.0)], "b": [("y", 1.0)]}
    first = [f.chunk_id for f in reciprocal_rank_fusion(lists)]
    for _ in range(5):
        assert [f.chunk_id for f in reciprocal_rank_fusion(lists)] == first


def test_rrf_records_provenance() -> None:
    fused = reciprocal_rank_fusion({"dense": [("x", 0.7)], "lexical": [("x", 12.0)]})
    result = fused[0]
    assert result.ranks == {"dense": 1, "lexical": 1}
    assert result.raw_scores == {"dense": 0.7, "lexical": 12.0}
    assert result.retriever_count == 2


def test_rrf_upper_bound() -> None:
    assert rrf_upper_bound(2, 60) == pytest.approx(2 / 61)


def test_rrf_handles_empty_input() -> None:
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": []}) == []


# --------------------------------------------------------------------------- #
# Maximal Marginal Relevance
# --------------------------------------------------------------------------- #


def _unit(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def test_mmr_drops_a_near_duplicate_for_a_fresh_chunk() -> None:
    query = _unit([[1.0, 0.0]])[0]
    # 0 and 1 are near-identical and both very relevant; 2 is different.
    vectors = _unit([[1.0, 0.02], [1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([0.99, 0.98, 0.40], dtype=np.float32)

    selected = maximal_marginal_relevance(query, vectors, relevance, lambda_mult=0.5, top_k=2)
    assert selected[0] == 0
    assert selected[1] == 2, "the near-duplicate should lose to the diverse chunk"


def test_mmr_lambda_one_is_pure_relevance() -> None:
    query = _unit([[1.0, 0.0]])[0]
    vectors = _unit([[1.0, 0.02], [1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([0.99, 0.98, 0.40], dtype=np.float32)
    selected = maximal_marginal_relevance(query, vectors, relevance, lambda_mult=1.0, top_k=3)
    assert selected == [0, 1, 2]


def test_mmr_lambda_zero_is_pure_diversity() -> None:
    query = _unit([[1.0, 0.0]])[0]
    vectors = _unit([[1.0, 0.02], [1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([0.99, 0.98, 0.40], dtype=np.float32)
    selected = maximal_marginal_relevance(query, vectors, relevance, lambda_mult=0.0, top_k=2)
    assert selected[1] == 2


def test_mmr_falls_back_to_cosine_when_no_relevance_given() -> None:
    query = _unit([[1.0, 0.0]])[0]
    vectors = _unit([[0.1, 1.0], [1.0, 0.0]])
    assert maximal_marginal_relevance(query, vectors, None, lambda_mult=1.0, top_k=1) == [1]


def test_mmr_handles_constant_relevance_without_dividing_by_zero() -> None:
    query = _unit([[1.0, 0.0]])[0]
    vectors = _unit([[1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([0.5, 0.5], dtype=np.float32)
    assert len(maximal_marginal_relevance(query, vectors, relevance, top_k=2)) == 2


def test_mmr_rejects_bad_lambda() -> None:
    with pytest.raises(ValueError, match="lambda_mult"):
        maximal_marginal_relevance(np.zeros(2), np.zeros((2, 2)), lambda_mult=1.5)


def test_mmr_rejects_mismatched_relevance_length() -> None:
    with pytest.raises(ValueError, match="one entry per candidate"):
        maximal_marginal_relevance(np.zeros(2), np.zeros((3, 2)), np.zeros(2))


def test_mmr_handles_empty_and_short_candidate_sets() -> None:
    assert maximal_marginal_relevance(np.zeros(2), np.zeros((0, 2))) == []
    assert maximal_marginal_relevance(np.zeros(2), _unit([[1.0, 0.0]]), top_k=5) == [0]


def test_redundancy_report_flags_duplicates() -> None:
    vectors = _unit([[1.0, 0.0], [1.0, 0.001], [0.0, 1.0]])
    assert redundancy_report(vectors, [0, 1])["max_pairwise"] > 0.99
    assert redundancy_report(vectors, [0, 2])["max_pairwise"] < 0.1
    assert redundancy_report(vectors, [0])["max_pairwise"] == 0.0
