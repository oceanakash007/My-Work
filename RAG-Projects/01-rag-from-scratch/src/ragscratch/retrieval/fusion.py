"""Reciprocal Rank Fusion, implemented and derived here rather than imported.

The problem
-----------
BM25 returns scores that are unbounded positive sums of IDF terms -- typically
2 to 40, corpus-dependent, and not comparable between queries. Cosine
similarity returns [-1, 1]. You cannot add them. The obvious fixes are both
bad:

  * min-max normalise each list, then weight-and-sum. This makes the fused
    score depend on the *worst* result in each list, so adding one terrible
    candidate to the tail rewrites the ranking at the top. It is also unstable
    when a list is nearly constant (min ~= max => divide by ~0).

  * z-score normalise. Better, but it assumes roughly Gaussian score
    distributions. BM25 scores are heavily right-skewed, so z-scores
    systematically over-reward the head of the lexical list.

Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009, "Reciprocal
Rank Fusion outperforms Condorcet and individual Rank Learning Methods")
sidesteps all of it by throwing the scores away and using only *rank*:

    RRFscore(d) = SUM over retrievers r of  1 / (k + rank_r(d))

with rank_r(d) the 1-indexed position of d in retriever r's list, and d simply
omitted from a retriever's sum if that retriever did not return it.

Why it works
------------
1. Rank is the only quantity that is meaningfully comparable across retrievers
   with different score semantics. No calibration, no training, no per-corpus
   tuning.

2. The 1/(k+rank) curve is steep at the head and flat in the tail. Moving from
   rank 1 to rank 2 costs a lot; moving from rank 40 to rank 41 costs almost
   nothing. That matches how much rank information actually means at each depth.

3. Agreement compounds. A document ranked 3rd by both retrievers scores
   2/(k+3), beating a document ranked 1st by one retriever and absent from the
   other (1/(k+1)) whenever k > 1. Consensus across independent evidence beats
   a single confident vote -- which is exactly the behaviour you want when one
   retriever's failure mode (dense missing an exact token; lexical missing a
   paraphrase) is uncorrelated with the other's.

Choosing k
----------
k is a damping constant, default 60 in the original paper and here.

    k small   the head dominates: 1/(1+k) vs 1/(2+k) is a large relative gap,
              so "whoever ranked something first wins" and a single retriever's
              mistake at rank 1 is hard to recover from.
    k -> inf  all reciprocals flatten toward 1/k, so the score approaches a
              plain count of how many retrievers returned the document at all.
              Rank order within a list stops mattering.

Concretely, a document at rank r in *both* lists beats a document at rank 1 in
one list alone exactly when 2/(k+r) > 1/(k+1), i.e. when k > r - 2. So at the
default k=60 agreement wins out to rank 62, while at k=1 it only wins out to
rank 3. That is the dial: k is "how deep into the list does agreement still
beat a single confident vote".

k=60 is the paper's default and sits where rank differences in the top ~20
still matter but no single rank-1 placement can outvote agreement. Raise it if
one retriever is noisy at the head; lower it if you trust head precision and
want it to dominate.

Weighted variant
----------------
`weights` multiplies each retriever's contribution. Use it when you have
evidence one retriever is better for your corpus -- e.g. a codebase where exact
identifier matching matters more than paraphrase, so lexical gets 1.5. Default
is uniform, because unequal weights without an eval set to justify them is just
a hunch with extra steps.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class FusedResult:
    chunk_id: str
    score: float
    #: retriever name -> 1-indexed rank in that retriever's list
    ranks: dict[str, int]
    #: retriever name -> that retriever's raw score (kept for debugging only)
    raw_scores: dict[str, float]

    @property
    def retriever_count(self) -> int:
        return len(self.ranks)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[str, float]]],
    k: int = 60,
    weights: dict[str, float] | None = None,
    top_n: int | None = None,
) -> list[FusedResult]:
    """Fuse ranked lists into one.

    Parameters
    ----------
    ranked_lists
        {retriever_name: [(chunk_id, raw_score), ...]} already sorted best-first.
    k
        RRF damping constant. See the module docstring.
    weights
        Optional per-retriever multiplier. Missing entries default to 1.0.
    top_n
        Truncate the fused output.

    Complexity: O(total items) time, O(unique items) space.
    """
    if k < 1:
        raise ValueError("RRF k must be >= 1")

    weights = weights or {}
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    raw: dict[str, dict[str, float]] = defaultdict(dict)

    for retriever, results in ranked_lists.items():
        weight = float(weights.get(retriever, 1.0))
        seen: set[str] = set()
        rank = 0
        for chunk_id, raw_score in results:
            # Guard against a retriever emitting the same id twice: only its
            # best rank should count, otherwise it double-votes.
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            rank += 1
            scores[chunk_id] += weight / (k + rank)
            ranks[chunk_id][retriever] = rank
            raw[chunk_id][retriever] = float(raw_score)

    fused = [
        FusedResult(chunk_id=cid, score=score, ranks=dict(ranks[cid]), raw_scores=dict(raw[cid]))
        for cid, score in scores.items()
    ]
    # Deterministic tie-break: more retrievers agreeing wins, then chunk_id.
    fused.sort(key=lambda r: (-r.score, -r.retriever_count, r.chunk_id))
    return fused[:top_n] if top_n else fused


def rrf_upper_bound(n_retrievers: int, k: int = 60) -> float:
    """Max attainable RRF score: every retriever ranked it first.

    Used to convert the fused score to a 0-1 scale for logging. It is NOT a
    calibrated confidence -- it is a normalisation for dashboards.
    """
    return n_retrievers / (k + 1)
