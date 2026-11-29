"""Maximal Marginal Relevance -- diversification of the final context window.

The problem MMR solves
----------------------
Rank the top 5 chunks by relevance alone and you routinely get five paraphrases
of the same sentence: the boilerplate that appears in every document in the
corpus, the same paragraph duplicated across two versions of a file, or five
consecutive overlapping chunks from one section. All five are genuinely the most
relevant chunks. They also carry, between them, about one chunk's worth of
information -- and they have crowded out the second fact the question needed.

Carbonell & Goldstein (SIGIR 1998, "The Use of MMR, Diversity-Based Reranking
for Reordering Documents and Producing Summaries") formalise the fix as a
greedy selection:

    MMR = argmax over d in R\\S of
            [ lambda * Sim1(d, q) - (1 - lambda) * max over dj in S of Sim2(d, dj) ]

Pick, at each step, the candidate that maximises relevance to the query *minus*
its greatest similarity to anything already picked. The `max` (not mean) is the
important detail: a candidate that duplicates *any single* selected chunk is
penalised in full, even if it is unlike all the others.

lambda
------
    1.0   pure relevance; MMR is a no-op and you get the redundancy back.
    0.0   pure diversity; the query is ignored after the first pick and you get
          a maximally spread-out, largely irrelevant set.
    0.5   default. Equal weight -- a candidate must be about as much *more*
          relevant as it is redundant to displace a fresher one.
    0.7   a good setting for narrow factual QA where redundancy is less harmful
          than missing the single best chunk.
    0.3   for "summarise everything about X" queries that want breadth.

Greedy is not optimal -- the true objective is NP-hard, being a facility-location
style submodular maximisation. But the objective *is* monotone submodular, so
the greedy algorithm carries the standard (1 - 1/e) ~= 0.63 approximation
guarantee, and at k <= 20 the difference from optimal is not measurable against
retrieval noise anyway.

Complexity: O(k * |candidates| * d) with vectors, or O(k * |candidates|) with
precomputed similarities. At k=5 over 20 candidates this is free.
"""

from __future__ import annotations

import numpy as np


def maximal_marginal_relevance(
    query_vector: np.ndarray,
    candidate_vectors: np.ndarray,
    candidate_relevance: np.ndarray | None = None,
    lambda_mult: float = 0.5,
    top_k: int = 5,
) -> list[int]:
    """Return indices of the selected candidates, in selection order.

    Parameters
    ----------
    query_vector
        (d,) L2-normalised query embedding.
    candidate_vectors
        (n, d) L2-normalised candidate embeddings.
    candidate_relevance
        Optional (n,) relevance scores. When omitted, cosine similarity to the
        query is used. Pass the *fused* score here to diversify the hybrid
        ranking rather than the dense-only ranking -- that is what the pipeline
        in this repo does, and it matters: diversifying on dense similarity
        alone would throw away the lexical retriever's opinion.
    lambda_mult
        The relevance/diversity trade-off. See module docstring.
    top_k
        How many to select.
    """
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be in [0, 1]")

    candidate_vectors = np.asarray(candidate_vectors, dtype=np.float32)
    if candidate_vectors.ndim != 2 or len(candidate_vectors) == 0:
        return []

    n = len(candidate_vectors)
    top_k = min(top_k, n)

    if candidate_relevance is None:
        relevance = candidate_vectors @ np.asarray(query_vector, dtype=np.float32)
    else:
        relevance = np.asarray(candidate_relevance, dtype=np.float32)
        if len(relevance) != n:
            raise ValueError("candidate_relevance must have one entry per candidate")
        # Scale relevance so it is commensurable with the cosine redundancy
        # term, which lives in [-1, 1]. Without this a fused RRF score of ~0.03
        # is swamped by a redundancy term of ~0.9 and MMR degenerates into pure
        # diversity regardless of lambda.
        #
        # Divide by the MAX, not min-max. Min-max normalisation makes every
        # score depend on the worst candidate in the list -- append one terrible
        # candidate and the whole ranking shifts -- which is the same defect
        # that rules min-max out for score fusion (see fusion.py). Dividing by
        # the max is scale-invariant, ignores the tail, and preserves the
        # relative magnitudes that make the lambda trade-off meaningful.
        peak = float(np.abs(relevance).max())
        relevance = (relevance / peak) if peak > 0 else np.ones(n, dtype=np.float32)

    # Pairwise similarity between candidates. Vectors are unit-norm, so this is
    # cosine similarity; clip because float error can push it a hair past 1.
    similarity = np.clip(candidate_vectors @ candidate_vectors.T, -1.0, 1.0)

    selected: list[int] = [int(np.argmax(relevance))]
    remaining = set(range(n)) - set(selected)

    while len(selected) < top_k and remaining:
        best_index, best_score = -1, -np.inf
        for i in remaining:
            redundancy = float(np.max(similarity[i, selected]))
            score = lambda_mult * float(relevance[i]) - (1.0 - lambda_mult) * redundancy
            if score > best_score:
                best_index, best_score = i, score
        if best_index < 0:  # pragma: no cover - defensive
            break
        selected.append(best_index)
        remaining.discard(best_index)

    return selected


def redundancy_report(candidate_vectors: np.ndarray, selected: list[int]) -> dict[str, float]:
    """Diagnostics for the OPERATIONS runbook: how redundant is this context?

    `max_pairwise` above ~0.95 means the final context contains near-duplicates
    and lambda should come down (or the ingestion-time dedup is not working).
    """
    if len(selected) < 2:
        return {"max_pairwise": 0.0, "mean_pairwise": 0.0}
    vectors = np.asarray(candidate_vectors, dtype=np.float32)[selected]
    sims = np.clip(vectors @ vectors.T, -1.0, 1.0)
    iu = np.triu_indices(len(selected), k=1)
    pairs = sims[iu]
    return {"max_pairwise": float(pairs.max()), "mean_pairwise": float(pairs.mean())}
