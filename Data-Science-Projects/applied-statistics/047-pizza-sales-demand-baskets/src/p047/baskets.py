"""Pairwise association measures for market baskets with a permutation null."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats


def incidence(order_ids: np.ndarray, items: np.ndarray, item_index: dict) -> sparse.csr_matrix:
    """Binary order x item matrix (presence, not quantity)."""
    o_codes, o_uni = pd.factorize(order_ids)
    j = np.array([item_index[x] for x in items])
    M = sparse.csr_matrix((np.ones(len(j)), (o_codes, j)), shape=(len(o_uni), len(item_index)))
    M.data[:] = 1.0
    M.sum_duplicates()
    M.data[:] = 1.0
    return M


def cooccurrence(M: sparse.csr_matrix) -> np.ndarray:
    C = (M.T @ M).toarray()
    return C


def pair_table(M: sparse.csr_matrix, names) -> pd.DataFrame:
    """Support, confidence (both directions), lift and one-sided Fisher exact p for each unordered pair."""
    n = M.shape[0]
    C = cooccurrence(M)
    f = np.diag(C)
    rows = []
    k = len(names)
    for a in range(k):
        for b in range(a + 1, k):
            ab = C[a, b]
            lift = ab * n / (f[a] * f[b]) if f[a] and f[b] else np.nan
            table = [[ab, f[a] - ab], [f[b] - ab, n - f[a] - f[b] + ab]]
            p = stats.fisher_exact(table, alternative="greater")[1]
            rows.append({"a": names[a], "b": names[b], "n_ab": int(ab), "support": ab / n, "conf_ab": ab / f[a] if f[a] else np.nan,
                         "conf_ba": ab / f[b] if f[b] else np.nan, "lift": lift, "p_fisher": p})
    return pd.DataFrame(rows)


def permutation_counts(order_ids, items, item_index, n_perm, rng):
    """Null co-occurrence counts from shuffling items across order lines (keeps order sizes and item totals)."""
    out = []
    items = np.asarray(items)
    for _ in range(n_perm):
        M = incidence(order_ids, rng.permutation(items), item_index)
        out.append(cooccurrence(M)[np.triu_indices(len(item_index), 1)])
    return np.array(out)


def bh(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean rejections at FDR q."""
    p = np.asarray(p)
    m = len(p)
    o = np.argsort(p)
    thresh = q * np.arange(1, m + 1) / m
    ok = p[o] <= thresh
    k = np.max(np.flatnonzero(ok)) + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej
