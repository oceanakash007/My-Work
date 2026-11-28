"""Recommenders that need only numpy and scipy.

Every model exposes
    fit(X)            X is a binary (users x items) CSR matrix
    score(Xu)         dense scores (batch x items) for the given history rows
    neighbors(k)      sparse (items x items) top-k "bought this -> also bought" table
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def _topk_rows(dense: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices, column indices and values of the k largest entries per row."""
    k = min(k, dense.shape[1])
    cols = np.argpartition(-dense, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(dense, cols, axis=1)
    rows = np.repeat(np.arange(dense.shape[0]), k)
    keep = (vals > 0).ravel()
    return rows[keep], cols.ravel()[keep], vals.ravel()[keep]


class Popularity:
    """Same list for everyone: the most-bought items. ``counts`` may be all-time or recent."""

    def __init__(self, counts: np.ndarray | None = None):
        self.counts = counts

    def fit(self, X):
        if self.counts is None:
            self.counts = np.asarray(X.sum(axis=0)).ravel()
        self.counts = self.counts.astype("float32")
        return self

    def score(self, Xu):
        return np.tile(self.counts, (Xu.shape[0], 1))


class ItemKNN:
    """Item-to-item collaborative filtering: literally "customers who bought X also bought Y".

    sim(i, j) = co-purchases(i, j) / (sqrt(n_i * n_j) + shrink). The shrink term
    discounts pairs supported by very few customers. Computed in blocks of
    items so memory stays bounded on large catalogues.
    """

    def __init__(self, neighbors: int = 100, shrink: float = 10.0, cells: float = 2e8):
        self.k, self.shrink, self.cells = neighbors, shrink, cells

    def fit(self, X):
        n_items = X.shape[1]
        Xt = X.T.tocsr()
        norm = np.sqrt(np.asarray(X.sum(axis=0)).ravel())
        rows, cols, vals = [], [], []
        block = max(1, int(self.cells // n_items))                      # dense block of about `cells` values
        for b0 in range(0, n_items, block):
            b1 = min(b0 + block, n_items)
            co = (Xt[b0:b1] @ X).toarray()
            co[np.arange(b1 - b0), np.arange(b0, b1)] = 0.0             # an item is not its own neighbour
            sim = co / (norm[b0:b1, None] * norm[None, :] + self.shrink)
            r, c, v = _topk_rows(sim, self.k)
            rows.append(r + b0), cols.append(c), vals.append(v)
        self.S = sparse.csr_matrix(
            (np.concatenate(vals).astype("float32"), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_items, n_items))
        return self

    def score(self, Xu):
        return (Xu @ self.S).toarray()

    def neighbors(self, k: int):
        return _truncate(self.S, k)


class EASE:
    """EASE (Steck, 2019): a linear item-item model with a closed-form solution.

    B = I - P / diag(P) with P = (X'X + l2 * I)^-1 and a zero diagonal. It needs
    a dense item x item matrix, so it is fitted on the ``max_items`` most
    popular items; other items get a score of zero from this model.
    """

    def __init__(self, l2: float = 200.0, max_items: int = 10_000):
        self.l2, self.max_items = l2, max_items

    def fit(self, X):
        pop = np.asarray(X.sum(axis=0)).ravel()
        self.n_items = X.shape[1]
        self.top = np.sort(np.argsort(-pop, kind="stable")[: self.max_items])
        Xs = X[:, self.top]
        G = (Xs.T @ Xs).toarray().astype("float64")
        G[np.diag_indices_from(G)] += self.l2
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype("float32")
        return self

    def score(self, Xu):
        out = np.zeros((Xu.shape[0], self.n_items), dtype="float32")
        out[:, self.top] = Xu[:, self.top] @ self.B
        return out

    def neighbors(self, k: int):
        r, c, v = _topk_rows(self.B, k)
        return sparse.csr_matrix((v, (self.top[r], self.top[c])), shape=(self.n_items, self.n_items))


class PureSVD:
    """Truncated SVD of the interaction matrix (Cremonesi et al., 2010)."""

    def __init__(self, rank: int = 64, seed: int = 42):
        self.rank, self.seed = rank, seed

    def fit(self, X):
        k = min(self.rank, min(X.shape) - 1)
        v0 = np.random.default_rng(self.seed).standard_normal(min(X.shape))
        _, _, vt = svds(X.astype("float64"), k=k, v0=v0)
        self.V = np.ascontiguousarray(vt.T, dtype="float32")
        return self

    def score(self, Xu):
        return (Xu @ self.V) @ self.V.T

    def neighbors(self, k: int, block: int = 2000):
        Vn = self.V / np.maximum(np.linalg.norm(self.V, axis=1, keepdims=True), 1e-12)
        n = len(Vn)
        rows, cols, vals = [], [], []
        for b0 in range(0, n, block):
            sim = Vn[b0:b0 + block] @ Vn.T
            sim[np.arange(len(sim)), np.arange(b0, b0 + len(sim))] = 0.0
            r, c, v = _topk_rows(sim, k)
            rows.append(r + b0), cols.append(c), vals.append(v)
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(n, n))


def _truncate(S: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Keep the k largest entries of each row of a sparse matrix."""
    S = S.tocsr()
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        a, b = S.indptr[i], S.indptr[i + 1]
        if b - a > k:
            top = np.argpartition(-S.data[a:b], k - 1)[:k] + a
        else:
            top = np.arange(a, b)
        rows.append(np.full(len(top), i)), cols.append(S.indices[top]), vals.append(S.data[top])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=S.shape)
