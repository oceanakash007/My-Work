"""Bipartite gene-disease network: template audit, train/test split and link-prediction scores."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

STOP = {"OF", "THE", "AND", "WITH", "IN", "TO", "OR", "A", "B", "E", "I", "II", "TYPE", "DISEASE", "SYNDROME"}


def find_templates(edges: pd.DataFrame, min_diseases: int, min_genes: int) -> pd.DataFrame:
    """Groups of diseases whose gene sets are identical and large: the signature of keyword-driven extraction.

    Returns one row per disease in a template with the template id, its size, and the word most shared
    by the template's disease names.
    """
    sets = edges.groupby("Disease")["Gene"].apply(frozenset)
    groups = sets.groupby(sets).groups
    rows = []
    tid = 0
    for s, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < min_diseases or len(s) < min_genes:
            continue
        words = Counter(w for name in idx for w in set(re.findall(r"[A-Z0-9]+", name)))
        word, n = words.most_common(1)[0]
        for name in idx:
            rows.append({"Disease": name, "template": tid, "n_diseases": len(idx), "n_genes": len(s),
                         "word": word, "word_share": n / len(idx)})
        tid += 1
    return pd.DataFrame(rows, columns=["Disease", "template", "n_diseases", "n_genes", "word", "word_share"])


def matrix(edges: pd.DataFrame, diseases: list, genes: list) -> sparse.csr_matrix:
    di = pd.Index(diseases).get_indexer(edges["Disease"])
    gi = pd.Index(genes).get_indexer(edges["Gene"])
    ok = (di >= 0) & (gi >= 0)
    return sparse.csr_matrix((np.ones(ok.sum(), np.float32), (di[ok], gi[ok])), shape=(len(diseases), len(genes)))


def split(A: sparse.csr_matrix, frac: float, min_degree: int, rng) -> tuple[sparse.csr_matrix, dict]:
    """Hold out a fraction of each eligible disease's genes (at least one). Returns training matrix and test sets."""
    A = A.tocsr()
    rows, cols, test = [], [], {}
    for i in range(A.shape[0]):
        g = A.indices[A.indptr[i]:A.indptr[i + 1]]
        if len(g) >= min_degree:
            k = max(1, int(round(frac * len(g))))
            held = rng.choice(g, k, replace=False)
            test[i] = held
            g = np.setdiff1d(g, held)
        rows.append(np.full(len(g), i))
        cols.append(g)
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=A.shape), test


def _row_normalise(M):
    n = np.sqrt(np.asarray(M.multiply(M).sum(1))).ravel()
    n[n == 0] = 1
    return sparse.diags(1 / n) @ M


def scores_popularity(T):
    deg = np.asarray(T.sum(0)).ravel().astype(np.float32)
    return np.broadcast_to(deg, T.shape)


def scores_disease_knn(T, k):
    """Disease-based collaborative filtering: cosine similarity, top-k neighbours, summed neighbour genes."""
    N = _row_normalise(T.astype(np.float32))
    S = (N @ N.T).toarray()
    np.fill_diagonal(S, 0)
    if k < S.shape[0]:
        thr = -np.partition(-S, k - 1, axis=1)[:, k - 1:k]
        S[S < thr] = 0
    return (sparse.csr_matrix(S) @ T).toarray()


def scores_gene_cosine(T):
    """Gene-based: genes similar (cosine over diseases) to the disease's known genes."""
    N = _row_normalise(T.T.tocsr().astype(np.float32))
    S = (N @ N.T).toarray()
    np.fill_diagonal(S, 0)
    return np.asarray(T @ S)


def scores_resource_allocation(T):
    """Bipartite resource allocation on paths disease - gene - disease - gene, degree-normalised at intermediate nodes."""
    dg = np.asarray(T.sum(0)).ravel()
    dd = np.asarray(T.sum(1)).ravel()
    Wg = sparse.diags(1 / np.maximum(dg, 1))
    Wd = sparse.diags(1 / np.maximum(dd, 1))
    S = (T @ Wg @ T.T)          # disease x disease
    return np.asarray((S @ Wd @ T).todense()) if sparse.issparse(S @ Wd @ T) else np.asarray(S @ Wd @ T)


def scores_svd(T, rank, seed=0):
    """Low-rank reconstruction of the IDF-weighted matrix (truncated SVD)."""
    idf = np.log(T.shape[0] / np.maximum(np.asarray(T.sum(0)).ravel(), 1)).astype(np.float32)
    X = T.astype(np.float32) @ sparse.diags(idf)
    U, s, Vt = svds(X, k=rank, random_state=seed)
    return (U * s) @ Vt


def evaluate(scores: np.ndarray, T: sparse.csr_matrix, test: dict, k: int) -> pd.DataFrame:
    """Per test disease: recall@k, AUC (held-out genes vs all unobserved genes), average precision and reciprocal rank."""
    out = []
    for i, held in test.items():
        s = np.asarray(scores[i], dtype=np.float64).copy()
        known = T.indices[T.indptr[i]:T.indptr[i + 1]]
        s[known] = -np.inf
        # deterministic tie-breaking toward chance: rank ties by average rank
        cand = np.ones(len(s), bool)
        cand[known] = False
        sc = s[cand]
        pos = np.isin(np.flatnonzero(cand), held)
        order = pd.Series(-sc).rank(method="average").to_numpy()
        rp = np.sort(order[pos])
        n_neg = (~pos).sum()
        auc = 1 - (np.sum(rp) - len(rp) * (len(rp) + 1) / 2) / (len(rp) * n_neg) if n_neg else np.nan
        recall = float(np.mean(rp <= k))
        ap = float(np.mean(np.arange(1, len(rp) + 1) / rp))
        out.append({"row": i, "n_test": len(held), "auc": auc, "recall": recall, "ap": ap, "rr": 1 / rp[0]})
    return pd.DataFrame(out)


def duplicate_clusters(edges: pd.DataFrame) -> pd.DataFrame:
    """Cluster diseases whose gene sets are identical. One row per disease with cluster id, cluster size and a representative."""
    sets = edges.groupby("Disease")["Gene"].apply(frozenset)
    codes, uniques = pd.factorize(sets.to_numpy())
    out = pd.DataFrame({"Disease": sets.index, "cluster": codes, "n_genes": sets.map(len).to_numpy()})
    out["cluster_size"] = out.groupby("cluster")["Disease"].transform("size")
    out["representative"] = out.groupby("cluster")["Disease"].transform("min")
    return out


def nearest_jaccard(A: sparse.csr_matrix) -> np.ndarray:
    """Largest Jaccard similarity between each row's gene set and any other row's."""
    A = A.astype(np.float32)
    inter = (A @ A.T).toarray()
    deg = np.asarray(A.sum(1)).ravel()
    J = inter / np.maximum(deg[:, None] + deg[None, :] - inter, 1)
    np.fill_diagonal(J, 0)
    return J.max(1)
