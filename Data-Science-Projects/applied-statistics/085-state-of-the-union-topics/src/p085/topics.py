"""NMF topic modelling utilities: fitting, cross-seed topic matching and stability, prevalence."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF


def fit_nmf(X, k: int, seed: int, max_iter: int = 400):
    """Return (doc-topic W, topic-term H) from NNDSVDa-initialised NMF with a random tie-break."""
    m = NMF(n_components=k, init="nndsvdar", random_state=seed, max_iter=max_iter, tol=1e-4)
    W = m.fit_transform(X)
    return W, m.components_


def _unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def match(H_ref: np.ndarray, H: np.ndarray):
    """Optimal one-to-one matching of topics in H to H_ref by cosine similarity.

    Returns (perm, sims): H[perm[i]] is matched to H_ref[i] with cosine sims[i].
    """
    S = _unit(H_ref) @ _unit(H).T
    r, c = linear_sum_assignment(-S)
    perm = np.empty(len(H_ref), dtype=int)
    perm[r] = c
    return perm, S[r, c][np.argsort(r)]


def stability(Hs: list[np.ndarray]) -> np.ndarray:
    """Per-topic mean matched cosine of each run against the first run (k vector)."""
    ref = Hs[0]
    return np.mean([match(ref, H)[1] for H in Hs[1:]], axis=0)


def shares(W: np.ndarray) -> np.ndarray:
    """Row-normalise document-topic weights to proportions (all-zero rows stay zero)."""
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)


def top_terms(H: np.ndarray, vocab, n: int = 8) -> list[list[str]]:
    vocab = np.asarray(vocab)
    return [list(vocab[np.argsort(h)[::-1][:n]]) for h in H]


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out
