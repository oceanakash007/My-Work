"""Top-K ranking metrics, computed per user so they can be bootstrapped."""
from __future__ import annotations

import numpy as np

from .split import EvalSet


def evaluate(model, es: EvalSet, ks=(10, 50), cells: float = 2e8) -> dict:
    """Score every evaluation user and return per-user metric arrays.

    Items already in a user's history are never recommended. Recall and NDCG
    divide by ALL of the user's held-out interactions, including items that
    were not in the catalogue yet, so no model is credited for an easier task.
    """
    kmax = max(ks)
    n_items = es.X.shape[1]
    batch = max(1, int(cells // n_items))
    discount = 1.0 / np.log2(np.arange(2, kmax + 2))
    out = {f"{m}@{k}": [] for k in ks for m in ("recall", "ndcg", "hit")}
    rec_counts = np.zeros(n_items, dtype="int64")           # how often each item is in a top-10

    for b0 in range(0, len(es.users), batch):
        u = es.users[b0:b0 + batch]
        Xu = es.X[u]
        scores = np.asarray(model.score(Xu), dtype="float32")
        scores[Xu.nonzero()] = -np.inf
        top = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        hits = np.asarray(es.T[u].toarray()[np.arange(len(u))[:, None], top] > 0, dtype="float64")
        n_t = es.n_targets[u]
        for k in ks:
            h = hits[:, :k]
            ideal = np.cumsum(discount)[np.minimum(n_t, k) - 1]
            out[f"recall@{k}"].append(h.sum(axis=1) / n_t)
            out[f"ndcg@{k}"].append((h * discount[:k]).sum(axis=1) / ideal)
            out[f"hit@{k}"].append((h.sum(axis=1) > 0).astype("float64"))
        rec_counts += np.bincount(top[:, :min(ks)].ravel(), minlength=n_items)

    res = {name: np.concatenate(v) for name, v in out.items()}
    popularity = np.asarray(es.X.sum(axis=0)).ravel()
    percentile = popularity.argsort().argsort() / max(n_items - 1, 1)     # 1.0 = most popular
    res["coverage"] = float((rec_counts > 0).mean())
    res["mean_popularity_percentile"] = float((rec_counts * percentile).sum() / rec_counts.sum())
    return res


def mean_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Mean with a 95% bootstrap interval over users."""
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = values[rng.integers(0, n, (n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Relative lift of a over b on the same users, with a paired 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    lifts = a[idx].mean(axis=1) / b[idx].mean(axis=1) - 1
    lo, hi = np.percentile(lifts, [2.5, 97.5])
    return {"lift": float(a.mean() / b.mean() - 1), "ci95": [float(lo), float(hi)]}
