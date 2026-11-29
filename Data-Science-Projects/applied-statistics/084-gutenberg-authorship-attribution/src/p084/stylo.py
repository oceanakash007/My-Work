"""Stylometry primitives: tokenisation, chunking, most-frequent-word profiles and Delta classifiers."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokens(text: str) -> list[str]:
    """Lower-cased alphabetic word tokens (internal apostrophes kept)."""
    return _WORD.findall(text.lower())


def chunks(tok: list[str], size: int, max_n: int | None = None) -> list[list[str]]:
    """Non-overlapping consecutive chunks of exactly ``size`` tokens (remainder dropped)."""
    out = [tok[i:i + size] for i in range(0, len(tok) - size + 1, size)]
    if max_n is not None and len(out) > max_n:
        idx = np.linspace(0, len(out) - 1, max_n).round().astype(int)
        out = [out[i] for i in idx]
    return out


def mfw(chunk_list: list[list[str]], k: int) -> list[str]:
    """The k most frequent words over all chunks (ties broken alphabetically)."""
    c = Counter()
    for ch in chunk_list:
        c.update(ch)
    return [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]]


def rel_freq(chunk_list: list[list[str]], vocab: list[str]) -> np.ndarray:
    """Relative frequency (per token) of each vocabulary word in each chunk."""
    pos = {w: j for j, w in enumerate(vocab)}
    X = np.zeros((len(chunk_list), len(vocab)))
    for i, ch in enumerate(chunk_list):
        for w in ch:
            j = pos.get(w)
            if j is not None:
                X[i, j] += 1
        X[i] /= max(len(ch), 1)
    return X


class Delta:
    """Nearest-author-centroid classifier on z-scored MFW frequencies.

    kind="burrows": mean absolute z difference (Burrows 2002).
    kind="cosine":  1 - cosine similarity of z vectors (Smith & Aldridge 2011).
    """

    def __init__(self, kind: str = "burrows"):
        assert kind in ("burrows", "cosine")
        self.kind = kind

    def fit(self, X: np.ndarray, y):
        y = np.asarray(y)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0, ddof=1)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (X - self.mu_) / self.sd_
        self.classes_ = np.unique(y)
        self.cent_ = np.vstack([Z[y == c].mean(0) for c in self.classes_])
        return self

    def distances(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu_) / self.sd_
        if self.kind == "burrows":
            return np.abs(Z[:, None, :] - self.cent_[None, :, :]).mean(2)
        zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        cn = self.cent_ / np.maximum(np.linalg.norm(self.cent_, axis=1, keepdims=True), 1e-12)
        return 1 - zn @ cn.T

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.distances(X).argmin(1)]


def cluster_boot_mean(values: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = 0):
    """Mean of per-group means, with a percentile bootstrap CI that resamples groups."""
    g = np.unique(groups)
    m = np.array([values[groups == k].mean() for k in g])
    rng = np.random.default_rng(seed)
    bs = m[rng.integers(0, len(g), (B, len(g)))].mean(1)
    return {"estimate": float(m.mean()), "ci_low": float(np.quantile(bs, .025)), "ci_high": float(np.quantile(bs, .975))}
