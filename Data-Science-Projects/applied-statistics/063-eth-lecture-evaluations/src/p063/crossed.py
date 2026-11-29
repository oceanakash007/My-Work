"""Moment estimators for crossed random effects (Gao & Owen 2017) and shrunken effects by backfitting.

Model: y_ij = mu + a_i + b_j + e_ij, with a_i ~ (0, sa2), b_j ~ (0, sb2), e ~ (0, se2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _within_ss(y: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """Sum over groups of (n_g * sum y^2 - (sum y)^2) and sum of n_g^2."""
    df = pd.DataFrame({"y": y, "g": g})
    s = df.groupby("g").y.agg(["size", "sum"])
    s2 = df.assign(y2=df.y ** 2).groupby("g").y2.sum()
    return float((s["size"] * s2 - s["sum"] ** 2).sum()), float((s["size"] ** 2).sum())


def moments(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    y = np.asarray(y, float)
    N = len(y)
    Ua, Sa = _within_ss(y, a)          # pairs sharing a: E = (sb2+se2)(Sa - N)
    Ub, Sb = _within_ss(y, b)          # pairs sharing b: E = (sa2+se2)(Sb - N)
    Ue = N * np.sum(y ** 2) - np.sum(y) ** 2  # all pairs: E = sa2(N^2-Sa) + sb2(N^2-Sb) + se2(N^2-N)
    A = np.array([[0, Sa - N, Sa - N], [Sb - N, 0, Sb - N], [N ** 2 - Sa, N ** 2 - Sb, N ** 2 - N]], float)
    sa2, sb2, se2 = np.linalg.solve(A, np.array([Ua, Ub, Ue]))
    return {"sa2": max(sa2, 0.0), "sb2": max(sb2, 0.0), "se2": se2}


def backfit(y, a, b, sa2, sb2, se2, X=None, n_iter=50):
    """Shrunken (BLUP-like) effects by alternating ridge updates; optional fixed covariates X (no intercept)."""
    y = np.asarray(y, float)
    a_codes, a_lab = pd.factorize(a)
    b_codes, b_lab = pd.factorize(b)
    ua, ub = np.zeros(len(a_lab)), np.zeros(len(b_lab))
    beta = np.zeros(0 if X is None else X.shape[1])
    mu = y.mean()
    la, lb = se2 / max(sa2, 1e-12), se2 / max(sb2, 1e-12)
    na, nb = np.bincount(a_codes), np.bincount(b_codes)
    for _ in range(n_iter):
        fx = X @ beta if X is not None else 0.0
        r = y - mu - fx - ub[b_codes]
        ua = np.bincount(a_codes, r) / (na + la)
        r = y - mu - fx - ua[a_codes]
        ub = np.bincount(b_codes, r) / (nb + lb)
        if X is not None:
            r = y - mu - ua[a_codes] - ub[b_codes]
            beta = np.linalg.lstsq(X, r - r.mean(), rcond=None)[0]
        mu = float(np.mean(y - (X @ beta if X is not None else 0.0) - ua[a_codes] - ub[b_codes]))
    post_sd_b = np.sqrt(se2 / (nb + lb))
    return mu, pd.Series(ua, index=a_lab), pd.DataFrame({"u": ub, "sd": post_sd_b, "n": nb}, index=b_lab), beta
