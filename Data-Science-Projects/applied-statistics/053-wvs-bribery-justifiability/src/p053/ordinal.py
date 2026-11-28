"""Tools for comparing groups on ordinal scales without assuming interval measurement."""
from __future__ import annotations

import numpy as np


def cdf_table(y: np.ndarray, groups: np.ndarray, K: int):
    """Return group labels, counts and empirical CDFs P(Y <= k) for k = 1..K-1."""
    labs = np.unique(groups)
    F, n = [], []
    for g in labs:
        v = y[groups == g]
        n.append(len(v))
        F.append([(v <= k).mean() for k in range(1, K)])
    return labs, np.array(n), np.array(F)


def dominance(F: np.ndarray, n: np.ndarray, z: float = 1.96):
    """Pairwise first-order stochastic dominance with sampling tolerance.

    D[i, j] = +1 if group i is robustly HIGHER than j (its CDF is everywhere <= j's within z SE and
    significantly lower somewhere), -1 if robustly lower, 0 if the order is not identified.
    """
    G = len(n)
    D = np.zeros((G, G), int)
    for i in range(G):
        for j in range(i + 1, G):
            diff = F[i] - F[j]
            se = np.sqrt(F[i] * (1 - F[i]) / n[i] + F[j] * (1 - F[j]) / n[j]) + 1e-12
            t = diff / se
            if np.all(t <= z) and np.any(t < -z):
                D[i, j], D[j, i] = 1, -1
            elif np.all(t >= -z) and np.any(t > z):
                D[i, j], D[j, i] = -1, 1
    return D


def means_under_power(y: np.ndarray, groups: np.ndarray, labs, p: float, K: int):
    """Group means after the monotone rescoring s(y) = ((y-1)/(K-1))^p."""
    s = ((y - 1) / (K - 1)) ** p
    return np.array([s[groups == g].mean() for g in labs])
