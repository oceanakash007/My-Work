"""Empirical-Bayes beta-binomial shrinkage of proportions (method of moments)."""
from __future__ import annotations

import numpy as np


def beta_binomial_mom(y: np.ndarray, n: np.ndarray):
    """Moment estimates of a beta prior (a, b) for binomial proportions with unequal n."""
    p = y / n
    m = np.average(p, weights=n)
    s2 = np.mean((p - m) ** 2)  # unweighted, so the binomial-noise term below is mean(1/n)
    # between-group variance net of binomial noise
    tau2 = max(s2 - m * (1 - m) * np.mean(1 / n), 1e-8)
    k = max(m * (1 - m) / tau2 - 1, 1e-6)
    return m * k, (1 - m) * k


def shrink(y, n, a, b):
    return (y + a) / (n + a + b)
