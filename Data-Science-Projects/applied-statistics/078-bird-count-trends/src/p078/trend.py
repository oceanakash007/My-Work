"""Per-species negative binomial trends with an effort offset, BH-FDR and normal empirical-Bayes shrinkage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def nb_trend(g: pd.DataFrame):
    """Returns (slope per decade, se) from NB2 GLM count ~ decade + offset(log hours); alpha by moments from Poisson fit."""
    X = sm.add_constant(((g.year - 2000) / 10).to_numpy())
    off = np.log(g.hours.to_numpy())
    pois = sm.GLM(g["count"].to_numpy(), X, family=sm.families.Poisson(), offset=off).fit()
    mu = pois.mu
    alpha = max(1e-4, float(np.mean(((g["count"] - mu) ** 2 - mu) / np.maximum(mu, 1e-9) ** 2)))
    fit = sm.GLM(g["count"].to_numpy(), X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit()
    return float(fit.params[1]), float(fit.bse[1])


def eb_shrink(b, se):
    """Normal-normal empirical Bayes: tau^2 by method of moments; returns posterior means and tau."""
    b, se = np.asarray(b), np.asarray(se)
    w = 1 / se ** 2
    mu = np.sum(w * b) / np.sum(w)
    tau2 = max(0.0, np.var(b, ddof=1) - np.mean(se ** 2))
    shrink = tau2 / (tau2 + se ** 2)
    return mu + shrink * (b - mu), np.sqrt(tau2)


def bh(p, q):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.flatnonzero(ok)) + 1 if ok.any() else 0
    r = np.zeros(m, bool); r[o[:k]] = True
    return r
