"""Peaks-over-threshold (GPD) and block-maxima (GEV) tools."""
from __future__ import annotations

import numpy as np
from scipy import stats


def decluster_runs(x: np.ndarray, u: float, r: int = 1) -> np.ndarray:
    """Cluster maxima: exceedances separated by more than r non-exceedances start a new cluster."""
    idx = np.flatnonzero(x > u)
    if len(idx) == 0:
        return np.array([])
    peaks, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] > r:  # at least r non-exceedances in between
            peaks.append(x[cur].max())
            cur = [i]
        else:
            cur.append(i)
    peaks.append(x[cur].max())
    return np.array(peaks)


def fit_gpd(exc: np.ndarray):
    """MLE of GPD shape and scale for excesses (location fixed at 0)."""
    xi, _, sigma = stats.genpareto.fit(exc, floc=0)
    return xi, sigma


def gpd_return_level(u, sigma, xi, rate_per_year, T):
    """Level exceeded on average once every T years, given exceedance rate per year."""
    m = T * rate_per_year
    if abs(xi) < 1e-8:
        return u + sigma * np.log(m)
    return u + sigma / xi * (m ** xi - 1)


def gev_return_level(c, loc, scale, T):
    return stats.genextreme.ppf(1 - 1 / T, c, loc=loc, scale=scale)


def mean_excess(x, thresholds):
    return np.array([np.mean(x[x > u] - u) for u in thresholds])
