"""Forecast accuracy metrics.

Headline metric: revenue-weighted RMSSE at the store-item level. RMSSE scales
each series' error by the error of a one-step naive forecast on its own
history, so slow and fast sellers are comparable; revenue weights make the
average reflect money. This is the bottom level of the M5 competition's
WRMSSE. It is NOT the official 12-level score and is not comparable with the
public leaderboard.
"""
from __future__ import annotations

import numpy as np


def rmsse_scale(sales: np.ndarray, cutoff: int, first: np.ndarray) -> np.ndarray:
    """Mean squared day-to-day change of each series from first sale to cutoff."""
    hist = sales[:, : cutoff + 1].astype("float64")
    diff2 = np.diff(hist, axis=1) ** 2
    active = np.arange(1, cutoff + 1)[None, :] > first[:, None]
    n = active.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (diff2 * active).sum(axis=1) / n, np.nan)


def revenue_weights(sales: np.ndarray, price: np.ndarray, cutoff: int) -> np.ndarray:
    """Each series' revenue in the 28 days ending at the cutoff."""
    lo = max(cutoff - 27, 0)
    return np.nansum(sales[:, lo: cutoff + 1] * price[:, lo: cutoff + 1], axis=1)


def per_series_rmsse(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(((actual - forecast) ** 2).mean(axis=1) / scale)


def score(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray, weight: np.ndarray) -> dict:
    """Metrics over eligible series (launched, with non-constant history)."""
    ok = np.isfinite(scale) & (scale > 0)
    a, f = actual[ok].astype("float64"), forecast[ok].astype("float64")
    r = per_series_rmsse(a, f, scale[ok])
    w = weight[ok] / weight[ok].sum()
    total_a, total_f = a.sum(axis=0), f.sum(axis=0)
    return {
        "wrmsse": float((w * r).sum()),
        "mean_rmsse": float(r.mean()),
        "mae": float(np.abs(a - f).mean()),
        "bias": float(f.sum() / a.sum() - 1),                       # +: over-forecast
        "total_daily_wape": float(np.abs(total_a - total_f).sum() / total_a.sum()),
        "n_series": int(ok.sum()),
    }


def improvement_ci(contrib_model: np.ndarray, contrib_ref: np.ndarray, n_boot: int,
                   seed: int) -> dict:
    """Relative WRMSSE reduction of the model against a reference forecast,
    with a 95% bootstrap interval from resampling series.

    Inputs are (n_series, n_folds) arrays of weight x RMSSE, NaN where a series
    is not eligible in a fold. Folds are summed, so the interval reflects which
    series were sampled; it does not capture variation between time periods.
    """
    m, r = np.nan_to_num(contrib_model), np.nan_to_num(contrib_ref)
    point = 1 - m.sum() / r.sum()
    rng = np.random.default_rng(seed)
    n = len(m)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        draws.append(1 - m[idx].sum() / r[idx].sum())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"improvement": float(point), "ci95": [float(lo), float(hi)]}


def pinball(actual: np.ndarray, forecast: np.ndarray, q: float) -> float:
    d = actual - forecast
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Share of observations at or below the quantile forecast."""
    return float(np.mean(actual <= forecast))
