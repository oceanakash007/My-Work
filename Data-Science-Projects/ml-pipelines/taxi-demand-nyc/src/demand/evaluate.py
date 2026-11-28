"""Forecast accuracy metrics for count data.

Headline metric: WAPE = sum of absolute errors / sum of actual pickups, over
all zones and hours. It reads as "share of trips misplaced", stays defined
when a zone-hour has zero pickups (where percentage errors are not), and is
dominated by busy zones, which is where supply decisions matter.
"""
from __future__ import annotations

import numpy as np


def score(actual: np.ndarray, forecast: np.ndarray) -> dict:
    a, f = actual.astype("float64"), forecast.astype("float64")
    err = f - a
    return {
        "wape": float(np.abs(err).sum() / a.sum()),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(f.sum() / a.sum() - 1),                 # +: over-forecast
    }


def wape_by_group(actual: np.ndarray, forecast: np.ndarray, groups: np.ndarray, axis: int) -> dict:
    """WAPE within each group of zones (axis=0) or hours (axis=1)."""
    out = {}
    for g in np.unique(groups):
        a = np.compress(groups == g, actual, axis=axis)
        f = np.compress(groups == g, forecast, axis=axis)
        out[g.item() if hasattr(g, "item") else g] = float(np.abs(f - a).sum() / max(a.sum(), 1e-9))
    return out


def daily_blocks(actual: np.ndarray, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-day absolute error and actual volume, summed over zones and hours."""
    n_days = actual.shape[1] // 24
    abs_err = np.abs(forecast - actual)[:, : n_days * 24].reshape(len(actual), n_days, 24).sum(axis=(0, 2))
    volume = actual[:, : n_days * 24].reshape(len(actual), n_days, 24).sum(axis=(0, 2))
    return abs_err, volume


def improvement_ci(err_model: np.ndarray, err_ref: np.ndarray, n_boot: int, seed: int) -> dict:
    """Relative WAPE change of the model against a reference, with a 95%
    interval from resampling whole days.

    Hours within a day are strongly correlated (one rainy evening moves every
    zone), so days, not zone-hours, are the resampling unit. Inputs are the
    per-day absolute errors of each method on the same days.
    """
    rng = np.random.default_rng(seed)
    n = len(err_model)
    idx = rng.integers(0, n, (n_boot, n))
    draws = err_model[idx].sum(axis=1) / err_ref[idx].sum(axis=1) - 1
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"change": float(err_model.sum() / err_ref.sum() - 1), "ci95": [float(lo), float(hi)],
            "days": int(n)}


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict:
    """Share of observations inside, below and above a prediction interval."""
    return {"inside": float(np.mean((actual >= lower) & (actual <= upper))),
            "below": float(np.mean(actual < lower)), "above": float(np.mean(actual > upper)),
            "mean_width": float(np.mean(upper - lower))}
