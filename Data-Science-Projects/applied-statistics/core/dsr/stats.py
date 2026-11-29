"""Statistics used across projects, each with its uncertainty.

Conventions: every point estimate that appears in a paper comes with a 95%
interval; bootstrap resampling is done over the independent unit (patients,
days, countries), passed in as ``groups`` when rows are not independent.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats as st
from sklearn import metrics as skm


# ----------------------------------------------------------------------------- bootstrap

def _draw_indices(n: int, groups: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, n)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([members[g] for g in pick])


def bootstrap(statistic: Callable[..., float], *arrays: np.ndarray, n_boot: int = 1000, seed: int = 0,
              groups: np.ndarray | None = None, level: float = 0.95) -> dict:
    """Percentile bootstrap for ``statistic(*arrays)``.

    Rows are resampled jointly across ``arrays``; with ``groups`` whole groups
    are resampled (cluster bootstrap). Resamples where the statistic is not
    finite (e.g. a single class drawn) are dropped and counted.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = float(statistic(*arrays))
    rng = np.random.default_rng(seed)
    draws, failed = [], 0
    for _ in range(n_boot):
        idx = _draw_indices(n, groups, rng)
        try:
            v = float(statistic(*[a[idx] for a in arrays]))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            v = np.nan
        if np.isfinite(v):
            draws.append(v)
        else:
            failed += 1
    a = (1 - level) / 2
    lo, hi = np.percentile(draws, [100 * a, 100 * (1 - a)]) if draws else (np.nan, np.nan)
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot - failed,
            "se": float(np.std(draws, ddof=1)) if len(draws) > 1 else np.nan}


def paired_difference(metric: Callable[[np.ndarray, np.ndarray], float], y: np.ndarray, pred_a: np.ndarray,
                      pred_b: np.ndarray, n_boot: int = 1000, seed: int = 0,
                      groups: np.ndarray | None = None) -> dict:
    """metric(y, pred_a) - metric(y, pred_b) on the same resampled rows."""
    out = bootstrap(lambda yy, a, b: metric(yy, a) - metric(yy, b), y, pred_a, pred_b,
                    n_boot=n_boot, seed=seed, groups=groups)
    out["p_two_sided"] = _boot_p(out)
    return out


def _boot_p(res: dict) -> float:
    """Approximate two-sided p-value from a bootstrap normal approximation."""
    se = res.get("se")
    if not se or not np.isfinite(se) or se == 0:
        return float("nan")
    return float(2 * st.norm.sf(abs(res["estimate"]) / se))


# ----------------------------------------------------------------------------- intervals and tests

def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (np.nan, np.nan)
    z = st.norm.ppf(1 - (1 - level) / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


# ----------------------------------------------------------------------------- classification

def auc(y, p) -> float:
    return float(skm.roc_auc_score(y, p))


def average_precision(y, p) -> float:
    return float(skm.average_precision_score(y, p))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y, p, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(y, p, eps: float = 1e-6) -> dict:
    """Calibration intercept (calibration-in-the-large) and slope.

    Slope: logistic regression of y on logit(p). Intercept: the same with the
    slope fixed at 1 (logit(p) as offset). Perfect calibration is (0, 1).
    """
    import statsmodels.api as sm

    y = np.asarray(y, dtype=float)
    lp = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - np.asarray(p), eps, 1))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return {"intercept": float(inter), "slope": float(slope)}


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """ECE with equal-frequency bins."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    err = 0.0
    for b in range(len(edges) - 1):
        m = which == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def reliability_table(y, p, bins: int = 10):
    """Observed vs predicted risk by equal-frequency bin, with Wilson intervals."""
    import pandas as pd

    y, p = np.asarray(y), np.asarray(p, dtype=float)
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    rows = []
    for b in np.unique(q):
        m = q == b
        k, n = int(y[m].sum()), int(m.sum())
        lo, hi = wilson(k, n)
        rows.append({"bin": int(b), "n": n, "predicted": float(p[m].mean()), "observed": k / n,
                     "obs_low": lo, "obs_high": hi})
    return pd.DataFrame(rows)


def net_benefit(y, p, thresholds: Sequence[float]) -> np.ndarray:
    """Decision-curve net benefit at each threshold probability."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    out = []
    for t in thresholds:
        treat = p >= t
        tp = np.sum(treat & (y == 1))
        fp = np.sum(treat & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


# ----------------------------------------------------------------------------- regression and forecasting

def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(f) - np.asarray(y)) ** 2)))


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(f) - np.asarray(y))))


def r2(y, f) -> float:
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))


def wape(y, f) -> float:
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(np.abs(f - y).sum() / np.abs(y).sum())


def mase(y, f, insample: np.ndarray, m: int = 1) -> float:
    """Mean absolute scaled error, scaled by the in-sample seasonal naive MAE."""
    insample = np.asarray(insample, dtype=float)
    scale = np.mean(np.abs(insample[m:] - insample[:-m]))
    return float(np.mean(np.abs(np.asarray(f) - np.asarray(y))) / scale)


def pinball(y, q_pred, q: float) -> float:
    d = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler/interval score for a (1 - alpha) interval; lower is better."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((hi - lo) + 2 / alpha * (lo - y) * (y < lo) + 2 / alpha * (y - hi) * (y > hi)))


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1, power: int = 2) -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    Negative statistic: model 1 has lower loss.
    """
    d = np.abs(np.asarray(e1)) ** power - np.abs(np.asarray(e2)) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    stat = dbar / np.sqrt(var) if var > 0 else np.nan
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * st.t.sf(abs(stat), df=n - 1)
    return {"statistic": float(stat), "p_value": float(p), "mean_loss_difference": float(dbar)}


def split_conformal(residuals_cal: np.ndarray, alpha: float) -> float:
    """Half-width from calibration residuals for a (1 - alpha) split-conformal interval."""
    r = np.sort(np.abs(np.asarray(residuals_cal)))
    n = len(r)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(r[min(k, n) - 1])
