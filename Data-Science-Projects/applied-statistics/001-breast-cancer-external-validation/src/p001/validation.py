"""Validation measures for survival prediction at a fixed horizon.

Discrimination: Harrell's C, Uno's C truncated at the horizon, time-dependent
cumulative/dynamic AUC at the horizon. Overall: Brier score at the horizon
and integrated Brier score (IPCW). Calibration: observed/expected ratio at
the horizon (Kaplan-Meier observed risk over mean predicted risk), calibration
slope (Cox regression of the outcome on the model's linear predictor), and
observed vs predicted risk by risk group. Clinical utility: net benefit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from sksurv.metrics import (brier_score, concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc, integrated_brier_score)
from sksurv.util import Surv


def km_risk(time, event, t: float) -> float:
    """Kaplan-Meier cumulative incidence 1 - S(t)."""
    km = KaplanMeierFitter().fit(np.asarray(time), np.asarray(event))
    return float(1 - km.survival_function_at_times(t).iloc[0])


def km_risk_ci(time, event, t: float) -> tuple[float, float, float]:
    km = KaplanMeierFitter().fit(np.asarray(time), np.asarray(event))
    s = float(km.survival_function_at_times(t).iloc[0])
    ci = km.confidence_interval_survival_function_
    row = ci[ci.index <= t].iloc[-1] if (ci.index <= t).any() else ci.iloc[0]
    return 1 - s, 1 - float(row.iloc[1]), 1 - float(row.iloc[0])


def calibration_slope(lp, time, event) -> float:
    d = pd.DataFrame({"lp": np.asarray(lp), "time": np.asarray(time), "event": np.asarray(event)})
    return float(CoxPHFitter().fit(d, "time", "event").params_["lp"])


def measures(train_time, train_event, time, event, risk_h, lp, surv_grid, grid, horizon) -> dict:
    """All scalar validation measures for one model on one dataset."""
    tr = Surv.from_arrays(np.asarray(train_event).astype(bool), np.asarray(train_time))
    te = Surv.from_arrays(np.asarray(event).astype(bool), np.asarray(time))
    harrell = concordance_index_censored(te["event"], te["time"], risk_h)[0]
    uno = concordance_index_ipcw(tr, te, risk_h, tau=horizon)[0]
    auc, _ = cumulative_dynamic_auc(tr, te, risk_h, [horizon])
    _, bs = brier_score(tr, te, 1 - risk_h, [horizon])
    ibs = integrated_brier_score(tr, te, surv_grid, grid)
    observed = km_risk(time, event, horizon)
    return {"harrell_c": float(harrell), "uno_c": float(uno), "auc_t": float(np.ravel(auc)[0]),
            "brier_t": float(bs[0]), "ibs": float(ibs), "observed_risk": observed,
            "expected_risk": float(np.mean(risk_h)), "oe_ratio": observed / float(np.mean(risk_h)),
            "cal_slope": calibration_slope(lp, time, event)}


def bootstrap_measures(fn, n: int, n_boot: int, seed: int) -> pd.DataFrame:
    """Recompute ``fn(idx)`` on bootstrap resamples of validation patients."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            rows.append(fn(idx))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            continue
    return pd.DataFrame(rows)


def risk_group_calibration(risk_h, time, event, horizon, groups: int) -> pd.DataFrame:
    """Mean predicted vs Kaplan-Meier observed risk within quantile groups."""
    q = pd.qcut(risk_h, groups, labels=False, duplicates="drop")
    rows = []
    for g in np.unique(q):
        m = q == g
        obs, lo, hi = km_risk_ci(np.asarray(time)[m], np.asarray(event)[m], horizon)
        rows.append({"group": int(g) + 1, "n": int(m.sum()), "predicted": float(np.mean(risk_h[m])),
                     "observed": obs, "obs_low": lo, "obs_high": hi})
    return pd.DataFrame(rows)


def net_benefit_survival(risk_h, time, event, horizon, thresholds) -> np.ndarray:
    """Net benefit at the horizon with Kaplan-Meier handling of censoring.

    NB(p) = P(high) * [risk_KM(high) - (1 - risk_KM(high)) * p / (1 - p)],
    where "high" are patients with predicted risk >= p (Vickers et al. 2008).
    """
    out = []
    n = len(risk_h)
    for p in thresholds:
        high = risk_h >= p
        if high.sum() == 0:
            out.append(0.0)
            continue
        r = km_risk(np.asarray(time)[high], np.asarray(event)[high], horizon)
        out.append(high.sum() / n * (r - (1 - r) * p / (1 - p)))
    return np.array(out)


def optimism_corrected_c(fit_fn, X, time, event, n_boot: int, seed: int) -> dict:
    """Harrell's bootstrap optimism correction for the C-index."""
    def c(model, Xe, te, ee):
        return concordance_index_censored(np.asarray(ee).astype(bool), np.asarray(te), model.lp(Xe))[0]

    time, event = np.asarray(time), np.asarray(event)
    apparent = c(fit_fn(X, time, event), X, time, event)
    rng = np.random.default_rng(seed)
    opt = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        m = fit_fn(X.iloc[idx].reset_index(drop=True), time[idx], event[idx])
        opt.append(c(m, X.iloc[idx].reset_index(drop=True), time[idx], event[idx]) - c(m, X, time, event))
    return {"apparent": float(apparent), "optimism": float(np.mean(opt)),
            "corrected": float(apparent - np.mean(opt))}
