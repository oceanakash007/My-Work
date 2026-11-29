"""Competing-risks estimators implemented from first principles.

* ``aalen_johansen``  - nonparametric cumulative incidence function (CIF) for one cause
* ``naive_km_risk``   - 1 - Kaplan-Meier treating competing events as censored (biased upward)
* ``fine_gray``       - Fine-Gray subdistribution hazards model fitted as a weighted Cox model
                        on a counting-process dataset (Geskus 2011 weighting)
* ``cause_specific``  - cause-specific Cox model (competing events censored)

Times are discrete months in the application, so ties are common; all
estimators process tied event times together and treat censoring at time t as
occurring after events at t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter


def aalen_johansen(time, status, cause: int, times) -> np.ndarray:
    """CIF_k(t) = sum_{s<=t} S(s-) * d_k(s) / n(s), where S is all-cause KM."""
    time, status = np.asarray(time, float), np.asarray(status)
    ut = np.unique(time[status > 0])
    n_at_risk = np.array([(time >= t).sum() for t in ut])
    d_all = np.array([((time == t) & (status > 0)).sum() for t in ut])
    d_k = np.array([((time == t) & (status == cause)).sum() for t in ut])
    s_prev = np.concatenate([[1.0], np.cumprod(1 - d_all / n_at_risk)[:-1]])
    cif = np.cumsum(s_prev * d_k / n_at_risk)
    out = []
    for t in np.atleast_1d(times):
        i = np.searchsorted(ut, t, side="right") - 1
        out.append(cif[i] if i >= 0 else 0.0)
    return np.array(out)


def naive_km_risk(time, status, cause: int, times) -> np.ndarray:
    """1 - KM for ``cause`` with every other outcome treated as censoring."""
    time, status = np.asarray(time, float), np.asarray(status)
    ut = np.unique(time[status == cause])
    n_at_risk = np.array([(time >= t).sum() for t in ut])
    d = np.array([((time == t) & (status == cause)).sum() for t in ut])
    s = np.cumprod(1 - d / n_at_risk)
    out = []
    for t in np.atleast_1d(times):
        i = np.searchsorted(ut, t, side="right") - 1
        out.append(1 - s[i] if i >= 0 else 0.0)
    return np.array(out)


def censoring_survival(time, status):
    """Kaplan-Meier of the censoring distribution, G(t) = P(C > t), as a step function."""
    time, status = np.asarray(time, float), np.asarray(status)
    ut = np.unique(time[status == 0])
    n_at_risk = np.array([(time >= t).sum() for t in ut])
    d = np.array([((time == t) & (status == 0)).sum() for t in ut])
    g = np.cumprod(1 - d / n_at_risk)

    def G(t):
        i = np.searchsorted(ut, np.asarray(t, float), side="right") - 1
        return np.where(i >= 0, g[np.maximum(i, 0)], 1.0)
    return G


def fine_gray_dataset(df: pd.DataFrame, cause: int, covariates: list[str], aggregate: bool = True) -> pd.DataFrame:
    """Counting-process data for the Fine-Gray model (vectorised).

    Subjects with the event of interest or censoring contribute one interval
    (0, T]. Subjects with a competing event at T_j stay in the risk set after
    T_j, on intervals split at later event times of interest, with weight
    G(start)/G(T_j), where G is the Kaplan-Meier censoring survivor function
    (Geskus 2011). With ``aggregate`` identical rows (same covariates and
    interval) are collapsed and their weights summed, which leaves the weighted
    partial likelihood unchanged and makes refitting fast.
    """
    time, status = df["time"].to_numpy(float), df["status"].to_numpy()
    G = censoring_survival(time, status)
    ev = np.unique(time[status == cause])
    t_max = time.max()
    cov = df[covariates].reset_index(drop=True)

    first = cov.assign(start=0.0, stop=time, event=(status == cause).astype(int), w=1.0)
    comp = np.flatnonzero(status != 0) if False else np.flatnonzero((status != cause) & (status != 0))
    parts = [first]
    if len(comp):
        bounds = np.concatenate([ev, [t_max]]) if (len(ev) == 0 or ev[-1] < t_max) else ev
        tj = time[comp]
        # for each competing subject, intervals (a, b] with a in {tj, later event times} and b the next bound
        lo_idx = np.searchsorted(bounds, tj, side="right")
        reps = len(bounds) - lo_idx
        subj = np.repeat(comp, reps)
        k = np.concatenate([np.arange(i, len(bounds)) for i in lo_idx]) if len(comp) else np.array([], int)
        b = bounds[k]
        a = np.where(k == np.repeat(lo_idx, reps), np.repeat(tj, reps), bounds[np.maximum(k - 1, 0)])
        g_tj = G(np.repeat(tj, reps))
        w = np.where(g_tj > 0, G(a) / np.where(g_tj > 0, g_tj, 1), 0.0)
        keep = (b > a) & (w > 0)
        ext = cov.iloc[subj[keep]].reset_index(drop=True).assign(start=a[keep], stop=b[keep], event=0, w=w[keep])
        parts.append(ext)
    long = pd.concat(parts, ignore_index=True)
    if aggregate:
        long = long.groupby([*covariates, "start", "stop", "event"], as_index=False)["w"].sum()
    long["id"] = np.arange(len(long))
    return long


def fine_gray(df: pd.DataFrame, cause: int, covariates: list[str]) -> CoxTimeVaryingFitter:
    """Weighted Cox fit of the subdistribution hazard (model-based SEs; use the bootstrap for inference)."""
    long = fine_gray_dataset(df, cause, covariates)
    ctv = CoxTimeVaryingFitter()
    ctv.fit(long[["id", "start", "stop", "event", "w", *covariates]], id_col="id", event_col="event",
            start_col="start", stop_col="stop", weights_col="w")
    ctv.fg_baseline_ = breslow_baseline(long, covariates, ctv.params_.to_numpy())
    return ctv


def breslow_baseline(long: pd.DataFrame, covariates: list[str], beta: np.ndarray) -> pd.Series:
    """Weighted Breslow estimate of the cumulative baseline subdistribution hazard at x = 0.

    H0(t) = sum_{s <= t} d(s) / sum_{j: start_j < s <= stop_j} w_j exp(x_j'b).
    """
    risk = long["w"].to_numpy() * np.exp(long[covariates].to_numpy(float) @ beta)
    start, stop = long["start"].to_numpy(), long["stop"].to_numpy()
    evt = long["event"].to_numpy() == 1
    times = np.unique(stop[evt])
    d = np.array([long["w"].to_numpy()[evt & (stop == t)].sum() for t in times])
    denom = np.array([risk[(start < t) & (stop >= t)].sum() for t in times])
    return pd.Series(np.cumsum(d / denom), index=times)


def fine_gray_cif(model: CoxTimeVaryingFitter, X: pd.DataFrame, times) -> np.ndarray:
    """Predicted CIF(t | x) = 1 - exp(-H0(t) * exp(x'b)) from the fitted subdistribution hazard."""
    H0 = model.fg_baseline_
    idx = H0.index.to_numpy()
    h = H0.to_numpy()
    lp = np.exp(X[model.params_.index].to_numpy() @ model.params_.to_numpy())
    out = []
    for t in np.atleast_1d(times):
        i = np.searchsorted(idx, t, side="right") - 1
        out.append(1 - np.exp(-(h[i] if i >= 0 else 0.0) * lp))
    return np.column_stack(out)


def cause_specific(df: pd.DataFrame, cause: int, covariates: list[str]) -> CoxPHFitter:
    d = df[covariates].assign(time=df["time"].values, event=(df["status"] == cause).astype(int).values)
    return CoxPHFitter().fit(d, "time", "event")
