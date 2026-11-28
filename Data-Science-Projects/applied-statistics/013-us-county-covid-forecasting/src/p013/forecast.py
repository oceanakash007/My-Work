"""County-week panel from NYT cumulative counts, hierarchical (county, state, nation) features and baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd


def weekly_counties(raw: pd.DataFrame, min_weeks: int) -> pd.DataFrame:
    """Weekly new cases per county from cumulative reports.

    Cumulative counts are taken at the last report of each Monday-starting week and differenced;
    negative weekly changes (data corrections) are set to zero. Rows with county 'Unknown' are dropped.
    """
    d = raw[raw["county"] != "Unknown"].copy()
    d["key"] = d["state"] + " | " + d["county"]
    d["week"] = d["date"].dt.to_period("W-SUN").dt.start_time
    cum = d.sort_values("date").groupby(["key", "week"]).agg(cum=("cases", "last"), state=("state", "first")).reset_index()
    out = []
    for key, g in cum.groupby("key"):
        g = g.set_index("week").asfreq("W-MON")
        g["cum"] = g["cum"].ffill()
        g["state"] = g["state"].ffill()
        g["new"] = g["cum"].diff().fillna(g["cum"]).clip(lower=0)
        g["key"] = key
        out.append(g.reset_index())
    w = pd.concat(out, ignore_index=True)
    n = w.groupby("key").size()
    w = w[w["key"].isin(n[n >= min_weeks].index)]
    return w[["key", "state", "week", "new"]].sort_values(["key", "week"]).reset_index(drop=True)


def features(w: pd.DataFrame, h: int) -> pd.DataFrame:
    """Lagged log weekly cases for the county, its state and the nation; target log1p(cases) at t + h."""
    w = w.copy()
    w["y"] = np.log1p(w["new"])
    st = w.groupby(["state", "week"])["new"].sum().rename("state_new").reset_index()
    st["ly_state"] = np.log1p(st["state_new"])
    st = st.sort_values(["state", "week"])
    gs = st.groupby("state")["ly_state"]
    st["state_lag1"] = gs.shift(1)
    st["state_growth"] = st["ly_state"] - st["state_lag1"]
    nat = w.groupby("week")["new"].sum().sort_index()
    nat = pd.DataFrame({"ly_nat": np.log1p(nat)})
    nat["nat_growth"] = nat["ly_nat"].diff()
    nat = nat.reset_index()
    w = w.sort_values(["key", "week"])
    g = w.groupby("key")["y"]
    for k in range(4):
        w[f"ly_{k}"] = g.shift(k)
    w["growth_1"] = w["ly_0"] - w["ly_1"]
    w["growth_2"] = w["ly_0"] - w["ly_2"]
    w["mean_8"] = g.transform(lambda s: s.rolling(8, min_periods=4).mean())
    w["zero_weeks_8"] = w.groupby("key")["new"].transform(lambda s: (s == 0).rolling(8, min_periods=4).sum())
    w["target"] = g.shift(-h)
    w = w.merge(st[["state", "week", "ly_state", "state_growth", "state_new"]], on=["state", "week"], how="left")
    w = w.merge(nat, on="week", how="left")
    woy = w["week"].dt.isocalendar().week.astype(float)
    w["woy_sin"], w["woy_cos"] = np.sin(2 * np.pi * woy / 52.18), np.cos(2 * np.pi * woy / 52.18)
    w["current"] = w["ly_0"]
    return w.dropna(subset=["ly_0", "ly_1", "ly_2", "ly_3"]).reset_index(drop=True)


FEATS = ["ly_0", "ly_1", "ly_2", "ly_3", "growth_1", "growth_2", "mean_8", "zero_weeks_8",
         "ly_state", "state_growth", "ly_nat", "nat_growth", "woy_sin", "woy_cos"]


def naive(F: pd.DataFrame) -> np.ndarray:
    return F["ly_0"].to_numpy()


def mean4(F: pd.DataFrame) -> np.ndarray:
    """Log of the mean of the last four weeks' cases: robust to reporting dumps."""
    return np.log1p(np.mean([np.expm1(F[f"ly_{k}"]) for k in range(4)], axis=0))


def state_growth_scaled(F: pd.DataFrame, h: int) -> np.ndarray:
    """County level continued at half the state's current log growth rate for h weeks.

    The state growth rate is capped at +/-1 on the log scale (a 2.7-fold weekly change), because
    reporting gaps produce spurious growth of many orders of magnitude.
    """
    return (F["ly_0"] + 0.5 * h * F["state_growth"].fillna(0).clip(-1, 1)).to_numpy()
