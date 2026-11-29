"""Season construction and aging-curve estimators (cross-section, delta method, within-player)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def seasons(bat: pd.DataFrame, ppl: pd.DataFrame) -> pd.DataFrame:
    """One row per player-season (stints summed) with PA, OPS and baseball age (age on 30 June)."""
    cols = ["AB", "H", "X2B", "X3B", "HR", "BB", "HBP", "SF", "SH"]
    s = bat.groupby(["playerID", "yearID"])[cols].sum().reset_index()
    s["PA"] = s.AB + s.BB + s.HBP.fillna(0) + s.SF.fillna(0) + s.SH.fillna(0)
    tb = s.H + s.X2B + 2 * s.X3B + 3 * s.HR
    obp_den = (s.AB + s.BB + s.HBP.fillna(0) + s.SF.fillna(0)).replace(0, np.nan)
    s["OBP"] = (s.H + s.BB + s.HBP.fillna(0)) / obp_den
    s["SLG"] = tb / s.AB.replace(0, np.nan)
    s["OPS"] = s.OBP + s.SLG
    p = ppl[["playerID", "birthYear", "birthMonth"]].dropna()
    s = s.merge(p, on="playerID")
    s["age"] = (s.yearID - s.birthYear - (s.birthMonth >= 7).astype(int)).astype(int)
    return s


def delta_curve(s: pd.DataFrame, ages, min_pa: int) -> pd.Series:
    """Delta method: weighted mean change in OPS between consecutive seasons, chained from the first age."""
    q = s[s.PA >= min_pa].sort_values(["playerID", "yearID"])
    nxt = q.groupby("playerID").shift(-1)
    ok = (nxt.yearID == q.yearID + 1)
    dd = pd.DataFrame({"age": q.age[ok], "d": (nxt.OPS - q.OPS)[ok],
                       "w": (2 / (1 / q.PA + 1 / nxt.PA))[ok]})
    m = dd.groupby("age").apply(lambda g: np.average(g.d, weights=g.w))
    a0, a1 = ages
    curve = [0.0]
    for a in range(a0, a1):
        curve.append(curve[-1] + float(m.get(a, 0.0)))
    return pd.Series(curve, index=range(a0, a1 + 1))
