"""Affective polarisation measures and a shift-share decomposition of change."""
from __future__ import annotations

import numpy as np
import pandas as pd


def partisan_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Partisans (including leaners) with in-party, out-party ratings and their gap."""
    x = d.dropna(subset=["pid7", "therm_dem", "therm_gop"]).copy()
    x = x[x.pid7 != 4]
    x["party"] = np.where(x.pid7 <= 3, "Democrat", "Republican")
    x["strength"] = x.pid7.map({1: "Strong", 7: "Strong", 2: "Weak", 6: "Weak", 3: "Leaner", 5: "Leaner"})
    dem = x.party == "Democrat"
    x["in_party"] = np.where(dem, x.therm_dem, x.therm_gop)
    x["out_party"] = np.where(dem, x.therm_gop, x.therm_dem)
    x["gap"] = x.in_party - x.out_party
    return x


def shift_share(early: pd.DataFrame, late: pd.DataFrame, group: str, y: str = "gap") -> dict:
    """Decompose the change in mean y into composition (group shares) and within-group parts.

    Uses the symmetric (midpoint) weighting so the parts sum exactly to the total change.
    """
    s0 = early[group].value_counts(normalize=True)
    s1 = late[group].value_counts(normalize=True)
    m0 = early.groupby(group)[y].mean()
    m1 = late.groupby(group)[y].mean()
    g = s0.index.union(s1.index)
    s0, s1, m0, m1 = (v.reindex(g).fillna(0) for v in (s0, s1, m0, m1))
    comp = float(((s1 - s0) * (m0 + m1) / 2).sum())
    within = float(((m1 - m0) * (s0 + s1) / 2).sum())
    return {"total": float(late[y].mean() - early[y].mean()), "composition": comp, "within": within}
