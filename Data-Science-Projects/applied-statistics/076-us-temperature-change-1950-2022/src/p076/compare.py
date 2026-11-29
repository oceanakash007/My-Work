"""Paired station comparisons of two years of daily temperatures."""
from __future__ import annotations

import numpy as np
import pandas as pd


def station_changes(d: pd.DataFrame, y0: int, y1: int, q: float) -> pd.DataFrame:
    rows = []
    for st, g in d.groupby("station"):
        a, b = g[g.year == y0], g[g.year == y1]
        thr = a.tmax.quantile(q)
        cold = a.tmin.quantile(1 - q)
        rows.append({"station": st, "lat": g.latitude.iloc[0], "lon": g.longitude.iloc[0], "elev": g.elevation.iloc[0],
                     "d_tmax": b.tmax.mean() - a.tmax.mean(), "d_tmin": b.tmin.mean() - a.tmin.mean(),
                     "hot_share": (b.tmax > thr).mean(), "cold_share": (b.tmin < cold).mean(), "n0": len(a), "n1": len(b)})
    return pd.DataFrame(rows)
