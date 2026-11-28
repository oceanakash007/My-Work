"""Calendar, holiday and lag features for hourly sensor counts (week-ahead forecasting)."""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def complete_grid(d: pd.DataFrame) -> pd.DataFrame:
    """Make the hourly grid explicit for every sensor so that lags refer to clock time, not row position."""
    idx = pd.date_range(d.local.min(), d.local.max(), freq="h")
    out = []
    for s, g in d.groupby("Sensor"):
        g = g.set_index("local").reindex(idx)
        g["Sensor"] = s
        out.append(g.rename_axis("local").reset_index())
    return pd.concat(out, ignore_index=True)


def add_features(g: pd.DataFrame, years) -> pd.DataFrame:
    """g: one sensor's complete hourly grid with column Count (NaN where missing)."""
    hol = holidays.Australia(subdiv="VIC", years=years)
    day = g.local.dt.normalize()
    g = g.copy()
    g["hour"] = g.local.dt.hour
    g["dow"] = g.local.dt.dayofweek
    g["doy"] = g.local.dt.dayofyear
    g["holiday"] = day.dt.date.map(lambda x: x in hol).astype(int)
    g["xmas_period"] = (((g.local.dt.month == 12) & (g.local.dt.day >= 24)) | ((g.local.dt.month == 1) & (g.local.dt.day <= 2))).astype(int)
    # lags at least one week back, so features are known at a weekly forecast origin
    g["lag_week"] = g.Count.shift(168)
    g["lag_2week"] = g.Count.shift(336)
    g["mean4"] = pd.concat([g.Count.shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    g["holiday_lagweek"] = g.holiday.shift(168).fillna(0)
    return g
