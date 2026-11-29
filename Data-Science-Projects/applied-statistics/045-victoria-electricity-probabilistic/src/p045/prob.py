"""Quantile-forecast scoring and feature construction for half-hourly demand."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pinball(y, qf, qs):
    """Mean pinball loss per observation, averaged over quantile levels. qf: n x len(qs)."""
    y = np.asarray(y, float)[:, None]
    qs = np.asarray(qs)[None, :]
    d = y - qf
    return np.mean(np.maximum(qs * d, (qs - 1) * d), axis=1)


def coverage(y, lo, hi):
    y = np.asarray(y)
    return np.mean((y >= lo) & (y <= hi))


def sort_quantiles(qf):
    """Remove quantile crossing by sorting each row (rearrangement)."""
    return np.sort(qf, axis=1)


def features(df: pd.DataFrame, temp_col: str = "Temperature") -> pd.DataFrame:
    """Calendar, temperature and lagged-demand features available at day-ahead issue time.

    df must be sorted half-hourly with columns Demand, Temperature, Holiday, local time "local".
    temp_col chooses the temperature used for the target day (actual = oracle, or a forecast proxy).
    """
    out = pd.DataFrame(index=df.index)
    out["period"] = df["local"].dt.hour * 2 + df["local"].dt.minute // 30
    out["dow"] = df["local"].dt.dayofweek
    out["holiday"] = df.Holiday.astype(int)
    out["doy"] = df["local"].dt.dayofyear
    out["temp"] = df[temp_col]
    day = df["local"].dt.normalize()
    out["tmax"] = df.groupby(day)[temp_col].transform("max")
    out["tmin"] = df.groupby(day)[temp_col].transform("min")
    out["lag_day"] = df.Demand.shift(48)
    out["lag_week"] = df.Demand.shift(336)
    out["temp_lag_day"] = df.Temperature.shift(48)
    return out
