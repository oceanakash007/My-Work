"""Lunar New Year (Spring Festival) regressor for monthly series."""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def spring_festival(year: int) -> pd.Timestamp:
    h = holidays.China(years=year)
    return pd.Timestamp(min(k for k, v in h.items() if v == "春节"))


def lny_share(months: pd.DatetimeIndex, window=(-7, 7)) -> np.ndarray:
    """Share of the festival window (days around Spring Festival) that falls in each month."""
    years = sorted({m.year for m in months} | {months.min().year - 1, months.max().year + 1})
    days = pd.DatetimeIndex(np.concatenate([
        pd.date_range(spring_festival(y) + pd.Timedelta(days=window[0]), spring_festival(y) + pd.Timedelta(days=window[1])).values for y in years]))
    per_month = pd.Series(1.0, index=days).groupby(days.to_period("M")).sum()
    n = window[1] - window[0] + 1
    return np.array([per_month.get(m.to_period("M"), 0.0) / n for m in months])
