"""Daily features: today's measurements, season, and yesterday's values."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("date").copy()
    d["date"] = pd.to_datetime(d.date)
    doy = d.date.dt.dayofyear
    X = pd.DataFrame({"precip": d.precipitation, "tmax": d.temp_max, "tmin": d.temp_min, "range": d.temp_max - d.temp_min,
                      "wind": d.wind, "wet": (d.precipitation > 0).astype(int),
                      "sin": np.sin(2 * np.pi * doy / 365.25), "cos": np.cos(2 * np.pi * doy / 365.25),
                      "precip_lag": d.precipitation.shift(1), "range_lag": (d.temp_max - d.temp_min).shift(1)}, index=d.index)
    return X
