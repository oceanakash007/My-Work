"""Calendar features for daily births: Fourier seasonality and special days."""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

SPECIAL = {"New Year's Day": "new_year", "Independence Day": "july4", "Thanksgiving": "thanksgiving", "Christmas Day": "christmas",
           "Memorial Day": "memorial", "Labor Day": "labor"}


def features(dates: pd.DatetimeIndex, K: int) -> pd.DataFrame:
    X = pd.DataFrame(index=dates)
    doy = dates.dayofyear.to_numpy()
    for k in range(1, K + 1):
        X[f"s{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"c{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    us = holidays.US(years=range(dates.year.min(), dates.year.max() + 1), observed=False)
    for name, key in SPECIAL.items():
        days = {d for d, n in us.items() if n.startswith(name)}
        X[key] = [int(d.date() in days) for d in dates]
    X["xmas_eve"] = ((dates.month == 12) & (dates.day == 24)).astype(int)
    X["xmas_week"] = ((dates.month == 12) & (dates.day >= 26) & (dates.day <= 31)).astype(int)
    X["halloween"] = ((dates.month == 10) & (dates.day == 31)).astype(int)
    X["valentine"] = ((dates.month == 2) & (dates.day == 14)).astype(int)
    X["fri13"] = ((dates.day == 13) & (dates.dayofweek == 4)).astype(int)
    X["day13"] = ((dates.day == 13) & (dates.dayofweek != 4)).astype(int)
    X["leap"] = ((dates.month == 2) & (dates.day == 29)).astype(int)
    return X
