"""Leak-free features for day-ahead hourly forecasting.

Rule: a feature for target hour ``t`` may use pickups only up to hour
``t - 24``. A forecast issued at midnight for the following 24 hours therefore
uses nothing it could not know, and the same model serves every hour of the
day without feeding its own predictions back in.

Counts after ``known_until`` are overwritten with NaN before any feature is
computed, so asking for hours that would need unseen data fails loudly.

Calendar features (hour, weekday, US federal holidays) are known in advance.
Weather and event schedules are not used.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .data import Panel

HORIZON = 24
WEEK = 168
LOOKBACK = HORIZON + 4 * WEEK          # deepest history any feature reaches behind its target hour
COUNT_FEATURES = [
    "lag_24", "lag_48", "lag_168", "lag_336", "same_hour_of_week_mean_4",
    "roll_mean_24", "roll_mean_168", "roll_std_168", "recent_vs_week",
]
CALENDAR_FEATURES = ["hour", "day_of_week", "hour_of_week", "is_weekend", "is_holiday"]
FEATURES = COUNT_FEATURES + CALENDAR_FEATURES + ["zone"]
CATEGORICAL = ["zone"]


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    if k < a.shape[1]:
        out[:, k:] = a[:, :-k]
    return out


def _roll(a: np.ndarray, window: int, how: str) -> np.ndarray:
    r = pd.DataFrame(a.T).rolling(window, min_periods=max(window // 4, 1))
    return getattr(r, how)().to_numpy(dtype="float32").T


def calendar(hours: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    holidays = USFederalHolidayCalendar().holidays(hours[0].normalize(), hours[-1].normalize())
    return {
        "hour": hours.hour.to_numpy(), "day_of_week": hours.dayofweek.to_numpy(),
        "hour_of_week": (hours.dayofweek * 24 + hours.hour).to_numpy(),
        "is_weekend": (hours.dayofweek >= 5).astype(int), "is_holiday": hours.normalize().isin(holidays).astype(int),
    }


def build_frame(panel: Panel, first: int, last: int, known_until: int | None = None):
    """Model matrix for target hours ``first..last`` (hour indices, inclusive).

    Returns (X, y, zone_idx, hour_idx); rows are ordered zone by zone. ``y`` is
    NaN for hours beyond the data.
    """
    known_until = panel.n_hours - 1 if known_until is None else known_until
    if not 0 <= known_until < panel.n_hours:
        raise ValueError("known_until must be an observed hour")
    if last > known_until + HORIZON:
        raise ValueError(f"Targets more than {HORIZON} hours past the last known hour need unseen data")

    lo = max(first - LOOKBACK, 0)
    width = last - lo + 1
    known = np.full((panel.n_zones, width), np.nan, dtype="float32")
    upto = min(known_until, last)
    known[:, : upto - lo + 1] = panel.counts[:, lo: upto + 1]

    mats = {f"lag_{k}": _shift(known, k) for k in (24, 48, 168, 336)}
    weekly = np.stack([_shift(known, k) for k in (168, 336, 504, 672)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN slices stay NaN
        mats["same_hour_of_week_mean_4"] = np.nanmean(weekly, axis=0)
    base = mats["lag_24"]
    mats["roll_mean_24"] = _roll(base, 24, "mean")
    mats["roll_mean_168"] = _roll(base, WEEK, "mean")
    mats["roll_std_168"] = _roll(base, WEEK, "std")
    mats["recent_vs_week"] = mats["roll_mean_24"] / (mats["roll_mean_168"] + 1.0)

    sel = slice(first - lo, None)
    n_t = last - first + 1
    zone_idx = np.repeat(np.arange(panel.n_zones), n_t)
    hour_idx = np.tile(np.arange(first, last + 1), panel.n_zones)

    X = pd.DataFrame({name: mats[name][:, sel].ravel() for name in COUNT_FEATURES})
    for name, v in calendar(panel.hours(first, last)).items():
        X[name] = np.tile(v, panel.n_zones).astype("int16")
    X["zone"] = zone_idx.astype("int32")

    y = np.full(len(X), np.nan, dtype="float32")
    seen = hour_idx <= known_until
    y[seen] = panel.counts[zone_idx[seen], hour_idx[seen]]
    return X[FEATURES], y, zone_idx, hour_idx
