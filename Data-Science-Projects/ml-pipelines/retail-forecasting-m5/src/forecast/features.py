"""Leak-free features for direct 28-day-ahead forecasting.

Rule: a feature for target day ``t`` may use sales only up to day ``t - 28``.
With a forecast origin ``cutoff`` and targets ``cutoff+1 .. cutoff+28``, every
sales feature therefore depends on days <= cutoff, so one model predicts all
28 days directly, with no recursion and no error accumulation.

As a second safeguard, sales after ``cutoff`` are overwritten with NaN before
any feature is computed, so a leak could not go unnoticed.

Assumption: calendar events, SNAP days and prices for the horizon are known in
advance (they are planned by the retailer; M5 supplied them for the forecast
period). If prices are not known ahead in your setting, drop the price features.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .data import Panel

HORIZON = 28
LOOKBACK = HORIZON + 56          # deepest history any feature reaches behind its target day
SALES_FEATURES = [
    "lag_28", "lag_35", "lag_42", "lag_49", "lag_56", "same_weekday_mean_4",
    "roll_mean_7", "roll_mean_28", "roll_mean_56", "roll_std_28", "roll_zero_share_28",
]
PRICE_FEATURES = ["price", "price_vs_28d_mean", "price_vs_max_to_date"]
CALENDAR_FEATURES = ["day_of_week", "day_of_month", "month", "week_of_year", "event_type", "snap"]
ID_FEATURES = ["item_code", "dept_code", "cat_code", "store_code", "state_code"]
FEATURES = SALES_FEATURES + PRICE_FEATURES + CALENDAR_FEATURES + ID_FEATURES
CATEGORICAL = ["event_type", *ID_FEATURES]


def first_sale_day(sales: np.ndarray, cutoff: int) -> np.ndarray:
    """Index of each series' first sale using data up to ``cutoff`` only.

    Series with no sale yet get ``cutoff + 1`` (i.e. "not launched as far as we know").
    """
    known = sales[:, : cutoff + 1] > 0
    first = known.argmax(axis=1)
    first[~known.any(axis=1)] = cutoff + 1
    return first


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[:, k:] = a[:, :-k]
    return out


def _roll(a: np.ndarray, window: int, how: str) -> np.ndarray:
    r = pd.DataFrame(a.T).rolling(window, min_periods=1)
    return getattr(r, how)().to_numpy(dtype="float32").T


def price_features(panel: Panel) -> dict[str, np.ndarray]:
    """Price level, price against its trailing 28-day mean, and discount depth."""
    if "price" not in panel.cache:
        p = panel.price
        with np.errstate(invalid="ignore", divide="ignore"):
            trailing = _roll(_shift(p, 1), 28, "mean")
            running_max = np.fmax.accumulate(p, axis=1)
            panel.cache["price"] = {"price": p, "price_vs_28d_mean": p / trailing,
                                    "price_vs_max_to_date": p / running_max}
    return panel.cache["price"]


def calendar_features(panel: Panel) -> dict[str, np.ndarray]:
    d = panel.calendar["date"].dt
    event = pd.factorize(panel.calendar["event_type_1"], sort=True)[0] + 1   # 0 = no event
    return {"day_of_week": d.dayofweek.to_numpy(), "day_of_month": d.day.to_numpy(),
            "month": d.month.to_numpy(), "week_of_year": d.isocalendar().week.to_numpy(),
            "event_type": event}


def build_frame(panel: Panel, cutoff: int, first_day: int, last_day: int,
                drop_prelaunch: bool = True):
    """Model matrix for target days ``first_day..last_day`` given data up to ``cutoff``.

    Returns (X, y, series_idx, day_idx). ``y`` is NaN where the day lies beyond
    the available sales. With ``drop_prelaunch`` rows before a series' first
    sale are removed (used for training; evaluation keeps every row).
    """
    if not 0 <= cutoff < panel.n_days:
        raise ValueError("cutoff must be an observed day")
    if last_day > cutoff + HORIZON:
        raise ValueError(f"Targets beyond cutoff + {HORIZON} would need unseen sales")
    if last_day >= panel.n_cal:
        raise ValueError("Calendar and prices do not cover the requested days")

    n = panel.n_series
    lo = max(first_day - LOOKBACK, 0)
    days = np.arange(lo, last_day + 1)
    first = first_sale_day(panel.sales, cutoff)

    known = np.full((n, len(days)), np.nan, dtype="float32")
    upto = min(cutoff, last_day)
    known[:, : upto - lo + 1] = panel.sales[:, lo: upto + 1]       # nothing after cutoff
    known[days[None, :] < first[:, None]] = np.nan                  # pre-launch zeros are not demand

    base = _shift(known, HORIZON)
    mats = {f"lag_{k}": _shift(known, k) for k in (28, 35, 42, 49, 56)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN slices stay NaN
        mats["same_weekday_mean_4"] = np.nanmean(
            np.stack([mats[f"lag_{k}"] for k in (28, 35, 42, 49)]), axis=0)
    mats["roll_mean_7"] = _roll(base, 7, "mean")
    mats["roll_mean_28"] = _roll(base, 28, "mean")
    mats["roll_mean_56"] = _roll(base, 56, "mean")
    mats["roll_std_28"] = _roll(base, 28, "std")
    is_zero = np.where(np.isnan(base), np.nan, (base == 0).astype("float32"))
    mats["roll_zero_share_28"] = _roll(is_zero, 28, "mean")

    sel = slice(first_day - lo, None)
    target_days = days[sel]
    series_idx = np.repeat(np.arange(n), len(target_days))
    day_idx = np.tile(target_days, n)

    X = pd.DataFrame({name: mats[name][:, sel].ravel() for name in SALES_FEATURES})
    for name, m in price_features(panel).items():
        X[name] = m[:, target_days].ravel()
    for name, v in calendar_features(panel).items():
        X[name] = v[day_idx].astype("int16")
    X["snap"] = panel.snap[:, target_days].ravel()
    for name in ID_FEATURES:
        X[name] = panel.meta[name].to_numpy()[series_idx]

    y = np.full(len(X), np.nan, dtype="float32")
    seen = day_idx < panel.n_days
    y[seen] = panel.sales[series_idx[seen], day_idx[seen]]

    X = X[FEATURES]
    if drop_prelaunch:
        keep = day_idx >= first[series_idx]
        X, y, series_idx, day_idx = X[keep].reset_index(drop=True), y[keep], series_idx[keep], day_idx[keep]
    return X, y, series_idx, day_idx
