"""Feature construction for booking-time hotel rate prediction, with rare-level pooling and a leakage flag."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATS = ["meal", "country", "market_segment", "distribution_channel", "reserved_room_type", "assigned_room_type", "agent", "company", "customer_type"]
NUMS = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "is_repeated_guest",
        "previous_cancellations", "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
        "required_car_parking_spaces", "total_of_special_requests", "near_christmas", "near_new_years", "historical_adr"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d["arrival_date"] = pd.to_datetime(d.arrival_date)
    d["dow"] = d.arrival_date.dt.dayofweek
    d["doy"] = d.arrival_date.dt.dayofyear
    d["nights"] = d.stays_in_weekend_nights + d.stays_in_week_nights
    d["upgraded"] = (d.reserved_room_type != d.assigned_room_type).astype(int)
    return d


def pool_rare(train: pd.Series, other: pd.Series, min_count: int) -> tuple[pd.Series, pd.Series]:
    keep = train.value_counts()
    keep = set(keep[keep >= min_count].index)
    f = lambda s: s.where(s.isin(keep), "other")
    return f(train), f(other)


def design(tr: pd.DataFrame, te: pd.DataFrame, drop: list, min_count: int):
    cats = [c for c in CATS if c not in drop]
    nums = [c for c in NUMS if c not in drop] + ["dow", "doy", "nights"]
    A, B = tr[nums].copy(), te[nums].copy()
    for c in cats:
        a, b = pool_rare(tr[c].astype(str), te[c].astype(str), min_count)
        levels = sorted(a.unique())
        A[c] = pd.Categorical(a, categories=levels)
        B[c] = pd.Categorical(b, categories=levels)
    return A, B, cats, nums
