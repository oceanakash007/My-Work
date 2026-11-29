"""Sunset and civil dusk from the NOAA solar-position approximation (accuracy about a minute)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sun_event(day: pd.Timestamp, lat: float, lon: float, zenith_deg: float) -> pd.Timestamp:
    """UTC time at which the sun reaches the given zenith angle in the evening of `day` (a date)."""
    n = day.dayofyear
    g = 2 * np.pi / 365 * (n - 1)  # fractional year at ~noon is fine for minute accuracy
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    la = np.radians(lat)
    ha = np.degrees(np.arccos(np.cos(np.radians(zenith_deg)) / (np.cos(la) * np.cos(decl)) - np.tan(la) * np.tan(decl)))
    minutes = 720 - 4 * (lon - ha) - eqtime  # evening event: hour angle negative of morning
    return pd.Timestamp(day.date()) + pd.Timedelta(minutes=float(minutes))


def sunset_utc(day, lat, lon):
    return _sun_event(pd.Timestamp(day), lat, lon, 90.833)


def dusk_utc(day, lat, lon):
    """End of civil twilight (sun 6 degrees below the horizon)."""
    return _sun_event(pd.Timestamp(day), lat, lon, 96.0)
