import numpy as np
import pandas as pd

from p073.anom import climatology


def test_recovers_seasonal_cycle():
    dates = pd.Series(pd.date_range("1950-01-01", "1959-12-31"))
    true = 60 + 20 * np.sin(2 * np.pi * (dates.dt.dayofyear - 100) / 365.25)
    x = pd.Series(true + np.random.default_rng(0).normal(0, 3, len(dates)))
    c = climatology(dates, x, pd.Series(np.ones(len(dates), bool)))
    assert np.max(np.abs(c - true)) < 1.0
