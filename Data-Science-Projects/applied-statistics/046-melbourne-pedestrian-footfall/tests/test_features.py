import numpy as np
import pandas as pd

from p046 import features as F


def toy():
    t = pd.date_range("2015-12-20", periods=24 * 40, freq="h")
    d = pd.DataFrame({"local": t, "Sensor": "A", "Count": np.arange(len(t), dtype=float)})
    return d.drop(index=[5, 6, 7])  # a gap


def test_complete_grid_restores_gaps():
    g = F.complete_grid(toy())
    assert len(g) == 24 * 40 and g.Count.isna().sum() == 3


def test_lags_are_clock_based_and_holidays_flagged():
    g = F.add_features(F.complete_grid(toy()), [2015, 2016])
    row = g[g.local == pd.Timestamp("2016-01-01 10:00")].iloc[0]
    assert row.holiday == 1 and row.xmas_period == 1
    assert row.lag_week == row.Count - 168
    late = g[g.local == pd.Timestamp("2016-01-25 10:00")].iloc[0]
    assert np.isclose(late.mean4, late.Count - 168 * 2.5)
