import numpy as np
import pandas as pd

from p050 import calendar as C


def test_known_dates():
    assert C.spring_festival(2019) == pd.Timestamp("2019-02-05")
    assert C.spring_festival(2020) == pd.Timestamp("2020-01-25")


def test_share_sums_to_one_per_year_and_splits_correctly():
    m = pd.date_range("2016-01-01", "2016-12-01", freq="MS")
    s = C.lny_share(m)
    assert np.isclose(s.sum(), 1.0)
    # 2016 festival on 8 Feb: window 1-15 Feb lies entirely in February
    assert s[1] == 1.0 and s[0] == 0.0
    m20 = pd.date_range("2020-01-01", "2020-02-01", freq="MS")
    s20 = C.lny_share(m20)  # 25 Jan 2020: 18 Jan-1 Feb -> 14 days Jan, 1 day Feb
    assert np.allclose(s20, [14 / 15, 1 / 15])
