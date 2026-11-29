import numpy as np
import pandas as pd

from p076.compare import station_changes


def test_shift_detected():
    rng = np.random.default_rng(0)
    rows = []
    for y, shift in [(1950, 0.0), (2022, 2.0)]:
        for t in rng.normal(60 + shift, 10, 365):
            rows.append({"station": "A", "latitude": 40, "longitude": -90, "elevation": 100, "year": y, "tmax": t, "tmin": t - 20})
    s = station_changes(pd.DataFrame(rows), 1950, 2022, 0.9)
    assert abs(s.d_tmax.iloc[0] - 2) < 1.5 and s.hot_share.iloc[0] > 0.1
