import numpy as np
import pandas as pd

from p071.tracks import build


def test_past_features_and_future_target():
    d = pd.DataFrame({"name": "X", "year": 2000, "month": 8, "day": [1, 1, 1, 1, 2, 2], "hour": [0, 6, 12, 18, 0, 6],
                      "lat": 20.0, "long": -60.0, "wind": [30, 35, 40, 50, 60, 65], "pressure": 1000})
    f = build(d).set_index("time")
    r = f.loc["2000-08-01 06:00"]
    assert r.dw6 == 5 and np.isnan(r.dw12) and r.target == 30
    assert np.isnan(f.loc["2000-08-01 12:00"].target)
