import pandas as pd

from p072.features import make


def test_lags_and_range():
    d = pd.DataFrame({"date": ["2012-01-02", "2012-01-01"], "precipitation": [1.0, 0.0], "temp_max": [10.0, 8.0],
                      "temp_min": [2.0, 1.0], "wind": [3.0, 4.0]})
    X = make(d)
    row = X.loc[0]  # 2012-01-02 after sorting by date
    assert row.precip_lag == 0.0 and row.range == 8.0 and row.wet == 1
