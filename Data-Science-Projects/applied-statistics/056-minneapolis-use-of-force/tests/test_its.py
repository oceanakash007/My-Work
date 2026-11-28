import numpy as np
import pandas as pd

from p056 import its as I


def test_incidents_collapse_rows():
    d = pd.DataFrame({"response_datetime": ["a", "a", "b"], "precinct": [1, 1, 2], "neighborhood": ["x", "x", "y"],
                      "force_type": ["Taser", "Bodily Force", "Bodily Force"], "race": ["Black", "Black", "White"]})
    i = I.incidents(d.assign(response_datetime=["2017/01/01 00:00:00"] * 2 + ["2017/01/02 00:00:00"]))
    assert len(i) == 2 and i.n_actions.tolist() == [2, 1] and i.taser.tolist() == [True, False]


def test_segmented_recovers_level_drop():
    rng = np.random.default_rng(0)
    months = pd.date_range("2016-01-01", periods=72, freq="MS")
    mu = 200 * np.where(months >= "2020-06-01", 0.5, 1.0)
    df = pd.DataFrame({"month": months, "count": rng.poisson(mu)})
    fit, m, cf, alpha = I.segmented_nb(df, "2020-06-01")
    assert abs(np.exp(fit.params["post"]) - 0.5) < 0.08


def test_gini_bounds():
    assert abs(I.gini(np.ones(10))) < 1e-12
    assert I.gini(np.r_[np.zeros(9), 1.0]) > 0.85
