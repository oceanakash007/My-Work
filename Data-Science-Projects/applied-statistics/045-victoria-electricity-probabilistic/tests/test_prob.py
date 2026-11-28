import numpy as np
import pandas as pd

from p045 import prob as P


def test_pinball_median_is_half_mae():
    y = np.array([1.0, 3.0])
    qf = np.array([[2.0], [2.0]])
    assert np.allclose(P.pinball(y, qf, [0.5]), [0.5, 0.5])


def test_pinball_minimised_by_true_quantile():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20000)
    good = P.pinball(y, np.full((len(y), 1), 1.2816), [0.9]).mean()
    bad = P.pinball(y, np.full((len(y), 1), 0.5), [0.9]).mean()
    assert good < bad


def test_sort_quantiles_and_coverage():
    qf = P.sort_quantiles(np.array([[3.0, 1.0, 2.0]]))
    assert (np.diff(qf) >= 0).all()
    assert P.coverage([1, 5], np.array([0, 0]), np.array([2, 2])) == 0.5


def test_features_have_no_lookahead():
    t = pd.date_range("2014-01-01", periods=48 * 10, freq="30min")
    df = pd.DataFrame({"local": t, "Demand": np.arange(len(t), dtype=float), "Temperature": 20.0, "Holiday": False})
    F = P.features(df)
    assert F.lag_day.iloc[100] == 52 and F.lag_week.iloc[400] == 64 and F.period.iloc[3] == 3
