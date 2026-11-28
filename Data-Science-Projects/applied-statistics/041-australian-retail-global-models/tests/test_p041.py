import numpy as np

from p041 import global_model as G


def test_windows_shapes_and_targets():
    y = np.log(np.arange(1, 61, dtype=float))
    m = np.tile(np.arange(1, 13), 5)
    X, Y = G.windows(y, m, 24, 12, end=47)
    # anchors 23..46, horizons limited by end
    assert X.shape[1] == 24 + 2
    t, h = 23, 1
    lv = y[t - 11:t + 1].mean()
    assert np.isclose(Y[0], y[t + h] - lv) and np.isclose(X[0, 0], y[t] - lv)
    assert (X[:, -1] + np.repeat(0, len(X)) >= 1).all()


def test_forecast_rows():
    y = np.log(np.arange(1, 49, dtype=float))
    Xf, lv = G.forecast_rows(y, np.arange(1, 13), 24, 12)
    assert Xf.shape == (12, 26) and np.isclose(lv, y[-12:].mean())
