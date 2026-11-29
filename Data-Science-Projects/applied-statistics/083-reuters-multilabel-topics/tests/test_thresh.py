import numpy as np

from p083.thresh import best_threshold


def test_threshold_separates():
    y = np.r_[np.zeros(90), np.ones(10)].astype(int)
    s = np.r_[np.linspace(-2, -1, 90), np.linspace(-0.5, 0.5, 10)]
    t = best_threshold(y, s)
    assert -1 <= t < -0.5
