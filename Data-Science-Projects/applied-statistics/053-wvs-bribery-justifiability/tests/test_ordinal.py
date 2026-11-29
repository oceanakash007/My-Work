import numpy as np

from p053 import ordinal as O


def test_dominance_detects_shift_and_crossing():
    rng = np.random.default_rng(0)
    a = rng.choice(np.arange(1, 6), 5000, p=[.5, .2, .1, .1, .1])
    b = rng.choice(np.arange(1, 6), 5000, p=[.3, .2, .2, .15, .15])       # b dominates a
    c = rng.choice(np.arange(1, 6), 5000, p=[.65, .0, .0, .0, .35])       # crosses a
    y = np.r_[a, b, c]; g = np.repeat([0, 1, 2], 5000)
    labs, n, F = O.cdf_table(y, g, 5)
    D = O.dominance(F, n)
    assert D[1, 0] == 1 and D[0, 1] == -1
    assert D[0, 2] == 0


def test_power_rescoring_can_reverse_means_only_without_dominance():
    # group 0: mass at middle; group 1: mostly bottom with a few at the top
    y = np.r_[np.full(100, 3), np.r_[np.full(70, 1), np.full(30, 5)]].astype(float)
    g = np.repeat([0, 1], 100)
    labs = np.array([0, 1])
    lo = O.means_under_power(y, g, labs, 0.25, 5)
    hi = O.means_under_power(y, g, labs, 4.0, 5)
    assert (lo[0] > lo[1]) and (hi[0] < hi[1])
