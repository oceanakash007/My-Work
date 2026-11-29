import numpy as np

from p063 import crossed as C


def sim(seed=0):
    rng = np.random.default_rng(seed)
    nA, nB, N = 600, 150, 20000
    a = rng.integers(0, nA, N)
    b = rng.integers(0, nB, N)
    ua, ub = rng.normal(0, 0.6, nA), rng.normal(0, 0.4, nB)
    y = 3 + ua[a] + ub[b] + rng.normal(0, 1.0, N)
    return y, a, b, ua, ub


def test_moments_recover_components():
    y, a, b, ua, ub = sim()
    m = C.moments(y, a, b)
    assert abs(m["sa2"] - 0.36) < 0.06 and abs(m["sb2"] - 0.16) < 0.06 and abs(m["se2"] - 1.0) < 0.05


def test_backfit_effects_track_truth():
    y, a, b, ua, ub = sim(1)
    m = C.moments(y, a, b)
    mu, ea, eb, _ = C.backfit(y, a, b, m["sa2"], m["sb2"], m["se2"])
    assert np.corrcoef(eb.u.sort_index().to_numpy(), ub[np.sort(np.unique(b))])[0, 1] > 0.9
