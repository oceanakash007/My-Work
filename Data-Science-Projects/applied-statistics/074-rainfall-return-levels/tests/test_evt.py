import numpy as np
from scipy import stats

from p074 import evt as E


def test_gpd_fit_and_return_level():
    rng = np.random.default_rng(0)
    exc = stats.genpareto.rvs(0.2, scale=5, size=20000, random_state=rng)
    xi, s = E.fit_gpd(exc)
    assert abs(xi - 0.2) < 0.03 and abs(s - 5) < 0.2
    # rate 1/yr: T=1 gives the threshold itself
    assert np.isclose(E.gpd_return_level(10, 5, 0.2, 1.0, 1.0), 10)


def test_decluster():
    x = np.array([0, 5, 6, 0, 0, 7, 0, 8, 0])
    peaks = E.decluster_runs(x, 4, r=1)
    assert sorted(peaks.tolist()) == [6, 7, 8]
