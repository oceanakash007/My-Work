import numpy as np

from p077.vb import fit_vb, vb


def test_recovers_parameters():
    t = np.arange(1, 200)
    L = vb(t, 400, 0.008, -10) + np.random.default_rng(0).normal(0, 1, len(t))
    f = fit_vb(t, L)
    assert abs(f["linf"] - 400) / 400 < 0.1 and abs(f["k"] - 0.008) < 0.002 and f["rmse"] < 1.5
