import numpy as np

from p048 import fdm as F


def test_rwd_linear_series_exact():
    x = 2.0 + 0.5 * np.arange(10)
    assert np.allclose(F.rwd(x, 3), [7.0, 7.5, 8.0])


def test_fpca_reconstructs_rank_one():
    t = np.arange(20)[:, None]
    ages = np.arange(15, 50)
    L = np.sin(ages / 10.0)[None, :] + 0.1 * t * np.cos(ages / 7.0)[None, :]
    mu, phi, sc, var = F.fpca(L, 1)
    assert var[0] > 0.999 and np.allclose(mu + sc @ phi, L, atol=1e-8)


def test_lee_carter_extrapolates_linear_kt():
    ages = np.arange(15, 50)
    b = np.linspace(1, 2, len(ages)); b /= b.sum()
    k = -1.0 * np.arange(30)
    L = 1.0 + np.outer(k, b)
    f = F.forecast_lee_carter(L, 2)
    assert np.allclose(f, 1.0 + np.outer([-30.0, -31.0], b), atol=1e-6)


def test_smoothing_preserves_constant_and_tfr():
    ages = np.arange(15, 50).astype(float)
    L = np.full((3, len(ages)), 2.0)
    assert np.allclose(F.smooth_ages(L, ages, 1.0), 2.0)
    assert np.isclose(F.tfr(np.full(35, 50.0)), 1.75)
