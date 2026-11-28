import numpy as np

from p049 import models as M


def cycle(n=250, period=11.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 7 + 4 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.3, n)


def test_harmonic_and_ar_beat_climatology_on_cycle():
    z = cycle()
    tr, te = z[:-11], z[-11:]
    clim = np.mean(np.abs(M.climatology(tr, 11) - te))
    assert np.mean(np.abs(M.harmonic(tr, 11, 11.0) - te)) < 0.5 * clim
    f, p = M.ar_aic(tr, 11, 12)
    assert np.mean(np.abs(f - te)) < clim


def test_analog_exact_on_periodic():
    z = np.tile(np.arange(10.0), 30)
    assert np.allclose(M.analog(z, 5, 10, 3), np.arange(5.0))


def test_nnar_shape_and_back_transform():
    z = cycle(120)
    f = M.nnar(z, 4, 5, 4, 2, 0)
    assert f.shape == (4,) and np.all(np.isfinite(f))
    assert M.back(np.array([-1.0, 3.0])).tolist() == [0.0, 9.0]
