import numpy as np

from p043 import intermittent as I


def test_croston_constant_demand_equals_rate():
    y = np.tile([0, 0, 6.0], 40)  # demand 6 every 3 periods -> rate 2
    assert np.isclose(I.croston(y, 3, 0.1)[0], 2.0, atol=0.05)
    assert np.isclose(I.croston(y, 3, 0.1, "sba")[0], 2.0 * 0.95, atol=0.05)


def test_tsb_decays_after_obsolescence():
    y = np.r_[np.tile([5.0, 0], 30), np.zeros(40)]
    assert I.tsb(y, 1, 0.1, 0.1)[0] < 0.1 * I.croston(y, 1, 0.1)[0]


def test_zero_series():
    assert (I.croston(np.zeros(10), 4) == 0).all() and (I.tsb(np.zeros(10), 4) == 0).all()


def test_classification():
    rng = np.random.default_rng(1)
    smooth = rng.normal(100, 10, 120).clip(1)
    lumpy = np.where(rng.random(120) < 0.2, rng.lognormal(3, 1.5, 120), 0)
    assert I.classify(smooth)[0] == "smooth"
    assert I.classify(lumpy)[0] == "lumpy"


def test_ses_opt_picks_high_alpha_for_random_walk():
    rng = np.random.default_rng(2)
    rw = np.cumsum(rng.normal(size=300)) + 50
    assert I.ses_opt(rw, 1, [0.05, 0.5, 0.9])[1] >= 0.5


def test_errors_bias_sign():
    e = I.errors([1, 1], [3, 3], np.array([0, 1, 0, 1.0]))
    assert e["sbias"] > 0 and np.isclose(e["mase"], 2.0)
