import numpy as np

from p059 import eb as E


def test_shrinkage_pulls_small_groups_more():
    rng = np.random.default_rng(0)
    true = rng.beta(20, 20, 400)
    n = rng.integers(5, 200, 400)
    y = rng.binomial(n, true)
    a, b = E.beta_binomial_mom(y, n)
    assert abs(a / (a + b) - 0.5) < 0.03 and 15 < a + b < 80
    s = E.shrink(y, n, a, b)
    assert np.mean((s - true) ** 2) < np.mean((y / n - true) ** 2)
