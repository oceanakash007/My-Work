import numpy as np
import pandas as pd

from p062 import va as V


def test_blups_correlate_with_true_effects():
    rng = np.random.default_rng(0)
    u = rng.normal(0, 0.5, 100)
    n = rng.integers(5, 40, 100)
    rows = [{"school": j, "y": u[j] + rng.normal()} for j in range(100) for _ in range(n[j])]
    df = pd.DataFrame(rows)
    fit, eff, tau2, s2 = V.school_effects(df, "y ~ 1")
    assert abs(tau2 - 0.25) < 0.12 and abs(s2 - 1) < 0.1
    assert np.corrcoef(eff.sort_index().u, u)[0, 1] > 0.8
    assert (eff.sd > 0).all()
