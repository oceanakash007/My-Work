import numpy as np
import pandas as pd
import pytest

from p030 import panel as Pn


def test_weighted_demean_three_way():
    rng = np.random.default_rng(0)
    n_s, n_t, n_a = 20, 8, 2
    rows = [(s, t, a) for s in range(n_s) for t in range(n_t) for a in range(n_a)]
    d = pd.DataFrame(rows, columns=["s", "t", "a"])
    d["st"] = d.s * 100 + d.t
    d["sa"] = d.s * 10 + d.a
    d["ta"] = d.t * 10 + d.a
    treat = (d.s < 5) & (d.a == 0) & (d.t >= 4)
    d["x"] = treat.astype(float)
    d["y"] = rng.normal(size=n_s)[d.s] + rng.normal(size=n_t)[d.t] + 0.5 * d.a + rng.normal(size=len(d))[0] - 0.7 * d.x + rng.normal(0, 0.1, len(d))
    D = Pn.demean(d, ["y", "x"], ["st", "sa", "ta"], weights=rng.uniform(1, 3, len(d)))
    b, se, _ = Pn.ols_cluster(D.y, D[["x"]], d.s)
    assert b[0] == pytest.approx(-0.7, abs=0.05)
