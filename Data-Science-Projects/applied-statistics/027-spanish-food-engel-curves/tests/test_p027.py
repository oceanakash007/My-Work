import numpy as np
import pandas as pd
import pytest

from p027 import engel as E


def sim(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    size = rng.integers(1, 8, n)
    lnx = rng.normal(13.5, 0.6, n) + 0.3 * np.log(size)
    w = 0.4 - 0.12 * (lnx - 13.5) + 0.08 * np.log(size) + rng.normal(0, 0.05, n)
    return pd.DataFrame({"wfood": np.clip(w, 0.01, 0.99), "totexp": np.exp(lnx), "age": rng.integers(20, 90, n), "size": size,
                         "town": rng.integers(1, 6, n), "sex": rng.choice(["man", "woman"], n)})


def test_working_leser_recovers():
    d = E.prepare(sim())
    m = E.working_leser(d)
    assert m.params["lnx"] == pytest.approx(-0.12, abs=0.01)
    assert m.params["lnsize"] == pytest.approx(0.08, abs=0.01)


def test_engel_scale():
    # beta_lnsize / beta_lnx = -2/3  -> scale for doubling size = 2^(2/3)
    assert E.engel_scale(-0.12, 0.08, 4, 2) == pytest.approx(2 ** (2 / 3), rel=1e-6)
    assert E.engel_scale(-0.12, 0.08, 2, 2) == 1


def test_elasticity_and_robinson():
    assert E.elasticity(np.array([0.4]), np.array([-0.12]))[0] == pytest.approx(0.7)
    d = E.prepare(sim(3000, seed=1))
    _, b, g = E.robinson(d, 0.3)
    assert b["lnsize"] == pytest.approx(0.08, abs=0.015)
    slope = np.polyfit(g[:, 0], g[:, 1], 1)[0]
    assert slope == pytest.approx(-0.12, abs=0.02)
