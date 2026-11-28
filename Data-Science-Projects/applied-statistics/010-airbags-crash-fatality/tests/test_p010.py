import numpy as np
import pandas as pd
import pytest

from p010 import analysis as A


def fake(n=6000, seed=0, true_or=0.7):
    rng = np.random.default_rng(seed)
    vy = rng.integers(1985, 2003, n)
    airbag = (rng.random(n) < np.clip((vy - 1987) / 10, 0.02, 0.98)).astype(int)
    speed = rng.choice(["1-9km/h", "10-24", "25-39", "40-54", "55+"], n, p=[0.05, 0.45, 0.3, 0.12, 0.08])
    sp = pd.Series(speed).map({"1-9km/h": 0, "10-24": 1, "25-39": 2, "40-54": 3, "55+": 4}).to_numpy()
    belted = rng.random(n) < 0.75
    eta = -6 + 0.9 * sp - 1.0 * belted + np.log(true_or) * airbag - 0.03 * (vy - 1994)
    dead = rng.random(n) < 1 / (1 + np.exp(-eta))
    return pd.DataFrame({"dvcat": speed, "weight": rng.uniform(1, 50, n), "dead": np.where(dead, "dead", "alive"),
                         "airbag": np.where(airbag, "airbag", "none"), "seatbelt": np.where(belted, "belted", "none"),
                         "frontal": rng.integers(0, 2, n), "sex": rng.choice(["f", "m"], n), "ageOFocc": rng.integers(16, 90, n),
                         "yearacc": 2000, "yearVeh": vy.astype(float), "abcat": "x", "occRole": rng.choice(["driver", "pass"], n),
                         "deploy": airbag * (rng.random(n) < 0.5), "injSeverity": 1.0,
                         "caseid": [f"{rng.integers(1, 30)}:{i}:1" for i in range(n)]})


def test_prepare_and_psu():
    d = A.prepare(fake(200))
    assert set(d.dead.unique()) <= {0, 1} and d.psu.str.isnumeric().all()


def test_full_adjustment_recovers_or():
    d = A.prepare(fake(40000, seed=1))
    f = A.weighted_logit(d, A.design(d, A.ADJUSTMENTS["+ vehicle model year"]), weights=np.ones(len(d)))
    o, lo, hi = A.or_ci(f)
    assert lo < 0.7 < hi


def test_e_value_and_kish():
    assert A.e_value(1.0) == 1.0
    assert A.e_value(2.0) == pytest.approx(2 + np.sqrt(2))
    assert A.e_value(0.5) == pytest.approx(A.e_value(2.0))
    assert A.kish_deff(np.ones(10)) == pytest.approx(1.0)
    assert A.kish_deff(np.array([1, 1, 1, 10.0])) > 2


def test_overlap_years_excludes_deterministic_years():
    d = A.prepare(fake(30000, seed=2))
    yrs = A.overlap_years(d)
    assert 1985 not in yrs and 2002 not in yrs and len(yrs) >= 3
