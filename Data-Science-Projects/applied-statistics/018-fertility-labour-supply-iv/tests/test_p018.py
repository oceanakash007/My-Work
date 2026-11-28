import numpy as np
import pandas as pd
import pytest

from p018 import iv


def sim(n=40000, effect=-5.0, seed=0):
    rng = np.random.default_rng(seed)
    boy1 = rng.binomial(1, 0.51, n)
    boy2 = rng.binomial(1, 0.51, n)
    age = rng.integers(21, 36, n)
    u = rng.normal(size=n)                        # unobserved taste for work, confounds kids and weeks
    same = (boy1 == boy2).astype(int)
    more = (rng.random(n) < 0.3 + 0.07 * same + 0.1 * (u < 0)).astype(int)
    weeks = np.clip(20 + effect * more + 6 * u + 0.3 * (age - 28) + rng.normal(0, 5, n), 0, 52)
    raw = pd.DataFrame({"morekids": np.where(more, "yes", "no"), "gender1": np.where(boy1, "male", "female"),
                        "gender2": np.where(boy2, "male", "female"), "age": age, "afam": "no", "hispanic": "no",
                        "other": "no", "work": weeks})
    return iv.prepare(raw)


def test_prepare_instruments():
    d = sim(1000)
    assert ((d.twoboys + d.twogirls) == d.samesex).all()
    assert set(d.worked.unique()) <= {0, 1}


def test_iv_beats_ols_and_wald_matches_tsls():
    d = sim()
    ctrl = ["const", "age", "boy1"]
    r = iv.tsls(d, "weeks", ["samesex"], ctrl)
    ols = np.polyfit(d.morekids, d.weeks, 1)[0]
    assert ols < r.params["morekids"] - 0.5  # confounded: low-u women have more kids and work less
    assert r.params["morekids"] == pytest.approx(-5 * 0.95, abs=2.0)
    assert iv.wald(d, "weeks") == pytest.approx(r.params["morekids"], abs=1.0)


def test_first_stage_and_ar():
    d = sim()
    ctrl = ["const", "age", "boy1"]
    f, _ = iv.first_stage_f(d, ["samesex"], ctrl)
    assert f > 50
    lo, hi, bounded = iv.anderson_rubin(d, "weeks", "samesex", np.linspace(-15, 5, 201), ctrl)
    assert bounded and lo < -4.5 < hi


def test_complier_mean_of_constant_is_constant():
    d = sim(5000)
    assert iv.complier_means(d, "const") == pytest.approx(1.0)
