import numpy as np
import pandas as pd
import pytest

from p007 import models as M


def raw(n_comm=60, per=60, seed=0, within=-0.15, between=0.4):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_comm):
        cmean = rng.normal(2.6, 0.4)
        b = rng.normal(0, 0.5) + between * (cmean - 2.6)
        for _ in range(per):
            hh = cmean + rng.normal(0, 0.4)
            ill = rng.poisson(0.6)
            mu = np.exp(-1.3 + 0.55 * ill + within * (hh - cmean) + b)
            rows.append({"pharvis": rng.poisson(mu), "lnhhexp": hh, "age": np.log(rng.uniform(5, 80)),
                         "sex": rng.choice(["male", "female"]), "married": rng.integers(0, 2), "educ": rng.integers(0, 8),
                         "illness": ill, "injury": int(rng.random() < 0.01), "illdays": rng.poisson(3),
                         "actdays": rng.poisson(0.1), "insurance": int(rng.random() < 0.2), "commune": c + 1})
    return pd.DataFrame(rows)


def test_prepare_back_transforms_age():
    r = raw(5, 10)
    d = M.prepare(r)
    assert np.allclose(d.age_years, np.exp(r.age)) and set(d.female.unique()) <= {0.0, 1.0}


def test_mundlak_separates_opposite_within_and_between_effects():
    d = M.prepare(raw())
    mk = M.mundlak(d)
    within = mk.params["lnhhexp"]
    between = within + mk.params["lnhhexp_cmean"]
    assert within == pytest.approx(-0.15, abs=0.12)
    assert between > 0.1


def test_fixed_effects_recovers_within_effect():
    d = M.prepare(raw(seed=1))
    fe = M.fixed_effects_poisson(d)
    assert fe.params["lnhhexp"] == pytest.approx(-0.15, abs=0.12)
    assert fe.params["illness"] == pytest.approx(0.55, abs=0.08)


def test_cluster_se_larger_than_naive_with_commune_effects():
    d = M.prepare(raw(seed=2))
    assert M.poisson(d, True).bse["lnhhexp"] > M.poisson(d, False).bse["lnhhexp"]


def test_random_intercept_sigma_and_expected_frequencies():
    d = M.prepare(raw(seed=3, between=0.0))
    ri = M.PoissonRandomIntercept(20).fit(d)
    assert ri.sigma == pytest.approx(0.5, abs=0.15)
    mu = np.full(1000, 0.5)
    e = M.expected_count_frequencies(mu, 4)
    assert e.sum() == pytest.approx(1000) and e[0] == pytest.approx(1000 * np.exp(-0.5))
