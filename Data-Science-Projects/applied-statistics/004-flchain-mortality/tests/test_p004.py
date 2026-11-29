import numpy as np
import pandas as pd
import pytest

from p004 import analysis as A


def raw(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(50, 95, n)
    kappa = rng.lognormal(0.2, 0.4, n)
    lam = rng.lognormal(0.4, 0.4, n)
    flc = kappa + lam
    lp = 0.07 * (age - 65) + 0.6 * np.log2(flc / np.median(flc))
    t = rng.exponential(6000 * np.exp(-lp))
    c = rng.uniform(1000, 5000, n)
    grp = pd.qcut(flc, 10, labels=False) + 1
    return pd.DataFrame({"age": age, "sex": rng.choice(["F", "M"], n), "sample.yr": 1996, "kappa": kappa,
                         "lambda": lam, "flc.grp": grp, "creatinine": np.where(rng.random(n) < 0.2, np.nan, rng.lognormal(0, 0.2, n)),
                         "mgus": 0, "futime": np.round(np.minimum(t, c)), "death": (t <= c).astype(int),
                         "chapter": np.where(t <= c, rng.choice(["Circulatory", "Neoplasms", "Mental"], n), None)})


def test_prepare():
    r = raw()
    r.loc[0, "futime"] = 0
    d = A.prepare(r)
    assert d.loc[0, "time"] == 0.5
    assert np.allclose(d.flc, r.kappa + r["lambda"]) and np.allclose(d.log2_flc, np.log2(d.flc))
    assert set(d.cause) <= {"Alive", "Circulatory", "Neoplasms", "Respiratory", "Other"}
    assert (d.loc[r.chapter == "Mental", "cause"] == "Other").all()
    assert d.top_decile.sum() == (r["flc.grp"] == 10).sum()


def test_cox_recovers_flc_effect_and_spline_is_near_linear():
    d = A.prepare(raw(4000))
    d["log_creat"] = d["log_creat"].fillna(0)
    age_sp = A.SplineBasis(d.age, 4, "age")
    flc_sp = A.SplineBasis(d.log2_flc, 4, "flc")
    f = A.cox(A.design(d, age_sp, "linear"), d.time, d.event)
    assert f.params_["log2_flc"] == pytest.approx(0.6, abs=0.12)
    spl = A.cox(A.design(d, age_sp, "spline", flc_sp), d.time, d.event)
    stat, df, p = A.lr_test(spl, f)
    assert df == 2 and p > 0.001                        # truly linear effect: no strong evidence of nonlinearity
    grid = np.array([d.log2_flc.median() + 0.5])          # half a doubling, inside the bulk of the data
    c = A.spline_curve(spl, flc_sp, grid, ref=float(d.log2_flc.median()))
    assert c.hr.iloc[0] == pytest.approx(2 ** 0.3, rel=0.12) and c.lo.iloc[0] < c.hr.iloc[0] < c.hi.iloc[0]


def test_spline_curve_is_one_at_reference():
    d = A.prepare(raw(800))
    d["log_creat"] = d["log_creat"].fillna(0)
    age_sp, flc_sp = A.SplineBasis(d.age, 4, "age"), A.SplineBasis(d.log2_flc, 4, "flc")
    spl = A.cox(A.design(d, age_sp, "spline", flc_sp), d.time, d.event)
    ref = float(d.log2_flc.median())
    c = A.spline_curve(spl, flc_sp, np.array([ref]), ref)
    assert c.hr.iloc[0] == pytest.approx(1.0) and c.lo.iloc[0] == pytest.approx(1.0)


def test_imputation_fills_only_missing():
    d = A.prepare(raw(600))
    out = A.impute(d, 0)
    obs = d.log_creat.notna()
    assert out.log_creat.notna().all() and np.allclose(out.log_creat[obs], d.log_creat[obs])


def test_rubin_matches_simple_case():
    b, lo, hi = A.rubin(np.array([0.5, 0.5]), np.array([0.01, 0.01]))
    assert b == 0.5 and hi - lo == pytest.approx(2 * 1.96 * 0.1, rel=0.01)
