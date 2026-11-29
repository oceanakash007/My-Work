import numpy as np
import pandas as pd
import pytest

from p009 import hie as H


def fake(n_people=900, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    plan_spec = [(0, 0), (25, 0), (50, 0), (95, 0), (100, 1), (0, 1)]
    for i in range(n_people):
        coins, idp = plan_spec[i % len(plan_spec)]
        site = rng.integers(1, 7)
        for yr in range(1, 4):
            price = coins / 100 if not idp else 0.5
            p_any = 0.85 - 0.25 * price
            any_ = rng.random() < p_any
            spend = rng.gamma(1.0, 250 * (1 - 0.3 * price)) if any_ else 0.0
            rows.append({"zper": i, "plan": 1, "site": site, "year": yr, "coins": coins, "idp": idp, "meddol": spend,
                         "inpdol": spend * (rng.random() < 0.05), "mdvis": rng.poisson(3 * (1 - 0.3 * price)),
                         "xage": rng.uniform(1, 60), "female": rng.integers(0, 2), "child": rng.integers(0, 2), "fchild": 0,
                         "black": rng.integers(0, 2), "linc": rng.normal(9, 1), "lfam": rng.normal(1.2, 0.4),
                         "educdec": rng.integers(8, 16), "hlthg": 0, "hlthf": 0, "hlthp": 0, "disea": rng.uniform(0, 30),
                         "physlm": 0, "mhi": rng.uniform(50, 100)})
    return pd.DataFrame(rows)


def test_plan_coding():
    d = pd.DataFrame({"coins": [0, 0, 25, 50, 95, 100], "idp": [0, 1, 0, 0, 0, 1]})
    assert list(H.plan_group(d)) == ["Free", "Individual deductible", "25%", "50%", "95%", "Individual deductible"]


def test_plan_effect_on_any_use_recovered():
    d = H.prepare(fake())
    fit = H.plan_effects(d, "any_use")
    assert fit.params["95%"] == pytest.approx(-0.25 * 0.95, abs=0.07)
    assert fit.params["25%"] == pytest.approx(-0.25 * 0.25, abs=0.07)


def test_two_part_predictions_ordered_and_close_to_truth():
    d = H.prepare(fake(1500, seed=1))
    m = H.TwoPart("gamma").fit(d)
    free, p95 = m.predict(d, "Free").mean(), m.predict(d, "95%").mean()
    assert free == pytest.approx(0.85 * 250, rel=0.12) and p95 < free
    ls = H.TwoPart("logols").fit(d)
    assert ls.predict(d, "Free").mean() == pytest.approx(free, rel=0.15)


def test_arc_elasticity():
    assert H.arc_elasticity(100, 100, 0.25, 0.95) == 0
    assert H.arc_elasticity(100, 80, 0.25, 0.95) == pytest.approx((-20 / 180) / (0.70 / 1.20))
