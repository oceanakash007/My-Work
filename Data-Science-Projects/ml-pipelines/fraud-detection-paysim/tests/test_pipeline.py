"""Tests guard the properties the conclusions depend on: no leakage, correct costs."""
import numpy as np
import pandas as pd
import pytest

from fraud import evaluate as ev
from fraud.data import COLUMNS, make_synthetic_paysim, validate
from fraud.features import FEATURE_SETS, POST_ONLY, add_history_features, build_features
from fraud.split import time_split


@pytest.fixture(scope="module")
def df():
    return make_synthetic_paysim(20_000, seed=0)


def test_synthetic_sample_matches_schema(df):
    assert list(df.columns) == COLUMNS
    validate(df)
    assert 0 < df["isFraud"].mean() < 0.05
    assert set(df.loc[df["isFraud"] == 1, "type"]) <= {"TRANSFER", "CASH_OUT"}


def test_history_uses_only_strictly_earlier_steps():
    toy = pd.DataFrame({
        "step": [1, 1, 2, 2, 3], "amount": [10.0, 20.0, 5.0, 7.0, 1.0],
        "nameOrig": ["a", "b", "a", "c", "a"], "nameDest": ["x", "x", "x", "y", "x"],
    })
    out = add_history_features(toy)
    # Two same-hour rows to "x" must not see each other.
    assert out["dest_prior_count"].tolist() == [0, 0, 2, 0, 3]
    assert out["dest_prior_amount"].tolist() == [0.0, 0.0, 30.0, 0.0, 35.0]
    assert out["orig_prior_count"].tolist() == [0, 0, 1, 0, 2]


def test_history_is_unchanged_by_future_rows(df):
    """Appending later transactions must not alter features of earlier ones."""
    early = df[df["step"] <= 300]
    full = add_history_features(df)
    part = add_history_features(early)
    cols = ["dest_prior_count", "dest_prior_amount", "orig_prior_count", "orig_prior_amount"]
    pd.testing.assert_frame_equal(full.loc[early.index, cols], part[cols])


def test_pre_auth_features_ignore_post_transaction_balances(df):
    assert not set(POST_ONLY) & set(FEATURE_SETS["pre_auth"])
    tampered = df.assign(newbalanceOrig=-1.0, newbalanceDest=-1.0, isFraud=0, isFlaggedFraud=0)
    pd.testing.assert_frame_equal(build_features(df, "pre_auth"), build_features(tampered, "pre_auth"))


def test_time_split_is_chronological_and_exhaustive(df):
    m = time_split(df, 0.6, 0.2)
    step = df["step"].to_numpy()
    assert step[m["train"]].max() < step[m["val"]].min()
    assert step[m["val"]].max() < step[m["test"]].min()
    assert (m["train"].astype(int) + m["val"] + m["test"] == 1).all()


def test_cost_curve_matches_brute_force():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.round(rng.random(500), 2)            # rounding forces tied scores
    amount = rng.uniform(1, 1000, 500)
    thresholds, costs = ev.cost_curve(y, p, amount, fp_cost=5.0)
    for t, c in zip(thresholds, costs):
        assert c == pytest.approx(ev.cost_at(y, p, amount, 5.0, t)["total_cost"])
    best = ev.pick_threshold(y, p, amount, 5.0)
    brute = min(ev.cost_at(y, p, amount, 5.0, t)["total_cost"] for t in np.append(np.unique(p), np.inf))
    assert ev.cost_at(y, p, amount, 5.0, best)["total_cost"] == pytest.approx(brute)


def test_scoring_api(df, tmp_path, monkeypatch):
    import joblib
    import lightgbm as lgb
    from fastapi.testclient import TestClient

    from fraud import serve

    X = build_features(df, "pre_auth")
    model = lgb.LGBMClassifier(n_estimators=20, verbose=-1).fit(X, df["isFraud"])
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "feature_set": "pre_auth", "features": list(X.columns),
                 "threshold": 0.5, "version": "test"}, path)
    monkeypatch.setattr(serve, "MODEL_PATH", str(path))
    serve.bundle.cache_clear()
    client = TestClient(serve.app)

    body = {"step": 3, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C1", "nameDest": "C2",
            "oldbalanceOrg": 5000.0, "oldbalanceDest": 0.0}
    r = client.post("/score", json=body)
    assert r.status_code == 200 and 0.0 <= r.json()["fraud_score"] <= 1.0
    # Offline and online feature code must agree.
    row = pd.DataFrame([{**body, "dest_prior_count": 0, "dest_prior_amount": 0,
                         "orig_prior_count": 0, "orig_prior_amount": 0}])
    offline = model.predict_proba(build_features(row, "pre_auth"))[:, 1][0]
    assert r.json()["fraud_score"] == pytest.approx(float(offline))
    # Post-transaction fields are not part of the contract; bad input is rejected.
    assert client.post("/score", json={**body, "amount": -1}).status_code == 422
    serve.bundle.cache_clear()
