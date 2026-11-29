"""Tests guard the properties the conclusions depend on: clean data, no leakage, correct metrics."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from recsys import evaluate as ev
from recsys.data import make_synthetic_reviews, prepare, read_interactions
from recsys.models import EASE, ItemKNN, Popularity, PureSVD
from recsys.split import EvalSet, build_eval, cutoffs


def frame(rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])


def test_reader_handles_both_file_types_and_field_names(tmp_path):
    csv = tmp_path / "Cat.csv"
    csv.write_text("user_id,parent_asin,rating,timestamp\nu1,A,5.0,1600000000000\nu2,B,3.0,1600000001000\n")
    jsonl = tmp_path / "Cat.jsonl"
    recs = [{"rating": 5.0, "title": "t", "text": "x", "asin": "A1", "parent_asin": "A", "user_id": "u1",
             "sort_timestamp": 1600000000000, "verified_purchase": True, "helpful_votes": 0},
            {"rating": 3.0, "title": "t", "text": "x", "asin": "B1", "parent_asin": "B", "user_id": "u2",
             "sort_timestamp": 1600000001000, "verified_purchase": False, "helpful_votes": 2}]
    jsonl.write_text("\n".join(json.dumps(r) for r in recs))
    a, b = read_interactions(csv), read_interactions(jsonl)
    assert a["item_id"].tolist() == ["A", "B"] and a["timestamp"].tolist() == b["timestamp"].tolist()
    assert a[["user_id", "item_id"]].equals(b[["user_id", "item_id"]])


def test_prepare_dedupes_to_earliest_and_enforces_k_core():
    df = frame([("u1", "A", 5, 30), ("u1", "A", 1, 10), ("u1", "B", 4, 20),
                ("u2", "A", 5, 11), ("u2", "B", 5, 12), ("u3", "A", 5, 13), ("u3", "C", 2, 14)])
    out = prepare(df, k_core=2)
    assert out[(out.user_id == "u1") & (out.item_id == "A")]["timestamp"].tolist() == [10]
    assert "C" not in set(out.item_id) and "u3" not in set(out.user_id)     # cascade removal
    assert out.user_id.value_counts().min() >= 2 and out.item_id.value_counts().min() >= 2
    assert len(prepare(df, min_rating=4, k_core=1)) == 5      # the two low ratings are dropped


def test_synthetic_sample_survives_cleaning():
    df = make_synthetic_reviews(500, 100, seed=0).rename(columns={"parent_asin": "item_id"})
    out = prepare(df, k_core=5)
    assert len(out) > 1000 and not out.duplicated(["user_id", "item_id"]).any()


def test_cutoffs_are_ordered_and_split_is_chronological():
    df = frame([("u", f"i{t}", 5, t) for t in range(100)])
    t1, t2 = cutoffs(df, 0.8, 0.1)
    assert df.timestamp.min() < t1 < t2 <= df.timestamp.max()
    assert cutoffs(df, 0.8, 0.1, explicit=[40, 60]) == (40, 60)
    with pytest.raises(ValueError):
        cutoffs(df, 0.8, 0.1, explicit=[60, 40])


def test_eval_set_counts_new_items_and_excludes_new_users():
    history = frame([("u1", "A", 5, 1), ("u1", "B", 5, 2), ("u2", "A", 5, 3)])
    future = frame([("u1", "C", 5, 10),      # known item? no: C is new to the catalogue
                    ("u1", "A", 5, 11), ("u2", "B", 5, 12), ("u9", "A", 5, 13)])
    es = build_eval(history, future, None, 0)
    assert list(es.item_ids) == ["A", "B"] and list(es.user_ids) == ["u1", "u2"]
    assert es.n_targets.tolist() == [2, 1]                    # u1's new-item purchase still counts
    assert es.T.toarray().tolist() == [[1, 0], [0, 1]]
    assert es.stats["share_future_from_new_users"] == pytest.approx(0.25)
    assert es.stats["share_targets_on_new_items"] == pytest.approx(1 / 3)


class Fixed:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype="float32")

    def score(self, Xu):
        return self.scores[: Xu.shape[0]].copy()


def test_metrics_match_hand_calculation_and_seen_items_are_never_recommended():
    X = sparse.csr_matrix(np.array([[1, 0, 0, 0, 0]], dtype="float32"))
    T = sparse.csr_matrix(np.array([[0, 0, 1, 0, 1]], dtype="float32"))
    es = EvalSet(X, T, np.array([3]), np.array([0]), np.array(["u"]), np.arange(5), {})
    # Item 0 has the top score but is in the history, so the ranking is 1, 2, 3, 4.
    r = ev.evaluate(Fixed([[9, 8, 7, 6, 5]]), es, ks=(2, 4))
    assert r["recall@2"][0] == pytest.approx(1 / 3)           # 3 targets, one of them a new item
    assert r["recall@4"][0] == pytest.approx(2 / 3)
    d = 1 / np.log2(np.arange(2, 6))
    assert r["ndcg@2"][0] == pytest.approx(d[1] / (d[0] + d[1]))
    assert r["ndcg@4"][0] == pytest.approx((d[1] + d[3]) / (d[0] + d[1] + d[2]))
    assert r["hit@2"][0] == 1.0 and r["coverage"] == pytest.approx(2 / 5)


TOY = sparse.csr_matrix(np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]], dtype="float32"))


def test_item_knn_similarity_by_hand():
    m = ItemKNN(neighbors=3, shrink=1.0).fit(TOY)
    S = m.S.toarray()
    assert S[0, 1] == pytest.approx(2 / (np.sqrt(3 * 2) + 1))     # 2 co-purchases, counts 3 and 2
    assert S[0, 2] == pytest.approx(1 / (np.sqrt(3 * 2) + 1))
    assert S[0, 3] == 0 and np.diag(S).sum() == 0
    assert m.neighbors(1).toarray()[0].argmax() == 1 and m.neighbors(1).nnz == 4


def test_ease_matches_its_closed_form():
    m = EASE(l2=1.0, max_items=10).fit(TOY)
    G = (TOY.T @ TOY).toarray() + np.eye(4)
    P = np.linalg.inv(G)
    B = P / -np.diag(P)
    np.fill_diagonal(B, 0)
    np.testing.assert_allclose(m.B, B, atol=1e-6)
    assert m.score(TOY[:1]).shape == (1, 4)


def test_ease_restricted_to_popular_items_scores_the_rest_zero():
    m = EASE(l2=1.0, max_items=2).fit(TOY)
    assert set(m.top) == {0, 1} or set(m.top) == {0, 2}
    assert (m.score(TOY)[:, [i for i in range(4) if i not in m.top]] == 0).all()


def test_learned_models_beat_popularity_on_structured_data():
    df = prepare(make_synthetic_reviews(3000, 400, seed=1).rename(columns={"parent_asin": "item_id"}), k_core=5)
    t1, _ = cutoffs(df, 0.8, 0.1)
    es = build_eval(df[df.timestamp < t1], df[df.timestamp >= t1], None, 0)
    pop = ev.evaluate(Popularity().fit(es.X), es, ks=(10,))["ndcg@10"].mean()
    for model in (ItemKNN(50, 10.0), EASE(100.0), PureSVD(32)):
        assert ev.evaluate(model.fit(es.X), es, ks=(10,))["ndcg@10"].mean() > pop
        nb = model.neighbors(5)
        assert nb.diagonal().sum() == 0 and nb.getnnz(axis=1).max() <= 5


def test_bootstrap_helpers():
    a, b = np.array([1.0, 0.0, 1.0, 1.0] * 50), np.array([1.0, 0.0, 0.0, 1.0] * 50)
    mean, lo, hi = ev.mean_ci(a, 200, 0)
    assert lo <= mean == 0.75 <= hi
    d = ev.paired_diff_ci(a, b, 200, 0)
    assert d["lift"] == pytest.approx(0.5) and d["ci95"][0] > 0


def test_api(tmp_path, monkeypatch):
    import joblib
    from fastapi.testclient import TestClient

    from recsys import serve

    ids = np.array(["A", "B", "C", "D"])
    table = ItemKNN(neighbors=3, shrink=1.0).fit(TOY).neighbors(3)
    path = tmp_path / "model.joblib"
    joblib.dump({"neighbors": table, "item_ids": ids, "popular": np.array([0, 2, 1, 3]),
                 "model": "Item-kNN", "params": {}, "version": "test"}, path)
    monkeypatch.setattr(serve, "MODEL_PATH", str(path))
    serve.bundle.cache_clear()
    client = TestClient(serve.app)

    r = client.get("/similar/A?k=2").json()
    assert [x["item_id"] for x in r["recommendations"]] == ["B", "C"] and r["source"] == "personalised"
    r = client.post("/recommend", json={"items": ["A", "B"], "k": 3}).json()
    assert {"A", "B"}.isdisjoint(x["item_id"] for x in r["recommendations"])
    r = client.get("/similar/ZZZ?k=2").json()
    assert r["source"] == "popular_fallback" and r["unknown_items"] == ["ZZZ"]
    assert [x["item_id"] for x in r["recommendations"]] == ["A", "C"]
    assert client.post("/recommend", json={"items": [], "k": 3}).status_code == 422
    serve.bundle.cache_clear()
