import pandas as pd

from p039 import features as F


def test_pool_rare_uses_training_counts():
    tr = pd.Series(["a"] * 40 + ["b"] * 5)
    te = pd.Series(["a", "b", "c"])
    a, b = F.pool_rare(tr, te, 30)
    assert set(a) == {"a", "other"} and b.tolist() == ["a", "other", "other"]


def test_design_drops_post_booking_and_aligns_categories():
    raw = pd.DataFrame({c: [0, 1] for c in F.NUMS} | {c: ["x", "y"] for c in F.CATS} | {"arrival_date": ["2017-01-01", "2017-01-02"],
                                                                                         "avg_price_per_room": [1.0, 2.0]})
    d = F.prepare(raw)
    A, B, cats, nums = F.design(d, d, ["assigned_room_type", "booking_changes"], 1)
    assert "assigned_room_type" not in A and "booking_changes" not in A
    assert list(A["meal"].cat.categories) == list(B["meal"].cat.categories)
    assert "nights" in A
