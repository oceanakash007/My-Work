"""The point-in-time join, on hand-built frames.

These tests use tiny frames written inline rather than the synthetic dataset,
because the dataset's job is to be realistic and a unit test's job is to be
unambiguous. Every expected value here can be checked by reading the four rows
above it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from fstore.models import Feature, FeatureView, LeakageError, ValueType
from fstore.offline.asof import asof_join, naive_join, prepare_features


def view(ttl: timedelta | None = timedelta(days=10), created: str = "created_at") -> FeatureView:
    return FeatureView(
        name="scores",
        entity="merchant",
        features=(Feature(name="score", dtype=ValueType.FLOAT),),
        source="scores.parquet",
        created_time_column=created,
        ttl=ttl,
    )


def frame(rows: list[tuple[str, str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "merchant_id": key,
                "event_time": pd.Timestamp(event, tz="UTC"),
                "created_at": pd.Timestamp(created, tz="UTC"),
                "score": score,
            }
            for key, event, created, score in rows
        ]
    )


def spine(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame([{"merchant_id": key, "as_of": pd.Timestamp(as_of, tz="UTC")} for key, as_of in rows])


def run(
    features: pd.DataFrame, at: list[tuple[str, str]], definition: FeatureView | None = None
) -> list[Any]:
    definition = definition or view()
    prepared = prepare_features(features, definition, "merchant_id")
    result = asof_join(spine(at), prepared, definition, "merchant_id")
    return [None if pd.isna(value) else value for value in result.frame["scores:score"]]


# -- condition 1: the event had happened ---------------------------------------------- #


def test_a_future_event_is_not_used() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1), ("m1", "2026-03-10", "2026-03-10", 0.9)])
    assert run(values, [("m1", "2026-03-05T00:00:00")]) == [0.1]


def test_an_event_exactly_at_the_instant_is_used() -> None:
    """Inclusive, and tested rather than left to whichever operator was typed."""
    values = frame([("m1", "2026-03-05T12:00:00", "2026-03-05T12:00:00", 0.4)])
    assert run(values, [("m1", "2026-03-05T12:00:00")]) == [0.4]
    assert run(values, [("m1", "2026-03-05T11:59:59")]) == [None]


# -- condition 2: we could have known it ----------------------------------------------- #


def test_a_row_that_had_not_arrived_is_not_used() -> None:
    """The condition the whole repository exists for."""
    values = frame(
        [
            ("m1", "2026-03-01", "2026-03-02", 0.1),
            # Describes the 5th, arrived on the 8th.
            ("m1", "2026-03-05", "2026-03-08", 0.9),
        ]
    )
    assert run(values, [("m1", "2026-03-06T00:00:00")]) == [0.1], "the 5th's row arrives on the 8th"
    assert run(values, [("m1", "2026-03-08T00:00:00")]) == [0.9]


def test_the_naive_join_uses_it_and_is_kept_to_prove_the_difference() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-02", 0.1), ("m1", "2026-03-05", "2026-03-08", 0.9)])
    definition = view()
    prepared = prepare_features(values, definition, "merchant_id")
    naive = naive_join(spine([("m1", "2026-03-06T00:00:00")]), prepared, definition, "merchant_id")
    assert naive["scores:score"].iloc[0] == 0.9, (
        "the naive join is *supposed* to be wrong here; if this ever passes with 0.1 "
        "then the demonstration in scripts/leakage_demo.py has stopped demonstrating anything"
    )


# -- condition 3: it had not expired ---------------------------------------------------- #


def test_a_value_older_than_the_ttl_is_missing_not_stale() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1)])
    assert run(values, [("m1", "2026-03-05T00:00:00")], view(ttl=timedelta(days=10))) == [0.1]
    assert run(values, [("m1", "2026-03-20T00:00:00")], view(ttl=timedelta(days=10))) == [None]


def test_no_ttl_means_no_expiry() -> None:
    values = frame([("m1", "2020-01-01", "2020-01-01", 0.1)])
    assert run(values, [("m1", "2026-03-20T00:00:00")], view(ttl=None)) == [0.1]


# -- the tie-break: the restatement rule ------------------------------------------------ #


def test_the_later_statement_about_one_moment_wins() -> None:
    values = frame(
        [
            ("m1", "2026-03-05", "2026-03-06", 0.10),
            ("m1", "2026-03-05", "2026-03-12", 0.66),  # a restatement
        ]
    )
    assert run(values, [("m1", "2026-03-08T00:00:00")]) == [0.10], "before the correction arrived"
    assert run(values, [("m1", "2026-03-13T00:00:00")]) == [0.66], "after it arrived"


def test_a_restatement_does_not_leak_backwards() -> None:
    """The same event, read at an instant between the two statements.

    A store keyed on event_time alone returns 0.66 here — six days early — and
    every training row from that week is wrong in a way no metric would show.
    """
    values = frame([("m1", "2026-03-05", "2026-03-06", 0.10), ("m1", "2026-03-05", "2026-03-12", 0.66)])
    assert run(values, [("m1", "2026-03-11T23:59:59")]) == [0.10]


def test_two_contradicting_rows_at_one_instant_are_refused() -> None:
    """Refused, not tie-broken. This test began life asserting determinism.

    It failed: reversing the frame changed the answer, because the only thing
    separating two rows that agree on the key and on *both* timestamps was their
    position in the file. The fix is not a cleverer tie-break — any rule would be
    invented rather than read from the data, and picking by file order means a
    compaction job that rewrites a partition silently changes a training set. So
    the join says what disagrees and stops.
    """
    values = frame([("m1", "2026-03-05", "2026-03-06", 0.1), ("m1", "2026-03-05", "2026-03-06", 0.2)])
    with pytest.raises(ValueError, match="cannot say which of them is later"):
        run(values, [("m1", "2026-03-07T00:00:00")])


def test_an_exact_duplicate_row_is_harmless() -> None:
    """Identical in every column, so the ambiguity above does not arise."""
    values = frame([("m1", "2026-03-05", "2026-03-06", 0.1), ("m1", "2026-03-05", "2026-03-06", 0.1)])
    assert run(values, [("m1", "2026-03-07T00:00:00")]) == [0.1]


# -- the three reasons for a missing value ---------------------------------------------- #


def test_absent_expired_and_unknowable_are_counted_separately() -> None:
    """Three nulls, three diagnoses, three different teams."""
    values = frame(
        [
            ("m1", "2026-03-01", "2026-03-02", 0.1),  # will be expired
            ("m2", "2026-03-18", "2026-03-25", 0.5),  # will be unknowable
        ]
    )
    definition = view(ttl=timedelta(days=5))
    prepared = prepare_features(values, definition, "merchant_id")
    result = asof_join(
        spine([("m1", "2026-03-20T00:00:00"), ("m2", "2026-03-20T00:00:00"), ("m3", "2026-03-20T00:00:00")]),
        prepared,
        definition,
        "merchant_id",
    )
    assert result.expired["score"] == 1
    assert result.unknowable["score"] == 1
    assert result.absent["score"] == 1


def test_latency_beats_expiry_when_both_apply() -> None:
    """The documented precedence, pinned.

    A row inside the TTL window exists but has not arrived; the newest arrived row
    has expired. Both labels are true, and the rule says latency — because latency
    is the cause and the pipeline is the remedy. Left to the order of two `if`s
    this flips silently.
    """
    values = frame(
        [
            ("m1", "2026-03-01", "2026-03-01", 0.1),  # arrived, expired
            ("m1", "2026-03-19", "2026-03-30", 0.9),  # in range, not arrived
        ]
    )
    definition = view(ttl=timedelta(days=5))
    result = asof_join(
        spine([("m1", "2026-03-20T00:00:00")]),
        prepare_features(values, definition, "merchant_id"),
        definition,
        "merchant_id",
    )
    assert result.unknowable["score"] == 1
    assert result.expired["score"] == 0


# -- the audit -------------------------------------------------------------------------- #


def test_the_audit_refuses_a_leaking_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The audit reads the output, so it catches a bug it does not share.

    The interesting failure is not corrupted *data* — it is a corrupted *choice*:
    someone changes the index arithmetic, every test passes because every test used
    well-behaved rows, and the join starts returning a row it should have rejected.
    So the break here is to `_pick`, which is where such a bug would live, and the
    audit has to notice without sharing a line of code with it.
    """
    values = frame([("m1", "2026-03-05", "2026-03-20", 0.9)])
    definition = view()
    prepared = prepare_features(values, definition, "merchant_id")
    assert pd.isna(
        asof_join(spine([("m1", "2026-03-06T00:00:00")]), prepared, definition, "merchant_id")
        .frame["scores:score"]
        .iloc[0]
    ), "not knowable on the 6th"

    from fstore.offline import asof as module  # noqa: PLC0415

    monkeypatch.setattr(module, "_pick", lambda *_: (0, "ok"))
    with pytest.raises(LeakageError, match="had not arrived yet"):
        asof_join(
            spine([("m1", "2026-03-06T00:00:00")]),
            prepared,
            definition,
            "merchant_id",
            refuse_leakage=True,
        )


def test_the_audit_can_be_turned_off_and_says_nothing_when_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Because the gate measures leakage from the output, not from this switch.

    If turning the audit off also hid the leak from the gate, the switch would be
    a way to make a broken build green.
    """
    values = frame([("m1", "2026-03-05", "2026-03-20", 0.9)])
    definition = view()
    prepared = prepare_features(values, definition, "merchant_id")

    from fstore.offline import asof as module  # noqa: PLC0415

    monkeypatch.setattr(module, "_pick", lambda *_: (0, "ok"))
    result = asof_join(
        spine([("m1", "2026-03-06T00:00:00")]), prepared, definition, "merchant_id", refuse_leakage=False
    )
    assert result.frame["scores:score"].iloc[0] == 0.9


# -- timestamps ------------------------------------------------------------------------- #


def test_a_naive_timestamp_is_refused() -> None:
    """Rather than localised on a guess.

    Two naive timestamps from different sources compare successfully and wrongly
    when one was written in local time, and this whole module does nothing but
    compare instants.
    """
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1)])
    values["event_time"] = values["event_time"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="no timezone"):
        prepare_features(values, view(), "merchant_id")


def test_a_source_without_created_time_is_refused_by_default() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1)]).drop(columns=["created_at"])
    with pytest.raises(ValueError, match="strict_bitemporal"):
        prepare_features(values, view(), "merchant_id", strict_bitemporal=True)


def test_a_source_without_created_time_is_allowed_when_asked_knowingly() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1)]).drop(columns=["created_at"])
    prepared = prepare_features(values, view(), "merchant_id", strict_bitemporal=False)
    assert (prepared["created_at"] == prepared["event_time"]).all()


def test_a_missing_as_of_column_is_refused() -> None:
    values = frame([("m1", "2026-03-01", "2026-03-01", 0.1)])
    definition = view()
    prepared = prepare_features(values, definition, "merchant_id")
    with pytest.raises(ValueError, match="as-of column"):
        asof_join(pd.DataFrame({"merchant_id": ["m1"]}), prepared, definition, "merchant_id")


def test_utc_conversion_does_not_shift_the_instant() -> None:
    """A tz-aware timestamp in another zone is the same instant, not another one."""
    values = frame([("m1", "2026-03-05T12:00:00", "2026-03-05T12:00:00", 0.4)])
    prepared = prepare_features(values, view(), "merchant_id")
    other_zone = pd.DataFrame(
        {
            "merchant_id": ["m1"],
            # 08:00 in New York on that date is 12:00 UTC: the boundary case, so a
            # dropped conversion changes the answer rather than merely the display.
            "as_of": [pd.Timestamp("2026-03-05T08:00:00", tz="America/New_York")],
        }
    )
    result = asof_join(other_zone, prepared, view(), "merchant_id")
    assert result.frame["scores:score"].iloc[0] == 0.4


def test_as_of_now_is_timezone_aware() -> None:
    from fstore.offline.asof import as_of_now  # noqa: PLC0415

    now = as_of_now()
    assert isinstance(now, datetime)
    assert now.tzinfo is not None
    assert abs((now - datetime.now(tz=UTC)).total_seconds()) < 5
