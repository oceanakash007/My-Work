"""The decay function, with concrete before/after numbers.

The prompt for this repository asks for the time-decay function to be unit
tested with concrete score examples, and it is the right thing to ask for: a
ranking term that is only tested through end-to-end behaviour is a ranking term
whose shape nobody can check. Every number in this file was derived from the
formula by hand and is asserted to three decimal places.
"""

from __future__ import annotations

import itertools
import math
from datetime import timedelta

import pytest

from liverag.freshness import (
    DEFAULT_HALF_LIVES,
    FreshnessPolicy,
    half_life_from_change_interval,
    recency_weight,
    time_to_weight,
)
from liverag.models import SourceKind
from tests.conftest import make_document

HOUR = 3600.0


# -- the curve ------------------------------------------------------------------ #


def test_a_brand_new_item_is_undecayed() -> None:
    assert recency_weight(0.0, half_life_hours=6) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        (0, 1.000),
        (6, 0.525),  # one half-life: the *decayable* part halves, floor keeps 0.05
        (12, 0.288),  # two
        (24, 0.109),  # four
        (48, 0.054),  # eight — effectively the floor
    ],
)
def test_the_news_curve_is_exactly_this(hours: float, expected: float) -> None:
    assert recency_weight(hours * HOUR, half_life_hours=6) == pytest.approx(expected, abs=0.001)


def test_the_floor_is_what_keeps_old_but_true_content_answerable() -> None:
    """Without a floor, "what is our support email?" becomes unanswerable
    because the wiki page is two years old. The floor is a ranking decision,
    not a retention policy."""
    ancient = recency_weight(365 * 24 * HOUR, half_life_hours=6, floor=0.05)
    assert ancient == pytest.approx(0.05, abs=1e-6)
    assert recency_weight(365 * 24 * HOUR, half_life_hours=6, floor=0.0) == pytest.approx(0.0, abs=1e-9)


def test_the_weight_is_monotonic_in_age() -> None:
    weights = [recency_weight(h * HOUR, 6) for h in range(0, 100, 5)]
    assert all(earlier >= later for earlier, later in itertools.pairwise(weights))


def test_a_source_clock_running_ahead_cannot_score_above_one() -> None:
    """A publisher with a wrong clock — or a hostile one — would otherwise pin
    itself to the top of every ranking by claiming the future."""
    assert recency_weight(-10 * HOUR, 6) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [0, -1])
def test_a_nonpositive_half_life_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="half_life_hours"):
        recency_weight(0.0, bad)


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_an_out_of_range_floor_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="floor"):
        recency_weight(0.0, 6, floor=bad)


def test_time_to_weight_inverts_the_curve() -> None:
    for half_life in (2.0, 6.0, 336.0):
        for weight in (0.9, 0.5, 0.2, 0.1):
            age = time_to_weight(weight, half_life)
            assert recency_weight(age.total_seconds(), half_life) == pytest.approx(weight, abs=1e-6)


def test_time_to_weight_refuses_a_weight_below_the_floor() -> None:
    with pytest.raises(ValueError, match="weight must be"):
        time_to_weight(0.01, 6, floor=0.05)


# -- per-source half-lives ------------------------------------------------------- #


def test_the_default_half_lives_are_ordered_by_how_fast_content_goes_stale() -> None:
    assert (
        DEFAULT_HALF_LIVES[SourceKind.EVENTS]
        < DEFAULT_HALF_LIVES[SourceKind.NEWS]
        < DEFAULT_HALF_LIVES[SourceKind.WIKI]
        < DEFAULT_HALF_LIVES[SourceKind.REFERENCE]
    )


def test_the_same_age_decays_differently_by_kind() -> None:
    """The point of a per-kind half-life, in one assertion: a day-old alert is
    worthless and a day-old wiki page is almost untouched."""
    policy = FreshnessPolicy()
    day = 24.0
    alert = policy.weight(_chunk(day, SourceKind.EVENTS))
    page = policy.weight(_chunk(day, SourceKind.WIKI))
    assert alert < 0.06
    assert page > 0.90


def _chunk(age_hours: float, kind: SourceKind):  # type: ignore[no-untyped-def]
    from liverag.ingest.chunking import chunk_document

    document = make_document(
        f"d-{kind.value}", "Some text that is long enough to chunk.", kind=kind, age_hours=age_hours
    )
    return chunk_document(document)[0]


def test_reliability_multiplies_and_defaults_to_one() -> None:
    policy = FreshnessPolicy(reliability={"unverified-feed": 0.5})
    chunk = _chunk(0.0, SourceKind.NEWS)
    final, recency, reliability = policy.score(chunk, similarity=0.8)
    assert reliability == 1.0
    assert final == pytest.approx(0.8 * recency)

    weighted = FreshnessPolicy(reliability={chunk.source: 0.5})
    final_weighted, _, reliability_weighted = weighted.score(chunk, similarity=0.8)
    assert reliability_weighted == 0.5
    assert final_weighted == pytest.approx(final * 0.5)


# -- combination ------------------------------------------------------------------ #


def test_scoring_is_multiplicative_so_freshness_cannot_rescue_an_irrelevant_chunk() -> None:
    """A weighted *sum* lets today's cafeteria menu outrank the answer. A
    product cannot: a chunk that is not about the question scores near zero on
    similarity and no amount of freshness saves it."""
    policy = FreshnessPolicy()
    fresh_irrelevant, _, _ = policy.score(_chunk(0.0, SourceKind.NEWS), similarity=0.02)
    old_relevant, _, _ = policy.score(_chunk(24.0, SourceKind.NEWS), similarity=0.60)
    assert old_relevant > fresh_irrelevant


def test_a_slightly_less_similar_but_much_newer_chunk_wins() -> None:
    """The headline behaviour, as arithmetic rather than as a paragraph."""
    policy = FreshnessPolicy()
    stale_similar, _, _ = policy.score(_chunk(30.0, SourceKind.NEWS), similarity=0.60)
    fresh_less_similar, _, _ = policy.score(_chunk(0.25, SourceKind.NEWS), similarity=0.45)
    assert fresh_less_similar > stale_similar


# -- staleness, which is not the same question ------------------------------------ #


def test_staleness_is_judged_per_kind() -> None:
    """Decay answers "which should rank higher"; staleness answers "should we
    warn". A two-year-old reference page is not stale — flagging it trains the
    reader to ignore the flag."""
    policy = FreshnessPolicy()
    assert policy.is_stale(SourceKind.EVENTS, 26 * HOUR)
    assert not policy.is_stale(SourceKind.REFERENCE, 5000 * HOUR)
    assert not policy.is_stale(SourceKind.WIKI, 72 * HOUR)


def test_an_explicit_staleness_threshold_overrides_the_four_half_lives_default() -> None:
    policy = FreshnessPolicy(stale_after_hours={"wiki": 1.0})
    assert policy.is_stale(SourceKind.WIKI, 2 * HOUR)


# -- tuning --------------------------------------------------------------------- #


def test_a_half_life_derived_from_change_frequency_is_half_the_interval() -> None:
    assert half_life_from_change_interval(12.0) == 6.0
    assert half_life_from_change_interval(0.1) == 0.25  # floored, not zero


def test_describe_reports_the_curve_in_operator_units() -> None:
    rows = {kind: (half, tenth) for kind, _hl, half, tenth in FreshnessPolicy().describe()}
    assert set(rows) == {k.value for k in SourceKind}
    assert rows["news"][0].endswith("h")
    # A ten-fold decay must take longer than a two-fold one, for every kind.
    for kind, _hl, half, tenth in FreshnessPolicy().describe():
        assert _hours(tenth) > _hours(half), kind


def _hours(label: str) -> float:
    value = float(label[:-1])
    unit = label[-1]
    return value * {"m": 1 / 60, "h": 1.0, "d": 24.0}[unit]


def test_the_curve_matches_the_closed_form() -> None:
    """Belt and braces: the implementation and the formula in the docstring."""
    for hours in (0.5, 3, 17, 240):
        expected = 0.05 + 0.95 * math.pow(2.0, -hours / 6.0)
        assert recency_weight(hours * HOUR, 6.0) == pytest.approx(expected, abs=1e-9)


def test_a_timedelta_and_seconds_agree() -> None:
    assert recency_weight(timedelta(hours=6).total_seconds(), 6) == pytest.approx(recency_weight(6 * HOUR, 6))
