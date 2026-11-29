"""Adjudication and the batch gates, on hand-built annotations.

Deterministic on purpose. The golden set works with constructed *populations*, where the
expectation is a statement about a distribution and a single sample sits a few hundredths away
from it. The exact boundary behaviour — a tie, a bare majority, the interval straddling the floor —
belongs here, where the data is small enough to reason about by hand and the verdict cannot move.
"""

from __future__ import annotations

import pytest

from labelq.adjudicate import (
    AdjudicationError,
    adjudicate_item,
    assert_one_guideline,
    disagreement_queue,
    gold_labels,
    group_by_item,
    leave_one_out_gold,
)
from labelq.models import Annotation, Item, LabelSchema, Reason, Resolution, Verdict
from labelq.pipeline import Pipeline
from labelq.quality import label_entropy, score_annotators
from labelq.settings import Settings, build_settings

LABELS = ("spam", "question", "complaint", "praise")


def annotation(item: str, who: str, label: str, guideline: str = "v1", seconds: float = 12.0) -> Annotation:
    return Annotation(item_id=item, annotator=who, label=label, guideline=guideline, seconds=seconds)


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture
def schema() -> LabelSchema:
    return LabelSchema(name="triage", labels=LABELS)


# -- 1. adjudication ------------------------------------------------------------------------ #


def test_unanimity_is_recorded_as_unanimity(settings: Settings) -> None:
    votes = [annotation("i1", who, "spam") for who in ("ana", "ben", "cara")]
    gold = adjudicate_item(votes, settings.quality)
    assert gold.resolution is Resolution.UNANIMOUS
    assert gold.label == "spam"
    assert gold.support == pytest.approx(1.0)


def test_a_two_thirds_majority_is_gold_at_the_default_threshold(settings: Settings) -> None:
    votes = [
        annotation("i1", "ana", "spam"),
        annotation("i1", "ben", "spam"),
        annotation("i1", "cara", "question"),
    ]
    gold = adjudicate_item(votes, settings.quality)
    assert gold.resolution is Resolution.MAJORITY
    assert gold.label == "spam"
    assert gold.support == pytest.approx(2 / 3)
    assert gold.distribution == {"question": pytest.approx(1 / 3), "spam": pytest.approx(2 / 3)}


def test_a_tie_is_unresolved_rather_than_broken_by_insertion_order(settings: Settings) -> None:
    """`Counter.most_common` breaks ties by insertion order, which is submission order.

    Two annotators each way is not a 50% majority for whoever clicked first. The same four votes
    in a different order must produce the same outcome, or the same corpus produces two different
    datasets.
    """
    votes = [
        annotation("i1", "ana", "spam"),
        annotation("i1", "ben", "question"),
        annotation("i1", "cara", "spam"),
        annotation("i1", "dev", "question"),
    ]
    first = adjudicate_item(votes, settings.quality)
    second = adjudicate_item(list(reversed(votes)), settings.quality)
    assert first.resolution is Resolution.UNRESOLVED
    assert first.label is None
    assert second.resolution is Resolution.UNRESOLVED
    assert "tie between" in first.note


def test_a_bare_majority_below_the_threshold_is_unresolved(settings: Settings) -> None:
    """Two out of five is 40%, which is a plurality and not evidence."""
    votes = [
        annotation("i1", "ana", "spam"),
        annotation("i1", "ben", "spam"),
        annotation("i1", "cara", "question"),
        annotation("i1", "dev", "complaint"),
        annotation("i1", "eli", "praise"),
    ]
    gold = adjudicate_item(votes, settings.quality)
    assert gold.resolution is Resolution.UNRESOLVED
    assert gold.support == pytest.approx(0.4)
    assert "below the" in gold.note


def test_an_unresolved_label_is_none_and_not_a_string(settings: Settings) -> None:
    """A sentinel string ends up in somebody's training set as a class."""
    votes = [annotation("i1", "ana", "spam"), annotation("i1", "ben", "question")]
    gold = adjudicate_item(votes, settings.quality)
    assert gold.label is None
    assert gold.resolution.value == "unresolved"
    assert "unresolved" not in {gold.label}


def test_a_single_annotation_is_refused_by_default(settings: Settings) -> None:
    gold = adjudicate_item([annotation("i1", "ana", "spam")], settings.quality)
    assert gold.resolution is Resolution.UNRESOLVED
    assert "no measured agreement" in gold.note


def test_a_single_annotation_can_be_accepted_by_policy_and_is_labelled_as_such(settings: Settings) -> None:
    settings.quality.allow_single_annotation_gold = True
    gold = adjudicate_item([annotation("i1", "ana", "spam")], settings.quality)
    assert gold.resolution is Resolution.SINGLE
    assert gold.label == "spam"
    assert "policy rather than measured" in gold.note


def test_one_annotator_twice_on_an_item_is_refused() -> None:
    with pytest.raises(AdjudicationError, match="more than once"):
        group_by_item([annotation("i1", "ana", "spam"), annotation("i1", "ana", "question")])


def test_mixed_guideline_versions_are_refused() -> None:
    with pytest.raises(AdjudicationError, match="span guideline versions"):
        assert_one_guideline(
            [annotation("i1", "ana", "spam"), annotation("i2", "ben", "spam", guideline="v2")]
        )


def test_weighted_votes_can_outvote_a_numerical_majority(settings: Settings) -> None:
    settings.quality.weighted_vote = True
    votes = [
        annotation("i1", "ana", "spam"),
        annotation("i1", "ben", "question"),
        annotation("i1", "cara", "question"),
    ]
    weights = {"ana": 0.95, "ben": 0.2, "cara": 0.2}
    gold = adjudicate_item(votes, settings.quality, weights)
    assert gold.label == "spam"
    assert gold.resolution is Resolution.WEIGHTED, "recorded as weighted, not as a plain majority"


# -- 2. leave-one-out ----------------------------------------------------------------------- #


def test_leave_one_out_gold_excludes_the_annotators_own_vote(settings: Settings) -> None:
    votes = [
        annotation("i1", "ana", "spam"),
        annotation("i1", "ben", "question"),
        annotation("i1", "cara", "question"),
    ]
    held_out = leave_one_out_gold(votes, settings.quality)
    assert held_out["ana"]["i1"].label == "question", "ana's own vote is not in her comparison"
    assert held_out["ben"]["i1"].label is None, "ana and cara disagree, so ben has no gold to beat"


def test_an_item_with_one_other_opinion_is_absent_rather_than_unresolved(settings: Settings) -> None:
    """Absent means "no independent consensus", which is not "the others disagreed".

    Scoring code that conflates the two charges an annotator for other people's disagreement.
    """
    votes = [annotation("i1", "ana", "spam"), annotation("i1", "ben", "question")]
    held_out = leave_one_out_gold(votes, settings.quality)
    assert "i1" not in held_out["ana"]
    assert "i1" not in held_out["ben"]


def test_a_colluding_pair_scores_low_against_the_independent_consensus(settings: Settings) -> None:
    # Three careful annotators against two colluders, on purpose. With two against two the
    # colluding pair is half of every leave-one-out consensus and nobody can be told apart -- the
    # limit of the design, pinned by `colluding_half_the_pool` in the golden set and by
    # `docs/ARCHITECTURE.md`. Here they are outnumbered, which is the case this asserts.
    votes = []
    for index in range(40):
        item = f"i{index}"
        truth = "question" if index % 4 else "complaint"
        votes += [annotation(item, who, truth) for who in ("ana", "ben", "cara")]
        votes += [annotation(item, "fay", "spam"), annotation(item, "gus", "spam")]
    items = {f"i{index}": Item(item_id=f"i{index}", text="t", task="triage") for index in range(40)}
    scores = {
        score.annotator: score for score in score_annotators(votes, items, settings.quality, settings.spam)
    }
    assert scores["fay"].leave_one_out_kappa < 0.1
    assert scores["ana"].leave_one_out_kappa > 0.8
    assert scores["fay"].suspended
    assert "no_signal" in scores["fay"].flags


def test_label_entropy_is_zero_for_one_label_and_maximal_for_a_flat_one() -> None:
    assert label_entropy(["spam"] * 50) == pytest.approx(0.0)
    assert label_entropy(["spam", "question", "complaint", "praise"] * 20) == pytest.approx(2.0)


# -- 3. the batch gates --------------------------------------------------------------------- #


def build_batch(
    items: int, disagree_every: int = 0, annotators: tuple[str, ...] = ("ana", "ben", "cara")
) -> tuple[list[Annotation], dict[str, Item]]:
    """A batch with an exactly known amount of disagreement.

    `disagree_every` = 4 means one annotator dissents on every fourth item, so the agreement is a
    property of the construction rather than of a random draw.
    """
    votes: list[Annotation] = []
    corpus: dict[str, Item] = {}
    for index in range(items):
        item = f"i{index:03d}"
        corpus[item] = Item(item_id=item, text=f"text {index}", task="triage")
        truth = LABELS[index % len(LABELS)]
        for position, who in enumerate(annotators):
            dissent = disagree_every and index % disagree_every == 0 and position == 0
            votes.append(annotation(item, who, LABELS[(index + 1) % len(LABELS)] if dissent else truth))
    return votes, corpus


def test_a_clean_batch_ships(settings: Settings, schema: LabelSchema) -> None:
    votes, items = build_batch(120, disagree_every=8)
    report, gold = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.SHIP
    assert report.reason is Reason.OK
    assert report.coverage == pytest.approx(1.0)
    assert all(label.resolved for label in gold.values())


def test_a_small_batch_holds_on_the_interval_rather_than_shipping(
    settings: Settings, schema: LabelSchema
) -> None:
    """The exact case the golden set cannot pin, pinned here.

    Twelve items with one dissent every third item: alpha is comfortably above the floor and the
    bootstrap interval over twelve items is far too wide to support the claim. Both the data and
    the resampling are deterministic, so this verdict cannot drift.
    """
    votes, items = build_batch(12, disagree_every=3)
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.HOLD
    assert report.reason is Reason.INTERVAL_TOO_WIDE
    assert report.interval is not None
    assert float(report.agreement["coefficient"]) >= settings.quality.min_alpha
    assert report.interval[0] < settings.quality.min_alpha
    assert "more items, not better annotators" in report.detail


def test_turning_off_the_interval_lets_that_batch_through(settings: Settings, schema: LabelSchema) -> None:
    """Which is why `prod` refuses to start with it off."""
    votes, items = build_batch(12, disagree_every=3)
    settings.quality.require_interval = False
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.SHIP


def test_a_batch_below_the_floor_is_rejected_not_held(settings: Settings, schema: LabelSchema) -> None:
    votes, items = build_batch(120, disagree_every=2)
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.REJECT
    assert report.reason is Reason.AGREEMENT_BELOW_FLOOR
    assert "More annotations of the same kind will not fix this" in report.detail


def test_low_coverage_holds(settings: Settings, schema: LabelSchema) -> None:
    votes, items = build_batch(60, disagree_every=8)
    # Strip the third annotator from half the items, so those items have two annotations.
    thinned = [vote for vote in votes if not (vote.annotator == "cara" and int(vote.item_id[1:]) % 2 == 0)]
    report, _ = Pipeline(settings).run(thinned, items, schema, "v1")
    assert report.verdict is Verdict.HOLD
    assert report.reason is Reason.COVERAGE_TOO_LOW
    assert report.coverage == pytest.approx(0.5)


def test_too_many_unresolved_items_holds(settings: Settings, schema: LabelSchema) -> None:
    """A pile of ties is a guideline problem, and the verdict points at the queue."""
    votes: list[Annotation] = []
    items: dict[str, Item] = {}
    # 240 items, so the bootstrap interval is tight enough that this batch reaches the unresolved
    # gate rather than stopping at the interval gate first. The order of the gates is deliberate --
    # evidence before composition -- so a test of the later gate has to supply the evidence.
    for index in range(240):
        item = f"i{index:03d}"
        items[item] = Item(item_id=item, text="t", task="triage")
        if index % 6 == 0:
            # A 2-2 tie on one item in six: 16.7% unresolved, just over the 15% the configuration
            # allows, while leaving the coefficient comfortably above the floor. The gate being
            # tested is the last one, so every earlier gate has to be satisfied.
            votes += [
                annotation(item, "ana", "question"),
                annotation(item, "ben", "complaint"),
                annotation(item, "cara", "question"),
                annotation(item, "dev", "complaint"),
            ]
        else:
            label = LABELS[index % len(LABELS)]
            votes += [annotation(item, who, label) for who in ("ana", "ben", "cara", "dev")]
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.HOLD
    assert report.reason is Reason.TOO_MANY_UNRESOLVED
    assert report.unresolved == 40
    assert "lq queue" in report.detail


def test_mixed_guidelines_reject_the_batch(settings: Settings, schema: LabelSchema) -> None:
    votes, items = build_batch(60, disagree_every=8)
    votes.append(annotation("i000", "dev", "question", guideline="v2"))
    report, _ = Pipeline(settings).run(votes, items, schema)
    assert report.verdict is Verdict.REJECT
    assert report.reason is Reason.GUIDELINE_MIXED
    assert "measures the edit" in report.detail


def test_a_single_class_batch_is_refused_rather_than_called_perfect(
    settings: Settings, schema: LabelSchema
) -> None:
    """And the annotators are not suspended for it.

    This test found a real defect. Every annotator's corrected agreement with the consensus is
    *undefined* when both used one label throughout, and the code returned 0.0 -- which reads as
    "no better than chance" and suspended all three for agreeing perfectly. On a rare-event task
    where a whole batch comes back negative, that suspends the entire workforce.
    """
    votes: list[Annotation] = []
    items: dict[str, Item] = {}
    for index in range(60):
        item = f"i{index:03d}"
        items[item] = Item(item_id=item, text="t", task="triage")
        votes += [annotation(item, who, "question") for who in ("ana", "ben", "cara")]
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert report.verdict is Verdict.REJECT
    assert report.reason is Reason.SINGLE_CLASS
    assert "demonstrated nothing" in report.detail
    assert report.suspended == (), "nobody is suspended for a batch with nothing to measure"
    assert all("no_variance_to_judge" in score.flags for score in report.scores)


def test_a_suspended_annotator_is_removed_before_the_coefficient_is_computed(
    settings: Settings, schema: LabelSchema
) -> None:
    """A straight-liner inflates agreement on a lopsided corpus, so the order matters.

    The batch is built so that the majority class dominates: `eli` answering `question` for
    everything agrees with the majority most of the time. If the coefficient were computed before
    the suspension, the number that passed the gate would be partly produced by the person who was
    not doing the task.
    """
    votes: list[Annotation] = []
    items: dict[str, Item] = {}
    for index in range(120):
        item = f"i{index:03d}"
        items[item] = Item(item_id=item, text="t", task="triage")
        truth = "question" if index % 5 else "complaint"
        votes += [annotation(item, who, truth) for who in ("ana", "ben", "cara")]
        votes.append(annotation(item, "eli", "question", seconds=1.5))
    report, _ = Pipeline(settings).run(votes, items, schema, "v1")
    assert "eli" in report.suspended
    assert report.annotations == 360, "eli's 120 annotations are not in the number that was scored"


def test_excluding_an_annotator_by_hand_is_recorded_on_the_report(
    settings: Settings, schema: LabelSchema
) -> None:
    votes, items = build_batch(120, disagree_every=8, annotators=("ana", "ben", "cara", "dev"))
    report, _ = Pipeline(settings).run(votes, items, schema, "v1", exclude=["dev"])
    assert report.excluded_by_hand == ("dev",)
    assert "dev" not in {score.annotator for score in report.scores}
    assert "excluded_by_hand" in report.dump()


def test_an_empty_batch_is_rejected_rather_than_scored(settings: Settings, schema: LabelSchema) -> None:
    report, gold = Pipeline(settings).run([], {}, schema, "v1")
    assert report.verdict is Verdict.REJECT
    assert gold == {}


# -- 4. the review queue --------------------------------------------------------------------- #


def test_the_queue_puts_unresolved_items_first_then_the_weakest_majorities(settings: Settings) -> None:
    votes: list[Annotation] = []
    # i000: a tie. i001: a 3-1 majority. i002: unanimous.
    votes += [
        annotation("i000", "ana", "question"),
        annotation("i000", "ben", "complaint"),
        annotation("i000", "cara", "question"),
        annotation("i000", "dev", "complaint"),
    ]
    votes += [
        annotation("i001", "ana", "spam"),
        annotation("i001", "ben", "spam"),
        annotation("i001", "cara", "spam"),
        annotation("i001", "dev", "question"),
    ]
    votes += [annotation("i002", who, "praise") for who in ("ana", "ben", "cara", "dev")]
    gold = gold_labels(votes, settings.quality)
    queue = disagreement_queue(gold, None, limit=10)
    assert [row["item_id"] for row in queue] == ["i000", "i001", "i002"]
    assert queue[0]["label"] is None


def test_the_queue_shows_the_item_text_when_it_has_it(settings: Settings) -> None:
    votes = [
        annotation("i000", "ana", "question"),
        annotation("i000", "ben", "complaint"),
        annotation("i000", "cara", "question"),
        annotation("i000", "dev", "complaint"),
    ]
    items = {"i000": Item(item_id="i000", text="why is invoice 7 wrong again", task="triage")}
    queue = disagreement_queue(gold_labels(votes, settings.quality), items, limit=5)
    assert "invoice 7" in str(queue[0]["text"])
