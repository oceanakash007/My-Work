"""Turning annotations into gold labels, and refusing to when the evidence is not there.

## The mistake

    gold[item] = Counter(labels).most_common(1)[0][0]

Majority vote is the default in every annotation tool and it is wrong in three separate ways
at once, all of them invisible in the output.

**It cannot say "we do not know".** Two out of three is a 67% majority and also a coin flip
away from being the other label. Promoting it to gold turns a guideline ambiguity into a
training label, and afterwards that row looks exactly like an easy one. `Resolution.UNRESOLVED`
is a first-class outcome here, and the share of a batch that is unresolved is a *signal*
about the guideline rather than a failure.

**It treats a tie as a decision.** `most_common` breaks ties by insertion order, so a
two-two split resolves to whichever annotator happened to submit first. That is not a rule,
it is the behaviour of a dict.

**It pools annotations that cannot be pooled.** Annotations produced against two versions of
the guideline are answers to two different questions. Aggregating them is how a guideline edit
becomes a mysterious drop in agreement, and the function refuses rather than reporting.

## Leave-one-out gold, and why it exists

`gold_labels` produces the labels a dataset ships. `leave_one_out_gold` produces, for each
annotator, the gold labels computed from *everybody else* — and that is the only honest basis
for scoring an annotator.

Scoring against the ordinary gold labels rewards an annotator for having voted: their own
label is part of the majority they are being compared against, so a careless annotator
scores far above their real reliability, and two annotators who agree with each other and
nobody else score highest of all. `scripts/circularity_demo.py` measures the inflation on
a construction where the true reliabilities are known.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import log2
from typing import NamedTuple

from labelq.logging_setup import get_logger
from labelq.models import Annotation, GoldLabel, Item, Resolution
from labelq.settings import QualitySettings


class QueueRow(NamedTuple):
    """One row of the review queue."""

    item_id: str
    resolution: str
    label: str | None
    support: float
    entropy_bits: float
    distribution: dict[str, float]
    annotators: list[str]
    text: str
    note: str

    def as_dict(self) -> dict[str, object]:
        return self._asdict()


log = get_logger(__name__)


class AdjudicationError(ValueError):
    """The annotations cannot be aggregated as asked."""


def group_by_item(annotations: Iterable[Annotation]) -> dict[str, list[Annotation]]:
    """Group annotations by item, refusing a duplicate annotator on the same item.

    The same annotator labelling one item twice is not two observations. Left in, the pair
    looks like independent agreement, and every coefficient over the corpus is inflated by an
    amount nobody has measured — so it is refused here, at the boundary, rather than
    de-duplicated silently.
    """
    grouped: dict[str, list[Annotation]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for annotation in annotations:
        key = (annotation.item_id, annotation.annotator)
        if key in seen:
            raise AdjudicationError(
                f"{annotation.annotator} annotated {annotation.item_id} more than once. Two "
                "labels from one person are not two independent observations: left in, the pair "
                "reads as agreement and inflates every coefficient over this corpus."
            )
        seen.add(key)
        grouped[annotation.item_id].append(annotation)
    return dict(grouped)


def assert_one_guideline(annotations: Sequence[Annotation]) -> str:
    """Return the single guideline version in use, or refuse.

    Refusing rather than reporting, because there is no way to tell from a coefficient that
    it was computed across a guideline edit. The number simply comes out lower, the team
    retrains the annotators, and the annotators were never the problem.
    """
    versions = sorted({annotation.guideline for annotation in annotations})
    if not versions:
        raise AdjudicationError("no annotations")
    if len(versions) > 1:
        raise AdjudicationError(
            f"annotations span guideline versions {versions}. These are answers to different "
            "questions, and agreement computed across the edit measures the edit. Aggregate "
            "each version separately, or re-annotate the older items against the new guideline."
        )
    return versions[0]


def _tally(annotations: Sequence[Annotation], weights: Mapping[str, float] | None) -> dict[str, float]:
    tally: dict[str, float] = defaultdict(float)
    for annotation in annotations:
        weight = 1.0 if weights is None else max(0.0, weights.get(annotation.annotator, 1.0))
        tally[annotation.label] += weight
    return dict(tally)


def adjudicate_item(
    annotations: Sequence[Annotation],
    settings: QualitySettings,
    weights: Mapping[str, float] | None = None,
) -> GoldLabel:
    """One item's gold label, or an explicit refusal to produce one."""
    if not annotations:
        raise AdjudicationError("an item with no annotations has no gold label")
    guideline = assert_one_guideline(annotations)
    annotators = tuple(sorted(annotation.annotator for annotation in annotations))
    tally = _tally(annotations, weights if settings.weighted_vote else None)
    mass = sum(tally.values())
    distribution = {label: round(weight / mass, 6) for label, weight in sorted(tally.items())}

    if len(annotations) == 1:
        if not settings.allow_single_annotation_gold:
            return GoldLabel(
                item_id=annotations[0].item_id,
                label=None,
                resolution=Resolution.UNRESOLVED,
                support=0.0,
                annotators=annotators,
                guideline=guideline,
                distribution=distribution,
                note=(
                    "one annotation, and single-annotation gold is off. An item labelled once "
                    "has no measured agreement, whatever the corpus coefficient says."
                ),
            )
        return GoldLabel(
            item_id=annotations[0].item_id,
            label=annotations[0].label,
            resolution=Resolution.SINGLE,
            support=1.0,
            annotators=annotators,
            guideline=guideline,
            distribution=distribution,
            note="single annotation, accepted by policy rather than measured",
        )

    ranked = sorted(tally.items(), key=lambda pair: (-pair[1], pair[0]))
    # Sorted by weight and then by *label* rather than by insertion order. A tie has to break
    # the same way in every process and on every machine, or the same corpus produces two
    # different datasets -- and `Counter.most_common` breaks ties by insertion order, which
    # is submission order, which is nothing.
    top_label, top_weight = ranked[0]
    support = top_weight / mass
    tied = len(ranked) > 1 and abs(ranked[1][1] - top_weight) < 1e-12

    if tied:
        return GoldLabel(
            item_id=annotations[0].item_id,
            label=None,
            resolution=Resolution.UNRESOLVED,
            support=support,
            annotators=annotators,
            guideline=guideline,
            distribution=distribution,
            note=(
                f"tie between {ranked[0][0]!r} and {ranked[1][0]!r}. A tie-break is not "
                "evidence; this item needs a reviewer or a clearer guideline."
            ),
        )

    if support >= 1.0 - 1e-12:
        resolution = Resolution.UNANIMOUS
    elif support >= settings.min_majority_support:
        resolution = Resolution.WEIGHTED if settings.weighted_vote else Resolution.MAJORITY
    else:
        return GoldLabel(
            item_id=annotations[0].item_id,
            label=None,
            resolution=Resolution.UNRESOLVED,
            support=support,
            annotators=annotators,
            guideline=guideline,
            distribution=distribution,
            note=(
                f"{top_label!r} had {support:.0%} of the vote, below the "
                f"{settings.min_majority_support:.0%} required. A bare majority on a "
                "contested item is a guideline problem being recorded as a label."
            ),
        )

    return GoldLabel(
        item_id=annotations[0].item_id,
        label=top_label,
        resolution=resolution,
        support=support,
        annotators=annotators,
        guideline=guideline,
        distribution=distribution,
    )


def gold_labels(
    annotations: Sequence[Annotation],
    settings: QualitySettings,
    weights: Mapping[str, float] | None = None,
) -> dict[str, GoldLabel]:
    """The gold labels a dataset would ship, keyed by item."""
    assert_one_guideline(annotations)
    grouped = group_by_item(annotations)
    gold = {
        item_id: adjudicate_item(item_annotations, settings, weights)
        for item_id, item_annotations in sorted(grouped.items())
    }
    resolved = sum(1 for label in gold.values() if label.resolved)
    log.info(
        "adjudicated",
        items=len(gold),
        resolved=resolved,
        unresolved=len(gold) - resolved,
        weighted=settings.weighted_vote,
    )
    return gold


def leave_one_out_gold(
    annotations: Sequence[Annotation],
    settings: QualitySettings,
    weights: Mapping[str, float] | None = None,
) -> dict[str, dict[str, GoldLabel]]:
    """For each annotator, the gold labels derived from everybody *else*.

    Returned as `annotator -> item_id -> GoldLabel`, and deliberately not merged into the
    ordinary gold labels: the two are different objects with different purposes, and a single
    function returning "the gold labels, sort of, depending" is how the circularity gets
    reintroduced by somebody tidying up.

    Items that lose their only other annotation are absent from that annotator's map rather
    than present with a `None` label. Absent means "no independent opinion to compare
    against", which is not the same as "the others could not agree", and scoring code that
    conflates them charges an annotator for other people's disagreement.
    """
    # Checked before grouping, so the error names the real cause. Without it, a log holding two
    # guideline versions fails with "X annotated item Y more than once" -- true, and a symptom:
    # the same annotator labelled that item under each version. An operator reading that message
    # goes looking for a duplicate-submission bug that does not exist.
    assert_one_guideline(annotations)
    grouped = group_by_item(annotations)
    annotators = sorted({annotation.annotator for annotation in annotations})
    out: dict[str, dict[str, GoldLabel]] = {}
    for annotator in annotators:
        held_out: dict[str, GoldLabel] = {}
        for item_id, item_annotations in grouped.items():
            others = [a for a in item_annotations if a.annotator != annotator]
            if len(others) < 2:
                # One remaining opinion is not an independent consensus. Including it would
                # score an annotator against a single colleague and call it gold -- which is
                # the same circularity in a smaller circle.
                continue
            held_out[item_id] = adjudicate_item(others, settings, weights)
        out[annotator] = held_out
    return out


def disagreement_queue(
    gold: Mapping[str, GoldLabel],
    items: Mapping[str, Item] | None = None,
    limit: int = 50,
) -> list[dict[str, object]]:
    """The items a reviewer should look at, worst first.

    Ordered by how little support the leading label had, because a reviewer's time is the
    scarcest thing in an annotation project and an unresolved three-way split teaches more
    about the guideline than a 4–1 majority does. Unresolved items come first; among
    resolved ones, the weakest majorities.

    This is a queue of *guideline* problems as much as item problems. An operation that works
    it in order finds the ambiguous rule rather than relabelling one item at a time.
    """
    rows: list[QueueRow] = []
    for item_id, label in gold.items():
        rows.append(
            QueueRow(
                item_id=item_id,
                resolution=label.resolution.value,
                label=label.label,
                support=round(label.support, 4),
                entropy_bits=round(_entropy(label.distribution), 4),
                distribution=dict(label.distribution),
                annotators=list(label.annotators),
                text="" if items is None or item_id not in items else items[item_id].text[:160],
                note=label.note,
            )
        )
    # Unresolved first (a `None` label sorts before a real one), then the weakest majorities, then
    # the most evenly split. A typed row rather than a dict of `object` so the sort key is checked:
    # the version of this function that built dicts needed a `float(...)` around every key, and a
    # cast in a sort key is how a queue silently orders by string.
    rows.sort(key=lambda row: (row.label is not None, row.support, -row.entropy_bits))
    return [row.as_dict() for row in rows[:limit]]


def _entropy(distribution: Mapping[str, float]) -> float:
    return -sum(share * log2(share) for share in distribution.values() if share > 0.0)
