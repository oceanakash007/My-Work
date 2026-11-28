"""Scoring annotators, and catching the ones who are not doing the task.

Two measurements, and they answer different questions.

**Honeypots are absolute.** Items with a known answer, seeded into the queue. This is the only
measurement that does not depend on what anybody else said — and it is sparse, because every
honeypot is a paid annotation that produces no data. A pipeline that relies on honeypots alone
either judges people on five items or spends a fifth of its budget on measurement.

**Leave-one-out agreement is relative and plentiful.** Every real item contributes. Its
weakness is the mirror of the honeypot's: it measures agreement with the majority, and the
majority can be wrong together. An annotator who is right about a badly written guideline and
alone in being right looks exactly like an annotator who is careless.

So both are computed, and the suspension rules fire on **conjunctions**. A single-signal spam
check suspends the fastest good annotator on the team, and a week later somebody switches the
check off — which is worse than having none, because now nobody is looking.

## The circularity

`leave_one_out_accuracy` is the measurement, and the name is that long on purpose. Scoring an
annotator against a gold label their own vote helped create rewards them for voting: their
label is inside the majority they are being compared to. The effect is not small and it is not
uniform — it is largest for the *worst* annotators, because a careless annotator's vote is a
larger share of the noise it is being compared against, and largest of all for two annotators
who agree with each other and nobody else, who come out looking like the ground truth.

`scripts/circularity_demo.py` measures the inflation on a construction where the true
reliabilities are known in advance.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from math import log2

from labelq.adjudicate import leave_one_out_gold
from labelq.logging_setup import get_logger
from labelq.models import Annotation, AnnotatorScore, GoldLabel, Item
from labelq.settings import QualitySettings, SpamSettings

log = get_logger(__name__)


def label_entropy(labels: Sequence[str]) -> float:
    """Entropy of a label distribution, in bits. Zero means one label throughout.

    A straight-liner's signature — and also the signature of an annotator handed a genuinely
    lopsided sample, which is why nothing is concluded from this number on its own.
    """
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    return -sum((count / total) * log2(count / total) for count in counts.values())


def chance_agreement(own: Sequence[str], consensus: Sequence[str]) -> float:
    """How often this annotator would hit the consensus by chance, given their own habits.

    The sum over labels of (this annotator's share) x (the consensus's share). It is the same
    correction the agreement coefficients apply, aimed at one annotator instead of a pair, and
    it exists because the uncorrected number is misleading in the same direction: on a corpus
    that is 78% `question`, an annotator who always answers `question` agrees with the consensus
    78% of the time and has demonstrated nothing.
    """
    if not own or not consensus:
        return 0.0
    own_counts = Counter(own)
    consensus_counts = Counter(consensus)
    own_total, consensus_total = len(own), len(consensus)
    return sum(
        (own_counts[label] / own_total) * (consensus_counts[label] / consensus_total)
        for label in set(own_counts) | set(consensus_counts)
    )


def score_annotators(
    annotations: Sequence[Annotation],
    items: Mapping[str, Item],
    quality: QualitySettings,
    spam: SpamSettings,
) -> list[AnnotatorScore]:
    """One score per annotator: leave-one-out agreement, honeypots, speed, entropy, flags."""
    by_annotator: dict[str, list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        by_annotator[annotation.annotator].append(annotation)

    held_out = leave_one_out_gold(annotations, quality)
    median_seconds = _median_seconds(annotations)

    scores: list[AnnotatorScore] = []
    for annotator in sorted(by_annotator):
        own = by_annotator[annotator]
        gold = held_out.get(annotator, {})
        comparable = [
            annotation
            for annotation in own
            if annotation.item_id in gold and gold[annotation.item_id].resolved
        ]
        matched = sum(1 for annotation in comparable if annotation.label == gold[annotation.item_id].label)
        loo_accuracy = 1.0 if not comparable else matched / len(comparable)
        expected = chance_agreement(
            [annotation.label for annotation in comparable],
            [
                label
                for label in (gold[annotation.item_id].label for annotation in comparable)
                if label is not None
            ],
        )
        # `expected >= 1.0` means there is no variance to correct for: this annotator and the
        # consensus both used a single label throughout. The coefficient is *undefined* there, and
        # the obvious `0.0` is the dangerous answer -- zero reads as "no better than chance", which
        # suspends the annotator. On a rare-event task where a whole batch is one class, that
        # suspends the entire workforce for agreeing perfectly.
        kappa_defined = expected < 1.0 - 1e-9
        loo_kappa = (loo_accuracy - expected) / (1.0 - expected) if kappa_defined else 0.0

        honeypots = [
            annotation
            for annotation in own
            if annotation.item_id in items and items[annotation.item_id].is_honeypot
        ]
        honeypot_correct = sum(
            1 for annotation in honeypots if annotation.label == items[annotation.item_id].honeypot
        )
        honeypot_accuracy = None if not honeypots else honeypot_correct / len(honeypots)

        mean_seconds = statistics.fmean(a.seconds for a in own) if own else 0.0
        entropy = label_entropy([a.label for a in own])
        flags = _flags(
            items_seen=len(own),
            comparable=len(comparable),
            loo_kappa=loo_kappa,
            kappa_defined=kappa_defined,
            honeypots=len(honeypots),
            honeypot_accuracy=honeypot_accuracy,
            mean_seconds=mean_seconds,
            median_seconds=median_seconds,
            entropy=entropy,
            spam=spam,
        )
        scores.append(
            AnnotatorScore(
                annotator=annotator,
                items=len(own),
                leave_one_out_accuracy=round(loo_accuracy, 6),
                leave_one_out_kappa=round(loo_kappa, 6),
                honeypot_items=len(honeypots),
                honeypot_accuracy=None if honeypot_accuracy is None else round(honeypot_accuracy, 6),
                mean_seconds=round(mean_seconds, 3),
                label_entropy=round(entropy, 6),
                suspended=_should_suspend(flags),
                flags=flags,
            )
        )
    suspended = [score.annotator for score in scores if score.suspended]
    log.info("scored_annotators", annotators=len(scores), suspended=suspended)
    return scores


def _median_seconds(annotations: Sequence[Annotation]) -> float:
    """The median annotation time across *all* annotators, per task.

    The comparison has to be against peers on the same task. An absolute "under five seconds
    is suspicious" threshold flags every annotator on a task whose items are three words long,
    and flags nobody on a task whose items are documents.
    """
    times = [annotation.seconds for annotation in annotations if annotation.seconds > 0.0]
    return statistics.median(times) if times else 0.0


def _flags(
    *,
    items_seen: int,
    comparable: int,
    loo_kappa: float,
    kappa_defined: bool,
    honeypots: int,
    honeypot_accuracy: float | None,
    mean_seconds: float,
    median_seconds: float,
    entropy: float,
    spam: SpamSettings,
) -> tuple[str, ...]:
    """Every signal, named. Suspension is a rule over these, applied separately."""
    flags: list[str] = []
    if items_seen < spam.min_items_to_judge:
        # Said out loud rather than silently skipping the checks: "not judged yet" and
        # "judged and fine" are different states, and an operator reading a queue needs to
        # know which one they are looking at.
        return ("too_few_items_to_judge",)

    fast = median_seconds > 0.0 and mean_seconds < spam.min_seconds_ratio * median_seconds
    flat = entropy <= spam.max_label_entropy_bits
    if fast:
        flags.append("unusually_fast")
    if flat:
        flags.append("nearly_one_label")
    if fast and flat:
        # The conjunction is the finding. Fast alone is fluency; flat alone is a lopsided
        # sample; both together is somebody clicking the first option.
        flags.append("straight_lining")

    if honeypots >= spam.min_honeypots_to_judge and honeypot_accuracy is not None:
        if honeypot_accuracy < spam.min_honeypot_accuracy:
            flags.append("failed_honeypots")
    elif honeypots:
        flags.append("too_few_honeypots_to_judge")

    if comparable >= spam.min_items_to_judge and not kappa_defined:
        # Said out loud rather than skipped: "there was nothing to measure" and "measured and fine"
        # are different states, and an operator working a queue needs to know which one they see.
        flags.append("no_variance_to_judge")
    elif comparable >= spam.min_items_to_judge:
        if loo_kappa < spam.no_signal_kappa:
            # Their labels carry no information about what everybody else concluded. That is
            # the signature of a colluding pair (they agree with each other, so their agreement
            # with the independent consensus is no better than their own habits at random) and
            # of somebody labelling without reading.
            #
            # But it is *also* what the one person who read the guideline properly looks like on
            # a corpus where everybody else is wrong together -- so before suspending, ask the
            # only question that does not depend on the consensus: did they get the items whose
            # answers were known in advance right?
            passes_known_answers = (
                honeypot_accuracy is not None
                and honeypots >= spam.disputed_min_honeypots
                and honeypot_accuracy >= spam.disputed_honeypot_accuracy
            )
            flags.append("consensus_disputed" if passes_known_answers else "no_signal")
        elif loo_kappa < spam.min_leave_one_out_kappa:
            # Flagged, not suspended: a systematic reading of an ambiguous rule looks like this,
            # and so does carelessness. A human reads the items.
            flags.append("low_corrected_agreement")
    return tuple(flags)


SUSPENDING_FLAGS = ("failed_honeypots", "straight_lining", "no_signal")
"""The three findings that suspend, and what each one has in common with the others.

Each is already a conjunction or an absolute fact, which is the bar a suspension has to clear:

* `failed_honeypots` -- the answers were known in advance and enough of them were seen.
* `straight_lining` -- *both* unusually fast *and* nearly one label. Either alone catches a good
  annotator: fast alone is fluency, and one label alone is a lopsided sample.
* `no_signal` -- chance-corrected agreement with the independent consensus at or below zero
  over enough items, *and* no passing honeypot record to contradict it. Their labels carry no
  information about what everybody else concluded.

Everything else flags, and two of the flags matter more than a suspension would:

`consensus_disputed` is `no_signal` plus a *passing* honeypot score. An annotator who gets the
known answers right and agrees with nobody is evidence that the consensus is wrong, not that
they are -- the case where suspending them destroys the only correct signal in the batch. It is
raised, loudly, for a human.

`low_corrected_agreement` is a systematic reading of an ambiguous rule, which looks identical
to carelessness from here. A human reads the items.
"""


def _should_suspend(flags: Sequence[str]) -> bool:
    return any(flag in flags for flag in SUSPENDING_FLAGS)


def reliability_weights(scores: Sequence[AnnotatorScore], floor: float = 0.1) -> dict[str, float]:
    """Vote weights from measured reliability, for `quality.weighted_vote`.

    Suspended annotators get zero. Everybody else gets their leave-one-out accuracy, floored
    so that one bad batch does not erase an annotator entirely.

    Worth stating what this cannot fix: these weights were estimated from the same corpus
    they are about to be applied to, so a confident majority partly reinforces itself. That is
    why `weighted_vote` is off by default and why the honest version of this takes its weights
    from an independent honeypot history.
    """
    return {
        score.annotator: 0.0 if score.suspended else max(floor, score.leave_one_out_kappa) for score in scores
    }


def honeypot_report(annotations: Sequence[Annotation], items: Mapping[str, Item]) -> dict[str, object]:
    """Honeypot outcomes, per item and in total.

    Reported per item as well as per annotator because a honeypot that *everybody* fails is
    not a queue full of spammers: it is a honeypot whose declared answer is wrong, or an item
    whose correct answer the guideline does not actually determine. Those get retired, and a
    pipeline that cannot see the difference suspends its whole workforce.
    """
    per_item: dict[str, dict[str, int]] = {}
    for annotation in annotations:
        item = items.get(annotation.item_id)
        if item is None or not item.is_honeypot:
            continue
        row = per_item.setdefault(annotation.item_id, {"seen": 0, "correct": 0})
        row["seen"] += 1
        row["correct"] += int(annotation.label == item.honeypot)
    suspect_items = sorted(
        item_id
        for item_id, row in per_item.items()
        if row["seen"] >= 3 and row["correct"] / row["seen"] <= 0.34
    )
    seen = sum(row["seen"] for row in per_item.values())
    correct = sum(row["correct"] for row in per_item.values())
    return {
        "honeypot_items": len(per_item),
        "annotations": seen,
        "accuracy": 0.0 if seen == 0 else round(correct / seen, 6),
        "per_item": per_item,
        "suspect_honeypots": suspect_items,
        "note": (
            "A honeypot nearly everybody fails is usually a wrong answer key or an item the "
            "guideline does not determine. Retire it before suspending anybody over it."
        ),
    }


def unresolved_share(gold: Mapping[str, GoldLabel]) -> float:
    if not gold:
        return 0.0
    return sum(1 for label in gold.values() if not label.resolved) / len(gold)
