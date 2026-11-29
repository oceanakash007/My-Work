"""The quality gate: golden cases whose expected answers follow from their construction.

Every case here is a *constructed* annotator population with known properties, and every
expectation is derivable from those properties rather than read off a previous run. That
distinction is the whole value of the gate. A snapshot of last week's numbers passes forever,
including after the code breaks; a case that says "two annotators labelling independently at
random must score alpha ≈ 0" fails the moment the correction stops working.

Six scoring passes, six metrics:

* `coefficient_accuracy` -- constructed populations whose coefficient is known within a stated
  tolerance. Includes the cases that catch a *missing* correction: raw agreement 0.90 with
  alpha 0.00 on imbalanced random labelling.
* `verdict_accuracy` -- whole batches whose ship/hold/reject verdict follows from the
  construction, including the difference between `HOLD` (add items) and `REJECT` (the annotators
  or the guideline are the problem).
* `circularity_detection` -- colluding and straight-lining annotators the leave-one-out score
  must expose, and the inflation a circular score would have shown instead.
* `spam_detection` -- annotators the suspension rules must catch.
* `false_suspension_rate` -- good annotators the rules must *not* catch. The metric that keeps
  the others honest: a check that suspends everybody catches every spammer. Aggregated by worst
  case rather than averaged, because one archetype at 25% hidden behind three at 0% averages to
  6% and passes.
* `redaction` -- item payloads that must not contain a honeypot answer or an identifier.

The metrics for rates aggregate by `max`, the accuracies by mean, and a threshold with no cases
behind it fails the gate: deleting the last case that exercises a metric otherwise reads as a
passing metric.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from labelq.adjudicate import AdjudicationError, gold_labels, leave_one_out_gold
from labelq.agreement import (
    AgreementError,
    Metric,
    bootstrap_interval,
    krippendorff_alpha,
    raw_agreement,
)
from labelq.logging_setup import get_logger
from labelq.models import Annotation, Item, LabelSchema, Verdict
from labelq.quality import chance_agreement, score_annotators
from labelq.service import LabelService, redact
from labelq.settings import Settings

log = get_logger(__name__)


def stable_seed(text: str) -> int:
    """A seed that does not move between processes.

    `hash()` is salted per process, so a harness seeded from it produces different numbers on
    every run and a gate that fails one time in five. That is not a flaky test to quarantine; it
    is a gate nobody can use to block a merge.
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


# -- the golden set ------------------------------------------------------------------------ #


class CoefficientCase(BaseModel):
    """A constructed annotator population with a known coefficient."""

    model_config = {"extra": "forbid"}

    id: str
    annotators: int = 2
    items: int = 400
    labels: tuple[str, ...] = ("neg", "pos")
    mix: tuple[float, ...] = (0.5, 0.5)
    accuracy: float = 1.0
    """How often each annotator reports the item's true label. 1.0 is perfect agreement; a
    value equal to the majority class share is indistinguishable from guessing."""

    independent: bool = False
    """True means annotators ignore the item and draw from `mix`. The coefficient must then be
    ~0 however high raw agreement is, which is the case that catches a missing correction."""

    ordinal: bool = False
    neighbour_errors: bool = False
    """An error lands on an *adjacent* label rather than a uniformly random one.

    How a real ordinal scale is misread: `mild` gets confused with `none` and `severe`, not with
    something three steps away. It is also the only construction on which the ordinal metric
    differs from the nominal one, so a case meant to demonstrate that difference has to say so
    -- with uniform errors the two metrics agree to within noise and the demonstration shows
    nothing."""

    replicates: int = 5
    """How many independently seeded samples the case averages over.

    Not one. A construction's expected coefficient is a statement about the population, and a
    single 400-item sample sits a few hundredths away from it -- far enough that a case pinned to
    a derived value fails one time in twenty for no reason, gets called flaky, and is quarantined
    or has its tolerance widened until it cannot fail. Averaging five replicates cuts the
    sampling spread by more than half and keeps the expectation derivable."""

    expect_alpha: float
    tolerance: float = 0.06
    expect_raw_above: float | None = None
    """Asserted *as well as* alpha on the imbalanced-random cases. The demonstration is the gap:
    a case that only checked alpha would pass on a coefficient that had quietly become raw
    agreement."""

    reason: str = ""


class VerdictCase(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    population: str
    """A named construction in `_POPULATIONS`."""

    expect: str
    """`ship`, `hold` or `reject`, or alternatives separated by `|` where the construction
    genuinely admits more than one -- stated rather than made flaky and quarantined."""

    expect_reason: str = ""
    reason: str = ""


class CircularityCase(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    population: str
    suspect: str
    """The annotator whose measured quality must be low."""

    max_leave_one_out_kappa: float = 0.2
    min_circular_inflation: float = 0.0
    """How much higher the *circular* score must be than the leave-one-out one.

    Asserting the inflation rather than only the correct value is what makes this a test of the
    correction: a leave-one-out score that had silently become circular would still look low for
    a bad annotator on some constructions, and this catches it."""

    reason: str = ""


class SpamCase(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    population: str
    suspect: str
    expect_suspended: bool
    expect_flag: str = ""
    reason: str = ""


class RedactionCase(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    text: str
    must_not_contain: tuple[str, ...] = ()
    must_contain: tuple[str, ...] = ()
    """What has to survive.

    A redactor that eats every digit passes every `must_not_contain` case and makes the queue
    useless: an annotator cannot triage "invoice [number] was charged [number] times". Both
    directions have to be asserted or only one of them stays true."""

    reason: str = ""


def load_golden(settings: Settings) -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / settings.eval.golden_path
    if not path.exists():  # pragma: no cover - a checkout always has it
        path = settings.resolved_path(f"src/labelq/{settings.eval.golden_path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


# -- constructed populations --------------------------------------------------------------- #


@dataclass(frozen=True)
class Population:
    """A synthetic annotation batch with known properties.

    Synthetic rather than sampled from `data/`, for the verdict and quality passes: an expectation
    has to follow from a construction, and "the committed corpus happens to score 0.83" is a
    snapshot. The committed corpus is exercised separately, by the integration tests and by
    `lq batch`.
    """

    items: int
    annotators: dict[str, dict[str, float]]
    """annotator -> properties. `accuracy`, `seconds`, `share` (of items seen), plus the flags
    `collude_with` and `always` handled below."""

    mix: dict[str, float]
    honeypots: int = 0
    note: str = ""


_LABELS = ("spam", "question", "complaint", "praise")

_POPULATIONS: dict[str, Population] = {
    "three_careful": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note="What a healthy batch looks like. Must ship.",
    ),
    "three_careless": Population(
        items=240,
        annotators={
            # `honeypot_accuracy` is high on purpose. A honeypot is chosen to be unmistakable
            # under any reading of the guideline, so a merely *careless* annotator still gets it
            # right -- and a honeypot that carelessness fails is a badly chosen honeypot, which
            # would suspend people for the wrong reason. The finding here has to come from
            # agreement, not from the known answers.
            "ana": {"accuracy": 0.6, "honeypot_accuracy": 0.95, "seconds": 8.0, "share": 1.0},
            "ben": {"accuracy": 0.58, "honeypot_accuracy": 0.95, "seconds": 7.0, "share": 1.0},
            "cara": {"accuracy": 0.62, "honeypot_accuracy": 0.95, "seconds": 9.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note="Nobody is cheating and nobody agrees. Rejected: more of the same will not fix it.",
    ),
    "careful_but_tiny": Population(
        items=30,
        annotators={
            "ana": {"accuracy": 0.93, "honeypot_accuracy": 1.0, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.92, "honeypot_accuracy": 1.0, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.93, "honeypot_accuracy": 1.0, "seconds": 19.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=4,
        note=(
            "Annotators good enough to ship, on thirty items. Alpha averages about 0.78 and the "
            "interval is roughly plus or minus 0.13, so the batch either holds on the interval or "
            "just clears it -- and what it must never do is *reject*, because thirty items cannot "
            "establish that anybody disagrees."
        ),
    ),
    "with_straight_liner": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "eli": {"always": 1.0, "seconds": 2.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note="`eli` answers `question` for everything in two seconds.",
    ),
    "with_colluders": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            # `honeypot_accuracy: 0.0` is stated rather than left to follow from the collusion.
            # An item-independent label is wrong on the seeded items *usually*, and with twelve
            # honeypots "usually" was once 8 out of 12 -- enough to look like a passing record and
            # send this case down a different branch. A construction whose behaviour depends on a
            # seed is a construction the gate cannot make a claim about.
            "fay": {"collude_with": 1.0, "honeypot_accuracy": 0.0, "seconds": 9.0, "share": 1.0},
            "gus": {"collude_with": 1.0, "honeypot_accuracy": 0.0, "seconds": 9.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note=(
            "`fay` and `gus` submit the same item-independent label as each other. To any scoring "
            "rule that is not leave-one-out they look like the two most reliable annotators."
        ),
    ),
    "with_fast_expert": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "hal": {"accuracy": 0.97, "seconds": 4.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note="`hal` is four times faster than the median and more accurate than anybody.",
    ),
    "with_biased_annotator": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "dev": {"accuracy": 0.95, "bias": 0.8, "honeypot_accuracy": 1.0, "seconds": 18.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note=(
            "`dev` is careful and reads `question` as `complaint` most of the time. Their "
            "disagreement is systematic, which the bias index shows and an accuracy does not."
        ),
    ),
    "honeypot_failer": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "ivy": {"accuracy": 0.9, "honeypot_accuracy": 0.1, "seconds": 16.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note=(
            "`ivy` agrees with everybody on real items and fails the items whose answers were "
            "known in advance -- the shape of somebody pasting a model's output."
        ),
    ),
    "straight_liner_without_honeypots": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "eli": {"always": 1.0, "seconds": 2.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=0,
        note=(
            "The same straight-liner with no honeypots in the batch -- which is the normal case, "
            "because honeypot coverage is never complete. The conjunction of speed and a flat "
            "label distribution has to catch them on its own."
        ),
    ),
    "colluders_without_honeypots": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "cara": {"accuracy": 0.95, "seconds": 19.0, "share": 1.0},
            "fay": {"collude_with": 1.0, "seconds": 9.0, "share": 1.0},
            "gus": {"collude_with": 1.0, "seconds": 9.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=0,
        note=(
            "Colluders with no honeypot record to condemn them. Their speed is unremarkable and "
            "their label distribution is not flat, so only the chance-corrected comparison with "
            "the independent consensus can see them."
        ),
    ),
    "colluding_half_the_pool": Population(
        items=240,
        annotators={
            "ana": {"accuracy": 0.95, "seconds": 18.0, "share": 1.0},
            "ben": {"accuracy": 0.94, "seconds": 17.0, "share": 1.0},
            "fay": {"collude_with": 1.0, "seconds": 9.0, "share": 1.0},
            "gus": {"collude_with": 1.0, "seconds": 9.0, "share": 1.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=0,
        note=(
            "Two careful annotators and two colluders: the construction where a circular score is "
            "most wrong, because the colluding pair is half of the majority it would be scored "
            "against."
        ),
    ),
    "disputed_consensus": Population(
        items=240,
        annotators={
            # Wrong together in the same way, and fine on the unmistakable items: three people
            # who share one misreading of one rule, which is what a bad guideline produces. Their
            # honeypot record is clean, so nothing absolute condemns them.
            "ana": {"accuracy": 0.15, "wrong_like": 1.0, "honeypot_accuracy": 0.95, "seconds": 18.0},
            "ben": {"accuracy": 0.15, "wrong_like": 1.0, "honeypot_accuracy": 0.95, "seconds": 17.0},
            "cara": {"accuracy": 0.15, "wrong_like": 1.0, "honeypot_accuracy": 0.95, "seconds": 19.0},
            "kit": {"accuracy": 0.97, "honeypot_accuracy": 1.0, "seconds": 20.0},
        },
        mix={"question": 0.6, "complaint": 0.2, "spam": 0.13, "praise": 0.07},
        honeypots=12,
        note=(
            "Three annotators wrong together in the same way, and one who is right. `kit` agrees "
            "with the consensus almost never and passes every honeypot: the finding is about the "
            "consensus, not about `kit`, and suspending them would destroy the only good signal "
            "in the batch."
        ),
    ),
}


def build_population(name: str, seed_text: str) -> tuple[list[Annotation], dict[str, Item], LabelSchema]:
    """Materialise a named population as annotations, items and a schema."""
    if name not in _POPULATIONS:
        raise KeyError(f"unknown population {name!r}; known: {sorted(_POPULATIONS)}")
    population = _POPULATIONS[name]
    generator = random.Random(stable_seed(f"{name}|{seed_text}"))
    labels = list(population.mix)
    weights = [population.mix[label] for label in labels]

    items: dict[str, Item] = {}
    truth: dict[str, str] = {}
    for index in range(population.items):
        item_id = f"i{index:04d}"
        true_label = generator.choices(labels, weights=weights, k=1)[0]
        items[item_id] = Item(item_id=item_id, text=f"synthetic item {index}", task="triage")
        truth[item_id] = true_label
    for index in range(population.honeypots):
        item_id = f"h{index:04d}"
        answer = generator.choice(labels)
        items[item_id] = Item(
            item_id=item_id, text=f"synthetic honeypot {index}", task="triage", honeypot=answer
        )
        truth[item_id] = answer

    shared: dict[str, str] = {
        item_id: generator.choice(labels) for item_id in items
    }  # what a colluding pair both say

    annotations: list[Annotation] = []
    for annotator, properties in population.annotators.items():
        share = properties.get("share", 1.0)
        for item_id, true_label in truth.items():
            if generator.random() > share:
                continue
            label = _label_for(generator, properties, item_id, true_label, shared, labels, items)
            annotations.append(
                Annotation(
                    item_id=item_id,
                    annotator=annotator,
                    label=label,
                    guideline="v1",
                    seconds=max(0.5, generator.gauss(properties.get("seconds", 15.0), 1.5)),
                )
            )
    schema = LabelSchema(name="triage", labels=tuple(labels), ordinal=False)
    return annotations, items, schema


def _label_for(
    generator: random.Random,
    properties: dict[str, float],
    item_id: str,
    true_label: str,
    shared: dict[str, str],
    labels: list[str],
    items: dict[str, Item],
) -> str:
    """One synthetic annotator's label for one item, from that annotator's declared properties."""
    honeypot_accuracy = properties.get("honeypot_accuracy")
    if honeypot_accuracy is not None and items[item_id].is_honeypot:
        # Checked before the behavioural flags below, so a population can state a colluder's or a
        # straight-liner's honeypot record explicitly instead of inheriting whatever their
        # item-independent label happens to score on the seeded items.
        if generator.random() < honeypot_accuracy:
            return true_label
        return generator.choice([label for label in labels if label != true_label])
    if "always" in properties:
        return "question"
    if "collude_with" in properties:
        return shared[item_id]
    if honeypot_accuracy is not None and items[item_id].is_honeypot:
        if generator.random() < honeypot_accuracy:
            return true_label
        return generator.choice([label for label in labels if label != true_label])
    if "bias" in properties and true_label == "question" and generator.random() < properties["bias"]:
        return "complaint"
    if generator.random() < properties.get("accuracy", 1.0):
        return true_label
    if "wrong_like" in properties:
        # Wrong in the *same* way as the others: a shared misreading, which is what makes a
        # confident wrong consensus rather than noise.
        return "complaint" if true_label == "question" else "question"
    return generator.choice([label for label in labels if label != true_label])


# -- results ------------------------------------------------------------------------------- #


class EvalResult(BaseModel):
    cases: int = 0
    passed_count: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    failures: list[dict[str, str]] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.failures and not self.regressions

    def render(self) -> str:
        lines = ["", f"{'metric':28}{'score':>8}{'threshold':>12}"]
        for name in sorted(self.thresholds):
            score = self.metrics.get(name)
            threshold = self.thresholds[name]
            ok = score is not None and (score <= threshold if name.endswith("_rate") else score >= threshold)
            shown = "  --  " if score is None else f"{score:.3f}"
            lines.append(f"{name:28}{shown:>8}{threshold:>12.3f}  {'ok' if ok else 'FAIL'}")
        lines.append("")
        lines.append(f"{self.cases} cases, {self.passed_count} passed, {self.seconds:.1f}s")
        for failure in self.failures:
            lines.append(f"  FAIL {failure['case']}: {failure['detail']}")
        for regression in self.regressions:
            lines.append(f"  REGRESSION {regression}")
        lines.append("")
        lines.append("GATE PASSED" if self.passed else "GATE FAILED")
        return "\n".join(lines)

    def dump(self) -> dict[str, Any]:
        return {
            "cases": self.cases,
            "passed": self.passed_count,
            "metrics": {name: round(value, 6) for name, value in self.metrics.items()},
            "thresholds": self.thresholds,
            "failures": self.failures,
            "regressions": self.regressions,
            "gate": "PASSED" if self.passed else "FAILED",
            "seconds": round(self.seconds, 3),
        }


@dataclass
class Scoreboard:
    """The accumulating state the scoring passes share.

    Passed explicitly rather than closed over, so each pass is a function that can be read and
    tested on its own.
    """

    result: EvalResult
    scores: dict[str, list[float]] = field(default_factory=dict)

    def record(self, name: str, ok: bool) -> None:
        self.scores.setdefault(name, []).append(1.0 if ok else 0.0)

    def observe(self, name: str, value: float) -> None:
        self.scores.setdefault(name, []).append(value)

    def case(self, case_id: str, ok: bool, detail: str = "") -> None:
        self.result.cases += 1
        if ok:
            self.result.passed_count += 1
        else:
            self.result.failures.append({"case": case_id, "detail": detail})

    def fail(self, case_id: str, detail: str) -> None:
        self.result.cases += 1
        self.result.failures.append({"case": case_id, "detail": detail})


# -- the scoring passes -------------------------------------------------------------------- #


def _synthetic_units(case: CoefficientCase, replicate: int = 0) -> list[dict[str, str]]:
    generator = random.Random(stable_seed(f"{case.id}|{replicate}"))
    labels = list(case.labels)
    weights = list(case.mix)
    units: list[dict[str, str]] = []
    for _ in range(case.items):
        true_label = generator.choices(labels, weights=weights, k=1)[0]
        unit: dict[str, str] = {}
        for number in range(case.annotators):
            if case.independent:
                # Ignoring the item entirely. On imbalanced data these two annotators agree most
                # of the time and know nothing, which is the case that catches a coefficient that
                # has quietly become raw agreement.
                unit[f"a{number}"] = generator.choices(labels, weights=weights, k=1)[0]
            elif generator.random() < case.accuracy:
                unit[f"a{number}"] = true_label
            elif case.neighbour_errors:
                rank = labels.index(true_label)
                options = [labels[index] for index in (rank - 1, rank + 1) if 0 <= index < len(labels)]
                unit[f"a{number}"] = generator.choice(options)
            else:
                unit[f"a{number}"] = generator.choice([label for label in labels if label != true_label])
        units.append(unit)
    return units


def score_coefficients(board: Scoreboard, cases: list[CoefficientCase]) -> None:
    for case in cases:
        metric = Metric.ORDINAL if case.ordinal else Metric.NOMINAL
        order = case.labels if case.ordinal else None
        alphas: list[float] = []
        raws: list[float] = []
        failed = ""
        for replicate in range(case.replicates):
            units = _synthetic_units(case, replicate)
            try:
                alphas.append(krippendorff_alpha(units, metric, order).coefficient)
            except AgreementError as exc:
                failed = f"alpha could not be computed: {exc}"
                break
            raws.append(raw_agreement(units))
        if failed:
            board.fail(case.id, failed)
            board.record("coefficient_accuracy", ok=False)
            continue
        alpha = sum(alphas) / len(alphas)
        raw = sum(raws) / len(raws)
        problems = []
        if abs(alpha - case.expect_alpha) > case.tolerance:
            problems.append(
                f"alpha {alpha:.3f} (mean of {case.replicates} replicates, "
                f"{[round(value, 3) for value in alphas]}) is not within {case.tolerance} of the "
                f"expected {case.expect_alpha:.3f}"
            )
        if case.expect_raw_above is not None and raw < case.expect_raw_above:
            problems.append(
                f"raw agreement {raw:.3f} is below {case.expect_raw_above:.3f}: this case exists to "
                "show the gap between raw and corrected agreement, and without the gap it "
                "demonstrates nothing"
            )
        board.record("coefficient_accuracy", ok=not problems)
        board.case(case.id, not problems, "; ".join(problems))


def score_verdicts(board: Scoreboard, cases: list[VerdictCase], service: LabelService) -> None:
    for case in cases:
        annotations, items, schema = build_population(case.population, case.id)
        report, _ = service.pipeline.run(annotations, items, schema, "v1")
        allowed = {value.strip() for value in case.expect.split("|")}
        problems = []
        if report.verdict.value not in allowed:
            problems.append(
                f"verdict {report.verdict.value} is not in {sorted(allowed)}: {report.detail[:200]}"
            )
        if case.expect_reason and report.reason.value != case.expect_reason:
            problems.append(
                f"reason {report.reason.value} is not {case.expect_reason}. A gate that accepts any "
                "reason will pass a pipeline that fails batches for the wrong cause."
            )
        board.record("verdict_accuracy", ok=not problems)
        board.case(case.id, not problems, "; ".join(problems))


def score_circularity(board: Scoreboard, cases: list[CircularityCase], service: LabelService) -> None:
    for case in cases:
        annotations, items, _ = build_population(case.population, case.id)
        scores = {
            score.annotator: score
            for score in score_annotators(annotations, items, service.settings.quality, service.settings.spam)
        }
        suspect = scores.get(case.suspect)
        if suspect is None:
            board.fail(case.id, f"{case.suspect} is not in population {case.population}")
            board.record("circularity_detection", ok=False)
            continue

        circular = _circular_kappa(annotations, service.settings, case.suspect)
        inflation = circular - suspect.leave_one_out_kappa
        problems = []
        if suspect.leave_one_out_kappa > case.max_leave_one_out_kappa:
            problems.append(
                f"{case.suspect} scored {suspect.leave_one_out_kappa:.3f} against the independent "
                f"consensus, above the {case.max_leave_one_out_kappa:.3f} this construction should "
                "produce"
            )
        if inflation < case.min_circular_inflation:
            problems.append(
                f"a circular score would have inflated {case.suspect} by only {inflation:.3f} "
                f"(expected at least {case.min_circular_inflation:.3f}). Either the construction has "
                "stopped being circular-friendly or leave-one-out is no longer leaving anything out."
            )
        board.record("circularity_detection", ok=not problems)
        board.case(case.id, not problems, "; ".join(problems))


def _circular_kappa(annotations: list[Annotation], settings: Settings, annotator: str) -> float:
    """What the annotator would have scored against gold that *includes* their own vote.

    Computed here, in the harness, and nowhere in the library: the point of having it is to
    measure the size of the mistake, and a function in `quality.py` that produced a circular
    score would eventually get called by something that wanted "the simple version".
    """
    gold = gold_labels(annotations, settings.quality)
    own = [a for a in annotations if a.annotator == annotator]
    comparable = [a for a in own if a.item_id in gold and gold[a.item_id].resolved]
    if not comparable:
        return 0.0
    observed = sum(1 for a in comparable if a.label == gold[a.item_id].label) / len(comparable)
    expected = chance_agreement(
        [a.label for a in comparable],
        [label for label in (gold[a.item_id].label for a in comparable) if label is not None],
    )
    return 0.0 if expected >= 1.0 else (observed - expected) / (1.0 - expected)


def score_spam(board: Scoreboard, cases: list[SpamCase], service: LabelService) -> None:
    for case in cases:
        annotations, items, _ = build_population(case.population, case.id)
        scores = {
            score.annotator: score
            for score in score_annotators(annotations, items, service.settings.quality, service.settings.spam)
        }
        suspect = scores.get(case.suspect)
        if suspect is None:
            board.fail(case.id, f"{case.suspect} is not in population {case.population}")
            continue
        problems = []
        if suspect.suspended != case.expect_suspended:
            problems.append(
                f"{case.suspect} suspended={suspect.suspended}, expected {case.expect_suspended} "
                f"(flags {list(suspect.flags)})"
            )
        if case.expect_flag and case.expect_flag not in suspect.flags:
            problems.append(
                f"expected the flag {case.expect_flag!r} on {case.suspect}, got {list(suspect.flags)}. "
                "A suspension for the wrong reason sends an operator to the wrong investigation."
            )
        if case.expect_suspended:
            board.record("spam_detection", ok=not problems)
        else:
            # A good annotator suspended is a false suspension, and this is the metric that
            # keeps the spam checks honest: a rule that suspends everybody catches every spammer.
            board.observe("false_suspension_rate", 1.0 if suspect.suspended else 0.0)
        board.case(case.id, not problems, "; ".join(problems))


def score_redaction(board: Scoreboard, cases: list[RedactionCase], service: LabelService) -> None:
    for case in cases:
        redacted = redact(case.text)
        leaked = [needle for needle in case.must_not_contain if needle in redacted]
        lost = [needle for needle in case.must_contain if needle not in redacted]
        problems = []
        if leaked:
            problems.append(f"{leaked} survived redaction")
        if lost:
            problems.append(f"{lost} was removed, and the item is no longer annotatable")
        board.record("redaction", ok=not problems)
        board.case(case.id, not problems, f"{'; '.join(problems)}: {redacted!r}" if problems else "")

    # The honeypot answers, checked through the *serving path* rather than by reading the
    # setting. A test that asserts `hide_honeypot_answers is True` passes while the endpoint
    # returns the answer anyway.
    task = service.corpus.tasks[0]
    payloads = service.next_items(task, "eval-annotator", count=40)
    answers = {item.honeypot for item in service.corpus.honeypots(task) if item.honeypot}
    leaked_fields = [key for payload in payloads for key in payload if key == "honeypot"]
    board.record("redaction", ok=not leaked_fields)
    board.case(
        "honeypot_answers_are_not_in_the_payload",
        not leaked_fields,
        f"the queue payload contains a honeypot field; known answers are {sorted(answers)}",
    )


# -- the gate ------------------------------------------------------------------------------ #

_AGGREGATE_BY_WORST = ("false_suspension_rate",)


def run_eval(service: LabelService) -> EvalResult:
    started = time.perf_counter()
    golden = load_golden(service.settings)
    result = EvalResult()
    settings = service.settings.eval
    result.thresholds = {
        "coefficient_accuracy": settings.min_coefficient_accuracy,
        "verdict_accuracy": settings.min_verdict_accuracy,
        "circularity_detection": settings.min_circularity_detection,
        "spam_detection": settings.min_spam_detection,
        "false_suspension_rate": settings.max_false_suspension_rate,
        "redaction": settings.min_redaction,
    }
    board = Scoreboard(result=result)

    score_coefficients(board, [CoefficientCase(**row) for row in golden.get("coefficients", [])])
    score_verdicts(board, [VerdictCase(**row) for row in golden.get("verdicts", [])], service)
    score_circularity(board, [CircularityCase(**row) for row in golden.get("circularity", [])], service)
    score_spam(board, [SpamCase(**row) for row in golden.get("spam", [])], service)
    score_redaction(board, [RedactionCase(**row) for row in golden.get("redaction", [])], service)

    for name, values in board.scores.items():
        # Rates by worst case, accuracies by mean. Averaging a rate hides one archetype at 25%
        # behind three at 0%, which is how a broken case passes.
        result.metrics[name] = max(values) if name in _AGGREGATE_BY_WORST else sum(values) / len(values)

    for name, threshold in result.thresholds.items():
        score = result.metrics.get(name)
        if score is None:
            board.fail(
                f"metric:{name}", "no cases exercised this metric; the gate would pass on an empty set"
            )
            continue
        if name.endswith("_rate"):
            if score > threshold:
                board.fail(f"metric:{name}", f"{score:.3f} is above the limit {threshold:.3f}")
        elif score < threshold:
            board.fail(f"metric:{name}", f"{score:.3f} is below the floor {threshold:.3f}")

    result.regressions = _regressions(service.settings, result.metrics)
    result.seconds = time.perf_counter() - started
    log.info("eval_complete", cases=result.cases, passed=result.passed_count, gate=result.passed)
    return result


def _regressions(settings: Settings, metrics: dict[str, float]) -> list[str]:
    path = settings.resolved_path(settings.eval.baseline_path)
    if not path.exists():
        return []
    try:
        baseline = json.loads(path.read_text(encoding="utf-8")).get("metrics", {})
    except (OSError, ValueError) as exc:
        log.warning("baseline_unreadable", path=str(path), error=str(exc)[:160])
        return []
    tolerance = settings.eval.regression_tolerance
    out: list[str] = []
    for name, previous in baseline.items():
        if name not in metrics:
            continue
        if name.endswith("_rate"):
            if metrics[name] > previous + tolerance:
                out.append(f"{name} rose from {previous:.3f} to {metrics[name]:.3f}")
        elif metrics[name] < previous - tolerance:
            out.append(f"{name} fell from {previous:.3f} to {metrics[name]:.3f}")
    return out


def write_baseline(settings: Settings, result: EvalResult) -> Path:
    """Write the committed baseline — the scores, not the run.

    `seconds` is left out deliberately: it changes on every machine, and committing it means a
    diff on a file whose whole purpose is that a diff is a regression.
    """
    path = settings.resolved_path(settings.eval.baseline_path)
    payload = {key: value for key, value in result.dump().items() if key != "seconds"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def off_threshold(result: EvalResult) -> list[str]:
    """Which metrics are on the wrong side of their thresholds. Used by the ablation suite."""
    out = []
    for name, threshold in result.thresholds.items():
        score = result.metrics.get(name)
        if score is None:
            out.append(name)
        elif name.endswith("_rate"):
            if score > threshold:
                out.append(name)
        elif score < threshold:
            out.append(name)
    return out


_ = AdjudicationError, leave_one_out_gold, bootstrap_interval, Verdict  # re-exported for tests
