"""The data contracts. `Annotation` and `GoldLabel` are the ones that matter.

Three ideas are kept separate here that annotation tools usually conflate, and every
conflation produces a dataset that is confidently wrong in a way nobody can see afterwards.

**An annotation is evidence, not truth.** It carries who produced it, when, against which
*version of the guideline*, and how long they spent. A row that has lost the annotator id
cannot be used to measure agreement; a row that has lost the guideline version cannot be
pooled with anything, because agreement computed across a guideline change measures the
change.

**A gold label is a derived object with a provenance.** It says which annotations produced
it, by what rule, and how much support it had. `GoldLabel` can also be *unresolved*, which
is the state most pipelines cannot express -- and being unable to say "we do not know" is
what turns a three-way split into a confident majority of two.

**An annotator has a measured reliability, and that measurement must not be circular.**
Scoring an annotator against a gold label their own annotation helped create makes a
careless annotator look accurate -- worse, it makes a *colluding pair* look like the ground
truth. `AnnotatorScore` is therefore always leave-one-out, and the field is named to say so.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Resolution(StrEnum):
    """How a gold label was arrived at -- or why there is not one."""

    UNANIMOUS = "unanimous"
    MAJORITY = "majority"
    WEIGHTED = "weighted"
    """A majority weighted by measured annotator reliability."""

    ADJUDICATED = "adjudicated"
    """A human reviewer decided. Outranks every rule, and is recorded as such."""

    UNRESOLVED = "unresolved"
    """No rule reached the required support.

    A first-class outcome, not an error. The alternative -- promoting a bare majority of
    two out of three to gold -- is how a guideline ambiguity becomes a training label, and
    it is invisible afterwards because the row looks exactly like an easy one.
    """

    SINGLE = "single"
    """One annotation, and the configuration allows single-annotation gold.

    Recorded distinctly because it is a *policy* decision rather than a measurement: an item
    one person labelled has no measured agreement whatever the coefficient over the corpus
    says.
    """


class Verdict(StrEnum):
    """What the pipeline concluded about a whole batch."""

    SHIP = "ship"
    HOLD = "hold"
    REJECT = "reject"


class Reason(StrEnum):
    """Why. Recorded, because "hold" alone sends nobody to the right investigation."""

    AGREEMENT_BELOW_FLOOR = "agreement_below_floor"
    INTERVAL_TOO_WIDE = "interval_too_wide"
    """The point estimate cleared the floor and its confidence interval did not.

    Distinct from the above on purpose: the remedy is more items, not better annotators."""

    COVERAGE_TOO_LOW = "coverage_too_low"
    TOO_MANY_UNRESOLVED = "too_many_unresolved"
    HONEYPOT_FAILURES = "honeypot_failures"
    ANNOTATOR_SUSPENDED = "annotator_suspended"
    GUIDELINE_MIXED = "guideline_mixed"
    """Annotations against more than one guideline version were pooled.

    Refused rather than reported, because the resulting coefficient is a measurement of the
    guideline edit and there is no way to tell from the number."""

    SINGLE_CLASS = "single_class"
    OK = "ok"


class LabelSchema(BaseModel):
    """The label set for a task, and whether it is ordered.

    Ordered-ness is declared rather than inferred. Nominal agreement charges `none vs severe`
    and `mild vs severe` identically, which understates agreement on a scale and has sent
    more than one team into a retraining cycle it did not need -- and inferring the order
    from the data (alphabetically, say) would score `mild < none < severe` while looking
    like it worked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    labels: tuple[str, ...]
    ordinal: bool = False
    description: str = ""

    @model_validator(mode="after")
    def _sane(self) -> LabelSchema:
        if len(self.labels) < 2:
            raise ValueError(
                f"{self.name} has {len(self.labels)} label(s): a task with one label has "
                "nothing to disagree about, and every agreement coefficient is undefined on it"
            )
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"{self.name} repeats a label: {self.labels}")
        return self

    def validate_label(self, label: str) -> str:
        if label not in self.labels:
            raise ValueError(
                f"{label!r} is not in schema {self.name} {self.labels}. An out-of-schema label "
                "is a bug in the annotation tool or a stale guideline, and silently accepting "
                "it would put a class in the dataset that no model consumer knows about."
            )
        return label


class Guideline(BaseModel):
    """A versioned annotation guideline.

    The version is on every annotation because it is the only way to notice the most
    expensive mistake in annotation projects: editing the guideline mid-batch and then
    computing agreement across the edit. The coefficient drops, the team retrains the
    annotators, and the annotators were never the problem.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    schema_name: str
    summary: str = ""
    changed: str = ""
    """What this version changed, in one line. Read during an incident, not before."""

    @field_validator("version")
    @classmethod
    def _shape(cls, value: str) -> str:
        if not value or any(character in value for character in " \t/\\"):
            raise ValueError(f"a guideline version must be non-empty and path-safe: {value!r}")
        return value


class Item(BaseModel):
    """One thing to be labelled."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    text: str
    task: str
    meta: dict[str, Any] = Field(default_factory=dict)
    honeypot: str = ""
    """The known-correct label, for a seeded quality-control item; empty otherwise.

    Held on the item rather than in a side table so it travels with the corpus, and *never*
    returned by the serving API -- see `api/schemas.py`. A honeypot whose answer is visible
    in the payload measures nothing.
    """

    @property
    def is_honeypot(self) -> bool:
        return bool(self.honeypot)

    def digest(self) -> str:
        """A hash of the content, for detecting the same item arriving twice under two ids.

        A duplicated item is not harmless: the same annotator labels it twice, the pair looks
        like two independent observations, and agreement is inflated by a quantity nobody has
        measured.
        """
        return hashlib.sha256(self.text.strip().lower().encode("utf-8")).hexdigest()[:16]


class Annotation(BaseModel):
    """One annotator's label for one item. Evidence, not truth."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    annotator: str
    label: str
    guideline: str
    """The guideline version this annotation was produced against."""

    at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    seconds: float = Field(default=0.0, ge=0.0)
    """Time on task. Used by the spam checks, and by nothing else.

    Not a quality signal on its own: fast can mean fluent. It becomes a signal in
    combination with a label distribution that does not depend on the item."""

    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str = ""

    @field_validator("annotator", "item_id", "label")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an annotation needs an item, an annotator and a label")
        return value


class GoldLabel(BaseModel):
    """A derived label, with its provenance and its support."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    label: str | None
    """`None` when unresolved. Not a sentinel string: a label of `"unresolved"` ends up in
    somebody's training set as a class."""

    resolution: Resolution
    support: float
    """Share of the (possibly weighted) vote behind the label. 1.0 when unanimous."""

    annotators: tuple[str, ...]
    guideline: str
    distribution: dict[str, float] = Field(default_factory=dict)
    """The whole vote, kept. A model consumer who wants soft labels needs it, and an
    adjudicator needs to see what the disagreement actually was."""

    note: str = ""

    @property
    def resolved(self) -> bool:
        return self.label is not None


class AnnotatorScore(BaseModel):
    """A measured, non-circular estimate of one annotator's reliability."""

    model_config = ConfigDict(frozen=True)

    annotator: str
    items: int
    leave_one_out_accuracy: float
    """Agreement with the gold label computed from *everyone else's* annotations.

    Named at this length because the short name -- `accuracy` -- is the bug. Scoring an
    annotator against a gold label their own vote helped produce rewards them for voting,
    and rewards a colluding pair most of all. `scripts/circularity_demo.py` measures the
    size of the inflation.
    """

    leave_one_out_kappa: float = 0.0
    """The same comparison, corrected for chance.

    An annotator's raw agreement with the consensus is misleading in exactly the way raw
    agreement between annotators is: on a corpus that is 78% one class, an annotator who always
    picks that class agrees with the consensus 78% of the time while measuring nothing. The
    expected agreement here is what this annotator's *own* label distribution would score
    against the consensus distribution by chance, and the coefficient is
    `(observed - expected) / (1 - expected)`.

    Zero means "no better than this annotator's own habits applied at random". Negative means
    systematically worse than chance, which is the signature of a colluding pair -- they agree
    with each other, so they disagree with everybody else more often than random labelling
    would.
    """

    honeypot_items: int = 0
    honeypot_accuracy: float | None = None
    """Against known answers. The only *absolute* measurement available, and by itself too
    sparse to act on -- hence both numbers."""

    mean_seconds: float = 0.0
    label_entropy: float = 0.0
    """Entropy of this annotator's label distribution, in bits.

    Near zero means one label for nearly everything, which is the signature of a
    straight-liner and also of an annotator given a genuinely lopsided sample. The checks
    in `quality.py` require *both* a low entropy and an unusually low time on task before
    they conclude anything."""

    suspended: bool = False
    flags: tuple[str, ...] = ()


class BatchReport(BaseModel):
    """What the pipeline concluded about a batch, and the evidence for it."""

    verdict: Verdict
    reason: Reason
    detail: str = ""
    task: str = ""
    guideline: str = ""
    items: int = 0
    annotations: int = 0
    resolved: int = 0
    unresolved: int = 0
    coverage: float = 0.0
    """Share of items with at least the configured number of independent annotations."""

    agreement: dict[str, float | int | str] = Field(default_factory=dict)
    interval: tuple[float, float] | None = None
    raw_agreement: float = 0.0
    """The uncorrected number, kept next to the corrected one. The comparison is the point,
    and a report that quotes only the corrected coefficient asks to be believed."""

    scores: list[AnnotatorScore] = Field(default_factory=list)
    suspended: tuple[str, ...] = ()
    excluded_by_hand: tuple[str, ...] = ()
    """Annotators dropped from this batch by an operator rather than by a rule.

    Recorded on the report, and printed by every renderer, because excluding an annotator is
    the easiest way to make a failing batch pass and the hardest thing to notice afterwards.
    A what-if analysis is a legitimate and useful thing to run -- `lq batch --exclude dev`
    answers "is this one person the reason we are below the floor?" in a second -- but a
    *shipped* batch that had somebody removed by hand has to say so on its face."""
    at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))

    def dump(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "reason": self.reason.value,
            "detail": self.detail,
            "task": self.task,
            "guideline": self.guideline,
            "items": self.items,
            "annotations": self.annotations,
            "resolved": self.resolved,
            "unresolved": self.unresolved,
            "coverage": round(self.coverage, 6),
            "agreement": self.agreement,
            "interval": None if self.interval is None else [round(value, 6) for value in self.interval],
            "raw_agreement": round(self.raw_agreement, 6),
            "suspended": list(self.suspended),
            "excluded_by_hand": list(self.excluded_by_hand),
            "scores": [score.model_dump() for score in self.scores],
        }
