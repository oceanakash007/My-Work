"""Confidence: a reproducible score built out of stated evidence.

A number between 0 and 1 attached to an extracted value is the easiest thing in
this domain to fabricate, and the most consequential. A threshold is set against
it, a review queue is filled from it, and an auditor will eventually ask what it
means. So this module is explicit about what it is and is not.

**It is not a probability.** Nothing here is calibrated against a labelled
population, and a field scoring 0.9 is not "90% likely correct". Presenting it as
one would be a lie with a decimal point.

**It is a weighted sum of named signals**, every one of which is recorded on the
field. That gives three properties that matter more than calibration:

* *Explicability* — "0.62: matched a fallback pattern, found outside the expected
  clause, value stated in words rather than figures" is something a reviewer can
  act on.
* *Monotonicity* — more corroboration never lowers the score, so a reviewer's
  intuition about the ordering is reliable even where the absolute value is not.
* *Tunability* — because the signals are named and counted, the threshold can be
  set from observed correction rates per signal rather than guessed. The
  procedure is in `docs/OPERATIONS.md`, and it is the only defensible way to
  choose the number.

When a real model does the extraction (`extraction.provider=openai`), its
self-reported confidence becomes one more signal here rather than the answer —
a model's own certainty is famously uncorrelated with its correctness, and using
it alone is how a confidently wrong liability cap gets auto-accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Each signal is a (delta, reason) pair. The deltas are small and additive on
# purpose: a single signal should never be able to carry a field over the
# threshold by itself, and no single signal should sink one either.
SIGNALS: dict[str, tuple[float, str]] = {
    "pattern_primary": (0.00, "matched the most explicit pattern for this field"),
    "pattern_fallback": (-0.10, "matched a fallback pattern, not the most explicit one"),
    "in_hinted_clause": (0.05, "found inside the clause this field belongs to"),
    "outside_hinted_clause": (-0.12, "found outside the clause this field belongs to"),
    "no_clause_context": (-0.06, "the document has no clause structure to check against"),
    "bracketed_figure": (0.05, "the number is stated as a figure in brackets, the drafting convention"),
    "words_only": (-0.15, "the number is written in words only, with no figure to check it against"),
    "defined_term_nearby": (0.04, "the matched text sits beside the defined term for this field"),
    "expected_page": (0.02, "found on the page where this field usually appears"),
    "single_candidate": (0.05, "no other text in the document matched this field"),
    "multiple_candidates": (-0.14, "several passages matched; the highest-scoring one was taken"),
    "contradicted": (-0.30, "another passage in the document gives a different value"),
    "span_anchored": (0.03, "the exact quoted span was located on the page"),
    "block_anchored_only": (-0.05, "only the surrounding paragraph could be located, not the exact span"),
    "model_confident": (0.03, "the extraction model reported high confidence"),
    "model_unsure": (-0.20, "the extraction model reported low confidence"),
    "unit_ambiguous": (-0.18, "the unit had to be inferred rather than read"),
    "cross_page": (-0.08, "the value and its context are on different pages"),
}

FLOOR = 0.05
CEILING = 0.99


@dataclass
class Score:
    """A confidence score under construction, with its reasons."""

    base: float
    applied: list[str] = field(default_factory=list)

    def add(self, signal: str) -> Score:
        if signal not in SIGNALS:  # pragma: no cover - a typo in a rule
            raise KeyError(f"unknown confidence signal: {signal}")
        self.applied.append(signal)
        return self

    @property
    def value(self) -> float:
        total = self.base + sum(SIGNALS[signal][0] for signal in self.applied)
        return round(max(FLOOR, min(CEILING, total)), 4)

    @property
    def reasons(self) -> list[str]:
        """Human-readable, and ordered worst-first.

        Worst-first because a reviewer reads the first line and wants the reason
        it was flagged, not the reasons it was nearly fine.
        """
        ordered = sorted(self.applied, key=lambda signal: SIGNALS[signal][0])
        return [SIGNALS[signal][1] for signal in ordered if SIGNALS[signal][0] != 0.0]

    def explain(self) -> list[dict[str, object]]:
        """The full arithmetic, for the review UI and for `di explain`."""
        return [{"signal": signal, "delta": SIGNALS[signal][0], "why": SIGNALS[signal][1]} for signal in self.applied]


def describe_signals() -> list[dict[str, object]]:
    """Every signal and its weight, for the documentation and for `di signals`.

    Exposed as a command because a threshold nobody can inspect is a threshold
    nobody can defend, and the first question in a model-risk review is "what
    goes into that number".
    """
    return [
        {"signal": name, "delta": delta, "why": why}
        for name, (delta, why) in sorted(SIGNALS.items(), key=lambda item: item[1][0])
    ]
