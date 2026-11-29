"""Measuring entity resolution against the labelled set.

Reports precision and recall overall *and* split by difficulty, because the
overall number on a realistic label set is dominated by easy pairs and is
therefore nearly uninformative. A resolver at 0.95 overall and 0.60 on hard
pairs is a resolver that will merge two companies sharing a first word, and
the overall figure hides that completely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from kgrag.models import EntityType, MergeDecision, ResolutionScore
from kgrag.resolve.resolver import STRONG_RULES, EntityResolver

MERGE_RULES = STRONG_RULES | {"fuzzy_high", "embedding", "judge"}


@dataclass
class LabelledPair:
    decision: MergeDecision
    left_type: EntityType
    right_type: EntityType


@dataclass
class ResolutionEvaluation:
    overall: ResolutionScore
    by_difficulty: dict[str, ResolutionScore] = field(default_factory=dict)
    mistakes: list[tuple[LabelledPair, str, float]] = field(default_factory=list)

    def format_table(self) -> str:
        lines = [
            f"{'slice':<12}{'precision':>11}{'recall':>9}{'f1':>8}"
            f"{'tp':>6}{'fp':>5}{'fn':>5}{'tn':>5}",
            "-" * 61,
        ]
        for name, score in [("overall", self.overall), *sorted(self.by_difficulty.items())]:
            lines.append(
                f"{name:<12}{score.precision:>11.3f}{score.recall:>9.3f}{score.f1:>8.3f}"
                f"{score.true_positives:>6}{score.false_positives:>5}"
                f"{score.false_negatives:>5}{score.true_negatives:>5}"
            )
        return "\n".join(lines)


def load_labels(path: Path) -> list[LabelledPair]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[LabelledPair] = []
    for row in data.get("pairs", []):
        left_type = EntityType(row.get("type", "OTHER"))
        right_type = EntityType(row["right_type"]) if "right_type" in row else left_type
        out.append(
            LabelledPair(
                decision=MergeDecision(
                    left=row["left"],
                    right=row["right"],
                    should_merge=bool(row["should_merge"]),
                    difficulty=row.get("difficulty", "easy"),
                    note=row.get("note", ""),
                ),
                left_type=left_type,
                right_type=right_type,
            )
        )
    return out


def evaluate_resolver(
    resolver: EntityResolver,
    pairs: list[LabelledPair],
    contexts: dict[str, str] | None = None,
) -> ResolutionEvaluation:
    """Score the resolver's pairwise decisions.

    Note what this measures and what it does not: it exercises ``decide``, the
    pairwise cascade, not ``resolve``, the clustering. Blocking recall and the
    transitivity guard are therefore *not* covered here -- a pair that the
    real pipeline would never generate as a candidate is still scored. That is
    deliberate (the cascade is what thresholds tune), but it means this number
    is an upper bound on end-to-end recall, and the integration tests cover the
    clustering separately.
    """
    contexts = contexts or {}
    # The surname rule is only sound when the surname is unambiguous in the
    # corpus, so the evaluation must supply the same corpus-level context the
    # pipeline does. Deriving it from the label set itself is what makes the
    # "Tanaka / Akio Tanaka" pair a genuine test rather than a trick question:
    # both Tanakas appear in the labels, so the resolver sees the ambiguity.
    all_names = [p.decision.left for p in pairs] + [p.decision.right for p in pairs]
    all_types: dict[str, EntityType] = {}
    for pair in pairs:
        all_types[pair.decision.left] = pair.left_type
        all_types[pair.decision.right] = pair.right_type
    contested = EntityResolver.ambiguous_surnames(all_names, all_types)

    counters: dict[str, dict[str, int]] = {}
    mistakes: list[tuple[LabelledPair, str, float]] = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for pair in pairs:
        types = {pair.decision.left: pair.left_type, pair.decision.right: pair.right_type}
        record = resolver.decide(
            pair.decision.left,
            pair.decision.right,
            types,
            contexts,
            ambiguous_surnames=contested,
        )
        merged = record.rule in MERGE_RULES

        if merged and pair.decision.should_merge:
            key = "tp"
        elif merged:
            key = "fp"
        elif pair.decision.should_merge:
            key = "fn"
        else:
            key = "tn"

        if key in {"fp", "fn"}:
            mistakes.append((pair, record.rule, record.score))

        totals[key] += 1
        bucket = counters.setdefault(pair.decision.difficulty, {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
        bucket[key] += 1

    def to_score(counts: dict[str, int]) -> ResolutionScore:
        return ResolutionScore(
            true_positives=counts["tp"],
            false_positives=counts["fp"],
            false_negatives=counts["fn"],
            true_negatives=counts["tn"],
        )

    return ResolutionEvaluation(
        overall=to_score(totals),
        by_difficulty={name: to_score(counts) for name, counts in counters.items()},
        mistakes=mistakes,
    )
