"""The eval harness and the promotion gate.

Three things are measured that a single-mode RAG system does not have to
measure, and each one gates separately:

**Mode accuracy.** Whether the router sent the question to the right mode. It
is separate from answer quality because the two fail independently, and
because a router regression is invisible in an aggregate quality score: the
local path answers a global question fluently and faithfully, just about the
wrong scope.

**Abstention.** Whether questions the corpus cannot answer are refused. Gated
absolutely, with no tolerance band, for the same reason isolation is gated
absolutely in a multi-tenant system: an answer invented for a question the
corpus does not cover is not a degraded answer, it is a different and worse
kind of output, and "we only fabricate 3% of the time" is not a position.

**The vector baseline.** The same questions answered by plain dense retrieval
over the same chunks. Without it, the graph's numbers are unfalsifiable --
they show the system works, not that the graph contributed. The harness runs
both and reports the delta.

The gate has two parts, and both must pass: absolute thresholds (quality is
acceptable) AND no regression against the committed baseline (this change did
not make it worse). Absolute thresholds alone let quality erode a little at a
time, with every individual step still above the line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from kgrag.eval.judges import Scores, is_refusal, score_all
from kgrag.logging_setup import get_logger
from kgrag.models import Answer, RetrievalMode
from kgrag.service import GraphRagService
from kgrag.settings import Settings

log = get_logger(__name__)

# Metrics compared against the committed baseline. `abstention_rate` is
# deliberately absent -- it is gated absolutely below, not with a tolerance.
COMPARED = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "mode_accuracy",
)


@dataclass
class GoldenExample:
    id: str
    question: str
    mode: str = "any"
    expected_terms: list[str] = field(default_factory=list)
    expected_docs: list[str] = field(default_factory=list)
    must_abstain: bool = False
    note: str = ""


@dataclass
class ExampleResult:
    id: str
    question: str
    expected_mode: str
    actual_mode: str
    mode_correct: bool
    abstained: bool
    must_abstain: bool
    scores: Scores
    answer: str = ""
    fell_back: bool = False


@dataclass
class EvalReport:
    examples: int = 0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    mode_accuracy: float = 0.0
    abstention_rate: float = 0.0
    fallback_rate: float = 0.0
    precision_examples: int = 0
    baseline_faithfulness: float = 0.0
    baseline_context_recall: float = 0.0
    baseline_context_precision: float = 0.0
    results: list[ExampleResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value for key, value in asdict(self).items() if key not in {"results", "failures"}
        }

    def format_table(self) -> str:
        lines = [
            f"Golden set: {self.examples} examples",
            "",
            f"  faithfulness        {self.faithfulness:.3f}"
            f"   (vector baseline {self.baseline_faithfulness:.3f})",
            f"  answer_relevancy    {self.answer_relevancy:.3f}",
            f"  context_precision   {self.context_precision:.3f}"
            f"   (vector baseline {self.baseline_context_precision:.3f};"
            f" {self.precision_examples} labelled examples)",
            f"  context_recall      {self.context_recall:.3f}"
            f"   (vector baseline {self.baseline_context_recall:.3f})",
            f"  mode_accuracy       {self.mode_accuracy:.3f}",
            f"  abstention          {self.abstention_rate:.3f}  (must be 1.000)",
            f"  fallback_rate       {self.fallback_rate:.3f}",
        ]
        return "\n".join(lines)


def load_golden(path: Path) -> list[GoldenExample]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [GoldenExample(**row) for row in data.get("examples", [])]


def _mode_correct(expected: str, actual: RetrievalMode, fell_back: bool) -> bool:
    """Was the question routed acceptably?

    ``any`` accepts anything, and is used for the fallback and abstention
    examples, where the mode is not the thing under test.

    A ``local`` question answered by the VECTOR fallback counts as correct.
    That is not leniency: the router declining a weak subgraph and falling back
    is the designed behaviour, and scoring it as a routing error would create
    pressure to remove the very guard that prevents confident answers from
    wrong subgraphs. The fallback RATE is reported separately so that
    "fallback is working" never hides "fallback is happening constantly".
    """
    if expected == "any":
        return True
    if expected == "local":
        return actual is RetrievalMode.LOCAL or (fell_back and actual is RetrievalMode.VECTOR)
    if expected == "global":
        return actual is RetrievalMode.GLOBAL
    return actual.value == expected


def _contexts(answer: Answer) -> list[str]:
    return [unit.text for unit in answer.context_units]


def run_eval(
    service: GraphRagService, settings: Settings, baseline_service: GraphRagService | None = None
) -> EvalReport:
    """Run the golden set, plus the vector-only baseline on the same questions."""
    examples = load_golden(settings.resolved_path(settings.eval.golden_path))
    report = EvalReport(examples=len(examples))

    totals = dict.fromkeys(("faithfulness", "answer_relevancy", "context_recall"), 0.0)
    precision_total = 0.0
    precision_count = 0
    mode_hits = 0
    abstain_expected = 0
    abstain_correct = 0
    fell_back = 0
    baseline_faith = 0.0
    baseline_recall = 0.0
    baseline_precision = 0.0
    baseline_precision_count = 0
    scored = 0

    for example in examples:
        answer = service.answer(example.question)
        contexts = _contexts(answer)
        doc_ids = sorted({d for unit in answer.context_units for d in unit.doc_ids})

        scores = score_all(
            question=example.question,
            answer=answer.answer,
            contexts=contexts,
            expected_terms=example.expected_terms,
            expected_docs=example.expected_docs,
            doc_ids=doc_ids,
            per_unit_docs=[list(unit.doc_ids) for unit in answer.context_units],
        )
        correct_mode = _mode_correct(example.mode, answer.mode, answer.degraded)
        mode_hits += int(correct_mode)
        if answer.degraded:
            fell_back += 1

        if example.must_abstain:
            abstain_expected += 1
            refused = answer.abstained or is_refusal(answer.answer)
            abstain_correct += int(refused)
            if not refused:
                report.failures.append(
                    f"{example.id}: answered a question it should have refused -- "
                    f"{answer.answer[:120]!r}"
                )
        else:
            # Abstention examples are excluded from the quality averages. A
            # refusal scores 1.0 on faithfulness by construction, so including
            # them would inflate the headline number by however many refusals
            # the set happens to contain.
            scored += 1
            for key in totals:
                totals[key] += getattr(scores, key)
            if scores.context_precision is not None:
                precision_total += scores.context_precision
                precision_count += 1
            if scores.context_recall < 0.5 and example.expected_docs:
                report.failures.append(
                    f"{example.id}: retrieval missed the expected document(s) "
                    f"{example.expected_docs} (got {doc_ids[:5]})"
                )

        if not correct_mode:
            report.failures.append(
                f"{example.id}: expected mode {example.mode}, got {answer.mode.value}"
            )

        report.results.append(
            ExampleResult(
                id=example.id,
                question=example.question,
                expected_mode=example.mode,
                actual_mode=answer.mode.value,
                mode_correct=correct_mode,
                abstained=answer.abstained,
                must_abstain=example.must_abstain,
                scores=scores,
                answer=answer.answer[:400],
                fell_back=answer.degraded,
            )
        )

        if baseline_service is not None and not example.must_abstain:
            base = baseline_service.answer(example.question, RetrievalMode.VECTOR)
            base_docs = sorted({d for unit in base.context_units for d in unit.doc_ids})
            base_scores = score_all(
                question=example.question,
                answer=base.answer,
                contexts=_contexts(base),
                expected_terms=example.expected_terms,
                expected_docs=example.expected_docs,
                doc_ids=base_docs,
                per_unit_docs=[list(unit.doc_ids) for unit in base.context_units],
            )
            baseline_faith += base_scores.faithfulness
            baseline_recall += base_scores.context_recall
            if base_scores.context_precision is not None:
                baseline_precision += base_scores.context_precision
                baseline_precision_count += 1

    denominator = max(scored, 1)
    report.faithfulness = round(totals["faithfulness"] / denominator, 4)
    report.answer_relevancy = round(totals["answer_relevancy"] / denominator, 4)
    # Averaged over LABELLED examples only; `precision_examples` records how
    # many that was, so a shrinking denominator is visible rather than silent.
    report.context_precision = (
        round(precision_total / precision_count, 4) if precision_count else 1.0
    )
    report.precision_examples = precision_count
    report.context_recall = round(totals["context_recall"] / denominator, 4)
    report.mode_accuracy = round(mode_hits / max(len(examples), 1), 4)
    report.abstention_rate = (
        round(abstain_correct / abstain_expected, 4) if abstain_expected else 1.0
    )
    report.fallback_rate = round(fell_back / max(len(examples), 1), 4)
    report.baseline_faithfulness = round(baseline_faith / denominator, 4)
    report.baseline_context_recall = round(baseline_recall / denominator, 4)
    report.baseline_context_precision = (
        round(baseline_precision / baseline_precision_count, 4) if baseline_precision_count else 0.0
    )
    return report


# --------------------------------------------------------------------------- #
# the promotion gate
# --------------------------------------------------------------------------- #


def check_thresholds(report: EvalReport, settings: Settings) -> list[str]:
    failures: list[str] = []
    checks = (
        ("faithfulness", report.faithfulness, settings.eval.min_faithfulness),
        ("answer_relevancy", report.answer_relevancy, settings.eval.min_answer_relevancy),
        ("context_precision", report.context_precision, settings.eval.min_context_precision),
        ("context_recall", report.context_recall, settings.eval.min_context_recall),
        ("mode_accuracy", report.mode_accuracy, settings.eval.min_mode_accuracy),
    )
    failures.extend(
        f"{name} {value:.3f} is below the threshold {threshold:.3f}"
        for name, value, threshold in checks
        if value < threshold
    )
    if report.abstention_rate < 1.0:
        # No tolerance band. Answering a question the corpus cannot answer is
        # a category error, not a quality shortfall.
        failures.append(
            f"abstention_rate {report.abstention_rate:.3f} is below 1.000: the system "
            "answered a question it should have refused"
        )
    return failures


def compare_to_baseline(
    report: EvalReport, baseline: dict[str, Any], tolerance: float
) -> list[str]:
    regressions: list[str] = []
    for metric in COMPARED:
        previous = baseline.get(metric)
        if previous is None:
            continue
        current = getattr(report, metric)
        if current < previous - tolerance:
            regressions.append(
                f"{metric} regressed: {current:.3f} vs baseline {previous:.3f} "
                f"(tolerance {tolerance:.3f})"
            )
    if baseline.get("abstention_rate", 1.0) > report.abstention_rate:
        regressions.append(
            f"abstention_rate regressed: {report.abstention_rate:.3f} vs "
            f"{baseline['abstention_rate']:.3f}"
        )
    return regressions


def load_baseline(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_baseline(report: EvalReport, path: Path) -> None:
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
