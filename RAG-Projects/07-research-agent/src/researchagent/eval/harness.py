"""The evaluation harness, wired into CI as a gate.

Every example runs the real pipeline: plan, research, report, check. Nothing is
stubbed, because the failures this is meant to catch — a grouping threshold
that stops finding a conflict, a renderer change that drops a citation, a
planner that quietly stops producing a cost sub-question — all live in the
seams between components and are invisible to unit tests of the components.

**Known gaps.** An example may be marked `known_gap` with a reason. It still
runs, it is still scored, and its score is excluded from the headline metric —
but it is reported on every run, so the gap stays visible instead of being
deleted from the golden set the day it starts failing. The two currently marked
are documented in `CHANGELOG.md` with what was tried and why the fix was
rejected: tuning a threshold until one example passes and two others break is
how an evaluation suite becomes a set of regression tests for its own bugs.

**Baselines.** `eval_baseline.json` records the scores of the last accepted
run. A drop beyond `regression_tolerance` fails the build even when every
absolute threshold is still met, which is what catches the slow erosion that
absolute gates miss.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from researchagent.eval import judges
from researchagent.logging_setup import get_logger
from researchagent.service import ResearchService
from researchagent.settings import Settings

log = get_logger(__name__)


@dataclass
class Example:
    """One golden example. Everything is optional except the question."""

    id: str
    question: str
    kind: str = "coverage"
    expect_sources: list[str] = field(default_factory=list)
    expect_conflict: list[str] = field(default_factory=list)
    expect_consensus: list[str] = field(default_factory=list)
    expect_gap: str = ""
    expect_facets: list[str] = field(default_factory=list)
    expect_diversity: bool = True
    known_gap: str = ""
    notes: str = ""


@dataclass
class ExampleResult:
    example: Example
    scores: dict[str, float]
    details: dict[str, str]
    seconds: float
    stop_reason: str
    sources: int
    claims: int

    @property
    def passed(self) -> bool:
        return all(score >= 1.0 if name != "uncited_sentences" else score <= 0.0 for name, score in self.scores.items())


@dataclass
class EvalResult:
    examples: list[ExampleResult]
    metrics: dict[str, float]
    thresholds: dict[str, float]
    failures: list[str]
    known_gaps: list[str]
    regressions: list[str]
    seconds: float

    @property
    def passed(self) -> bool:
        return not self.failures and not self.regressions

    def dump(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "thresholds": self.thresholds,
            "examples": len(self.examples),
            "scored": len([r for r in self.examples if not r.example.known_gap]),
            "passed": len([r for r in self.examples if r.passed and not r.example.known_gap]),
            "known_gaps": self.known_gaps,
            "failures": self.failures,
            "regressions": self.regressions,
            "seconds": round(self.seconds, 3),
            "gate": "PASSED" if self.passed else "FAILED",
        }

    def render(self) -> str:
        lines = ["", "metric                 score   threshold"]
        for name, value in sorted(self.metrics.items()):
            threshold = self.thresholds.get(name)
            mark = "" if threshold is None else ("  ok" if _meets(name, value, threshold) else "  FAIL")
            target = "-" if threshold is None else f"{threshold:.3f}"
            lines.append(f"{name:<22} {value:>6.3f}   {target:>9}{mark}")
        scored = [r for r in self.examples if not r.example.known_gap]
        lines.append("")
        lines.append(
            f"{len(self.examples)} examples, {len(scored)} scored, "
            f"{len([r for r in scored if r.passed])} passed, {len(self.known_gaps)} known gap(s), "
            f"{self.seconds:.1f}s"
        )
        for gap in self.known_gaps:
            lines.append(f"  known gap: {gap}")
        for failure in self.failures:
            lines.append(f"  FAIL: {failure}")
        for regression in self.regressions:
            lines.append(f"  REGRESSION: {regression}")
        lines.append("")
        lines.append("GATE PASSED" if self.passed else "GATE FAILED")
        return "\n".join(lines)


def _shortfall(name: str, value: float) -> float:
    """How comfortably a metric passed; negative means it failed."""
    # Normalised so that 1.0 is a comfortable pass for every metric,
    # including the one that counts defects rather than successes.
    return 1.0 - value if name == "uncited_sentences" else value


def _meets(name: str, value: float, threshold: float) -> bool:
    # One metric counts defects rather than successes, so its comparison runs
    # the other way. Hard-coding the direction per metric name is uglier than a
    # `higher_is_better` flag and much harder to get silently wrong.
    return value <= threshold if name == "uncited_sentences" else value >= threshold


def load_golden(settings: Settings) -> list[Example]:
    path = settings.resolved_path(settings.eval.golden_path)
    if not path.is_file():
        raise FileNotFoundError(f"golden set not found at {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = payload.get("examples", [])
    examples = [Example(**item) for item in items]
    if not examples:
        raise ValueError(f"{path} contains no examples")
    return examples


def _score(service: ResearchService, example: Example) -> ExampleResult:
    started = time.monotonic()
    outcome = service.research(example.question)
    report, markdown, documents = outcome.report, outcome.markdown, outcome.run.documents
    settings = service.settings

    results = [
        judges.judge_citation_integrity(report, markdown, documents, settings),
        judges.judge_claim_grounding(report, markdown, documents, settings),
        judges.judge_uncited(report, markdown, documents, settings),
        judges.judge_plan_coverage(report.plan or outcome.run.plan, example.expect_facets),
        judges.judge_sources(report, example.expect_sources),
        judges.judge_conflict(report, example.expect_conflict),
        judges.judge_consensus(report, example.expect_consensus),
        judges.judge_gap(report, example.expect_gap),
    ]
    if example.expect_diversity:
        results.append(judges.judge_diversity(report))

    return ExampleResult(
        example=example,
        scores={judgement.name: judgement.score for judgement in results},
        details={judgement.name: judgement.detail for judgement in results},
        seconds=round(time.monotonic() - started, 3),
        stop_reason=report.stop_reason.value,
        sources=len(report.bibliography),
        claims=report.claim_count,
    )


def run_eval(service: ResearchService, examples: list[Example] | None = None) -> EvalResult:
    """Score every example and apply the gate.

    Passing `examples` runs a subset, and a subset is deliberately **not**
    compared against the baseline: `eval_baseline.json` records the scores of
    the whole suite, and comparing three examples against it reports a
    regression on every metric the subset happens not to exercise.
    """
    started = time.monotonic()
    settings = service.settings
    whole_suite = examples is None
    examples = examples or load_golden(settings)
    results = [_score(service, example) for example in examples]
    scored = [result for result in results if not result.example.known_gap]

    metrics: dict[str, float] = {}
    for name in sorted({name for result in results for name in result.scores}):
        values = [result.scores[name] for result in scored if name in result.scores]
        if values:
            metrics[name] = round(statistics.fmean(values), 4)
    metrics["mean_sources"] = round(statistics.fmean([r.sources for r in scored] or [0.0]), 3)
    metrics["mean_claims"] = round(statistics.fmean([r.claims for r in scored] or [0.0]), 3)
    metrics["mean_seconds"] = round(statistics.fmean([r.seconds for r in scored] or [0.0]), 3)
    metrics["clean_stop_rate"] = round(
        statistics.fmean([0.0 if r.stop_reason != "complete" else 1.0 for r in scored] or [0.0]), 4
    )

    limits = settings.eval
    thresholds = {
        "citation_integrity": limits.min_citation_integrity,
        "claim_grounding": limits.min_claim_grounding,
        "plan_coverage": limits.min_plan_coverage,
        "consensus_accuracy": limits.min_consensus_accuracy,
        "conflict_recall": limits.min_conflict_recall,
        "source_diversity": limits.min_source_diversity,
        "uncited_sentences": float(limits.max_uncited_sentences),
    }
    failures = [
        f"{name} {metrics[name]:.3f} against threshold {threshold:.3f}"
        for name, threshold in thresholds.items()
        if name in metrics and not _meets(name, metrics[name], threshold)
    ]
    for result in scored:
        if not result.passed:
            # Ranked by how far each metric is from passing, not by raw score:
            # `uncited_sentences` counts defects, so its 0.0 is a pass and
            # sorting on the number alone reported it as every example's worst
            # metric — which hid the real failure in every line of the report.
            worst = min(result.scores, key=lambda name: _shortfall(name, result.scores[name]))
            failures.append(f"{result.example.id}: {worst} — {result.details.get(worst, '')}")

    known_gaps = [f"{r.example.id}: {r.example.known_gap}" for r in results if r.example.known_gap]
    regressions = _regressions(settings, metrics) if whole_suite else []

    return EvalResult(
        examples=results,
        metrics=metrics,
        thresholds=thresholds,
        failures=failures,
        known_gaps=known_gaps,
        regressions=regressions,
        seconds=time.monotonic() - started,
    )


def _regressions(settings: Settings, metrics: dict[str, float]) -> list[str]:
    path = settings.resolved_path(settings.eval.baseline_path)
    if not path.is_file():
        return []
    try:
        baseline = json.loads(path.read_text(encoding="utf-8")).get("metrics", {})
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("baseline_unreadable", path=str(path), error=str(exc)[:200])
        return []
    tolerance = settings.eval.regression_tolerance
    out: list[str] = []
    for name, previous in baseline.items():
        if name not in metrics or name in {"mean_seconds"}:
            continue
        current = metrics[name]
        # `uncited_sentences` counts defects; a rise is the regression.
        worse = current > previous + tolerance if name == "uncited_sentences" else current < previous - tolerance
        if worse:
            out.append(f"{name} {previous:.3f} -> {current:.3f}")
    return out


def write_baseline(settings: Settings, result: EvalResult) -> Path:
    path = settings.resolved_path(settings.eval.baseline_path)
    path.write_text(json.dumps(result.dump(), indent=2, sort_keys=True), encoding="utf-8")
    return path
