"""The evaluation harness, wired into CI as a gate.

Every example runs the real pipeline over the committed PDFs: parse, describe,
index, retrieve, rerank, generate, check. Nothing is stubbed, because the
failures worth catching live in the seams — a caption threshold that stops
associating, a fusion weight that stops surfacing figures, a chunker that starts
gluing columns back together — and none of those are visible to a unit test of
the component that caused them.

Three families of check, not one:

* **answer quality** — accuracy, citation integrity, modality;
* **visual grounding** — the image-only questions, scored separately, because
  a text-only fallback scores perfectly on everything else;
* **structure** — table shapes and layout assertions, checked against the
  parsed documents rather than the answers, so that a parsing regression is
  reported as a parsing regression.

Known gaps are marked, still run, still reported, and excluded from the headline
— a gap written down stays visible, and an example deleted does not.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from multirag.eval import judges
from multirag.logging_setup import get_logger
from multirag.service import MultimodalService
from multirag.settings import Settings
from multirag.telemetry import VISUAL_GROUNDING

log = get_logger(__name__)


@dataclass
class Example:
    id: str
    question: str
    kind: str = "text"
    expect: list[str] = field(default_factory=list)
    expect_figure: str = ""
    expect_modality: str = ""
    expect_abstain: bool = False
    known_gap: str = ""
    notes: str = ""


@dataclass
class ExampleResult:
    example: Example
    scores: dict[str, float]
    details: dict[str, str]
    seconds: float
    visual: bool
    modalities: list[str]

    @property
    def passed(self) -> bool:
        return all(score >= 1.0 for score in self.scores.values())


@dataclass
class StructureResult:
    name: str
    score: float
    detail: str


@dataclass
class EvalResult:
    examples: list[ExampleResult]
    structure: list[StructureResult]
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
        lines = ["", "metric                  score   threshold"]
        for name, value in sorted(self.metrics.items()):
            threshold = self.thresholds.get(name)
            mark = "" if threshold is None else ("  ok" if value >= threshold else "  FAIL")
            target = "-" if threshold is None else f"{threshold:.3f}"
            lines.append(f"{name:<23} {value:>6.3f}   {target:>9}{mark}")
        scored = [r for r in self.examples if not r.example.known_gap]
        image_only = [r for r in scored if r.example.kind == "image_only"]
        lines.append("")
        lines.append(
            f"{len(self.examples)} examples ({len(image_only)} image-only), {len(scored)} scored, "
            f"{len([r for r in scored if r.passed])} passed, {len(self.known_gaps)} known gap(s), {self.seconds:.1f}s"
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


def load_golden(settings: Settings) -> list[Example]:
    path = settings.resolved_path(settings.eval.golden_path)
    if not path.is_file():
        raise FileNotFoundError(f"golden set not found at {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    examples = [Example(**item) for item in payload.get("examples", [])]
    if not examples:
        raise ValueError(f"{path} contains no examples")
    return examples


def _score(service: MultimodalService, example: Example) -> ExampleResult:
    started = time.monotonic()
    answer = service.answer(example.question)
    results = [
        judges.judge_citation_integrity(answer),
        judges.judge_abstention(answer, example.expect_abstain),
    ]
    if not example.expect_abstain:
        results.append(judges.judge_accuracy(answer, example.expect))
        results.append(judges.judge_modality(answer, example.expect_modality))
    if example.kind == "image_only":
        results.append(judges.judge_visual_grounding(answer, example.expect, example.expect_figure))
    return ExampleResult(
        example=example,
        scores={item.name: item.score for item in results},
        details={item.name: item.detail for item in results},
        seconds=round(time.monotonic() - started, 4),
        visual=answer.visual,
        modalities=answer.modalities,
    )


def check_structure(service: MultimodalService) -> list[StructureResult]:
    """Assertions about the parse, not about the answers.

    Kept apart so that a layout regression is reported as one. When table
    extraction breaks, every answer that needed a table gets worse, and reading
    only the answer metrics sends the investigation to the generator.
    """
    out: list[StructureResult] = []
    documents = list(service.index.documents.values())

    tables = [table for document in documents for table in document.tables]
    structured = [
        table
        for table in tables
        if table.shape[0] >= 2 and table.shape[1] >= 2 and any(any(cell for cell in row) for row in table.rows)
    ]
    out.append(
        StructureResult(
            "table_structure",
            len(structured) / len(tables) if tables else 0.0,
            f"{len(structured)}/{len(tables)} tables have real rows and columns",
        )
    )

    figures = [figure for document in documents for figure in document.figures]
    captioned = [figure for figure in figures if figure.caption]
    described = [figure for figure in figures if figure.description]
    out.append(
        StructureResult(
            "caption_association",
            len(captioned) / len(figures) if figures else 0.0,
            f"{len(captioned)}/{len(figures)} figures have a caption",
        )
    )
    out.append(
        StructureResult(
            "figure_description",
            len(described) / len(figures) if figures else 0.0,
            f"{len(described)}/{len(figures)} figures were described",
        )
    )

    # Layout fidelity: no extracted paragraph may contain the signature of an
    # interleaved two-column read — a sentence from column 0 running straight
    # into one from column 1. The corpus supplies a known pair.
    scrambles = 0
    checked = 0
    for document in documents:
        for block in document.blocks:
            checked += 1
            if "single figure around Data quality" in block.text:
                scrambles += 1
    out.append(
        StructureResult(
            "layout_fidelity",
            1.0 if scrambles == 0 else 0.0,
            f"{scrambles} interleaved block(s) in {checked}",
        )
    )
    return out


def run_eval(service: MultimodalService, examples: list[Example] | None = None) -> EvalResult:
    started = time.monotonic()
    settings = service.settings
    whole_suite = examples is None
    examples = examples or load_golden(settings)
    results = [_score(service, example) for example in examples]
    scored = [result for result in results if not result.example.known_gap]
    structure = check_structure(service)

    metrics: dict[str, float] = {}
    for name in sorted({name for result in results for name in result.scores}):
        values = [result.scores[name] for result in scored if name in result.scores]
        if values:
            metrics[name] = round(statistics.fmean(values), 4)
    for item in structure:
        metrics[item.name] = round(item.score, 4)
    metrics["mean_seconds"] = round(statistics.fmean([r.seconds for r in scored] or [0.0]), 4)
    metrics["figure_citation_rate"] = round(statistics.fmean([1.0 if r.visual else 0.0 for r in scored] or [0.0]), 4)
    VISUAL_GROUNDING.set(metrics.get("visual_grounding", 0.0))

    limits = settings.eval
    thresholds = {
        "visual_grounding": limits.min_visual_grounding,
        "answer_accuracy": limits.min_answer_accuracy,
        "citation_integrity": limits.min_citation_integrity,
        "modality_precision": limits.min_modality_precision,
        "table_structure": limits.min_table_structure,
        "layout_fidelity": limits.min_layout_fidelity,
    }
    failures = [
        f"{name} {metrics[name]:.3f} against threshold {threshold:.3f}"
        for name, threshold in thresholds.items()
        if name in metrics and metrics[name] < threshold
    ]
    for result in scored:
        if not result.passed:
            worst = min(result.scores, key=lambda name: result.scores[name])
            failures.append(f"{result.example.id} ({result.example.kind}): {worst} — {result.details.get(worst, '')}")

    known_gaps = [f"{r.example.id}: {r.example.known_gap}" for r in results if r.example.known_gap]
    regressions = _regressions(settings, metrics) if whole_suite else []
    return EvalResult(
        examples=results,
        structure=structure,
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
    return [
        f"{name} {previous:.3f} -> {metrics[name]:.3f}"
        for name, previous in baseline.items()
        if name in metrics and name != "mean_seconds" and metrics[name] < previous - tolerance
    ]


def write_baseline(settings: Settings, result: EvalResult) -> Path:
    path = settings.resolved_path(settings.eval.baseline_path)
    path.write_text(json.dumps(result.dump(), indent=2, sort_keys=True), encoding="utf-8")
    return path
