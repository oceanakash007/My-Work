"""The eval harness: run the golden set, score it, gate CI on it."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ragscratch.eval.judges import Judge, build_judge
from ragscratch.logging_setup import get_logger
from ragscratch.models import EvalReport, ExampleScore, GoldenExample
from ragscratch.service import RagService

log = get_logger(__name__)


def load_golden_set(path: Path) -> list[GoldenExample]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("examples", [])
    examples = [GoldenExample.model_validate(item) for item in raw]
    if len(examples) < 30:
        log.warning("golden_set_small", n=len(examples), recommended=30)
    ids = [e.id for e in examples]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate golden example ids: {sorted(duplicates)}")
    return examples


def evaluate(
    service: RagService,
    examples: list[GoldenExample],
    judge: Judge | None = None,
    top_k: int | None = None,
) -> EvalReport:
    settings = service.settings
    judge = judge or build_judge(
        settings.eval.judge, llm=service.llm if settings.eval.judge == "llm" else None
    )

    scores: list[ExampleScore] = []

    for example in examples:
        answer = service.generator.answer(example.question, top_k=top_k)
        # Score against the full chunk text, never the truncated preview: a
        # 200-character preview would make every long chunk look unsupported.
        full_contexts: list[str] = []
        for citation in answer.citations:
            chunk = service.store.get(citation.chunk_id)
            full_contexts.append(chunk.text if chunk else citation.preview)

        notes: list[str] = []

        if example.must_abstain:
            # For an out-of-scope question the only correct behaviour is to
            # abstain. Scoring it on lexical overlap would reward a confident
            # wrong answer, so we score it as a binary instead.
            correct = answer.abstained
            if not correct:
                notes.append("expected abstention but the system answered")
            scores.append(
                ExampleScore(
                    id=example.id,
                    question=example.question,
                    answer=answer.text,
                    faithfulness=1.0 if correct else 0.0,
                    context_precision=1.0 if correct else 0.0,
                    context_recall=1.0 if correct else 0.0,
                    answer_relevancy=1.0 if correct else 0.0,
                    source_hit=correct,
                    abstained=answer.abstained,
                    notes=notes,
                )
            )
            continue

        faithfulness, supports = judge.faithfulness(answer.text, full_contexts)
        precision = judge.context_precision(example.question, full_contexts)
        recall = judge.context_recall(example.expected_answer, full_contexts)
        relevancy = judge.answer_relevancy(example.question, answer.text)

        cited_files = {Path(c.source_path).name for c in answer.citations}
        source_hit = (
            all(
                any(expected in name for name in cited_files)
                for expected in example.expected_sources
            )
            if example.expected_sources
            else True
        )

        if answer.abstained:
            notes.append("system abstained on an answerable question")
        if not source_hit:
            notes.append(
                f"expected sources {example.expected_sources}, cited {sorted(cited_files)}"
            )
        for support in supports:
            if not support.supported:
                notes.append(
                    f"unsupported claim (overlap {support.best_overlap}): {support.claim[:100]}"
                )
        if answer.diagnostics.low_confidence:
            notes.append("retrieval flagged low confidence")

        scores.append(
            ExampleScore(
                id=example.id,
                question=example.question,
                answer=answer.text,
                faithfulness=round(faithfulness, 4),
                context_precision=round(precision, 4),
                context_recall=round(recall, 4),
                answer_relevancy=round(relevancy, 4),
                source_hit=source_hit,
                abstained=answer.abstained,
                notes=notes,
            )
        )

    n = max(1, len(scores))
    report = EvalReport(
        n_examples=len(scores),
        faithfulness=round(sum(s.faithfulness for s in scores) / n, 4),
        context_precision=round(sum(s.context_precision for s in scores) / n, 4),
        context_recall=round(sum(s.context_recall for s in scores) / n, 4),
        answer_relevancy=round(sum(s.answer_relevancy for s in scores) / n, 4),
        source_hit_rate=round(sum(s.source_hit for s in scores) / n, 4),
        per_example=scores,
        judge=judge.name,
        thresholds={
            "faithfulness": settings.eval.faithfulness_threshold,
            "context_precision": settings.eval.context_precision_threshold,
            "context_recall": settings.eval.context_recall_threshold,
            "answer_relevancy": settings.eval.answer_relevancy_threshold,
        },
    )

    log.info(
        "eval_complete",
        n=report.n_examples,
        faithfulness=report.faithfulness,
        context_precision=report.context_precision,
        context_recall=report.context_recall,
        answer_relevancy=report.answer_relevancy,
        source_hit_rate=report.source_hit_rate,
        judge=report.judge,
        passed=report.passed,
    )
    return report


def write_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # A human-readable sibling, because a 300-line JSON blob is not a report.
    lines = [
        "# RAG evaluation report",
        "",
        f"- generated: {report.created_at.isoformat()}",
        f"- judge: `{report.judge}`",
        f"- examples: {report.n_examples}",
        "",
        "| metric | score | threshold | status |",
        "| --- | ---: | ---: | --- |",
    ]
    for metric, threshold in report.thresholds.items():
        value = getattr(report, metric)
        status = "PASS" if value >= threshold else "**FAIL**"
        lines.append(f"| {metric} | {value:.3f} | {threshold:.2f} | {status} |")
    lines += [
        f"| source_hit_rate | {report.source_hit_rate:.3f} | — | — |",
        "",
        "## Examples needing attention",
        "",
    ]
    problem = [s for s in report.per_example if s.notes]
    if not problem:
        lines.append("_None._")
    for s in problem:
        lines.append(f"### `{s.id}` — {s.question}")
        lines.append(f"> {s.answer[:400]}")
        lines.append("")
        for note in s.notes:
            lines.append(f"- {note}")
        lines.append("")

    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def load_report(path: Path) -> EvalReport:
    return EvalReport.model_validate(json.loads(path.read_text(encoding="utf-8")))
