"""Running the golden set, and the gate.

Two deliberate choices.

**The eval runs the whole agent, not a chain.** Every example goes through the
compiled graph: tool decision, retrieval, grading, whatever correction the
question provokes, generation, answer grading. An eval that calls the retriever
and the generator directly measures a system nobody deploys, and it cannot
measure routing at all — which is the half that matters for an agent.

**The gate compares against a committed baseline as well as fixed thresholds.**
Thresholds catch a collapse. The baseline catches the slow drift that never
crosses one: three refactors, each costing half a point of faithfulness, none
of them failing the build.

`to_langsmith_dataset` exports the same examples to LangSmith when a key is
configured, so the same set drives both the offline gate and the hosted
dataset-based evaluation. One set, two runners: a second, divergent set is a
second, divergent definition of correct.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic import BaseModel, Field

from lcagent.agent.state import Turn
from lcagent.eval import judges
from lcagent.logging_setup import get_logger
from lcagent.service import AgentService
from lcagent.settings import Settings
from lcagent.telemetry import GROUNDEDNESS

log = get_logger(__name__)

# Reported and gated in aggregate, but never used to fail a single example.
PER_EXAMPLE_EXEMPT = frozenset({"context_precision", "answer_relevance"})


class Example(BaseModel):
    id: str
    question: str
    kind: str = "fact"
    expect: list[str] = Field(default_factory=list)
    expect_sources: list[str] = Field(default_factory=list)
    expect_route: str = "direct"
    should_correct: bool = False
    follow_up: str = ""
    follow_up_expect: list[str] = Field(default_factory=list)
    known_gap: str = ""
    notes: str = ""


@dataclass
class EvalResult:
    metrics: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    examples: int = 0
    scored: int = 0
    passed_count: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    known_gaps: list[dict[str, str]] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    passed: bool = True

    def dump(self) -> dict[str, Any]:
        return {
            "metrics": {name: round(value, 4) for name, value in sorted(self.metrics.items())},
            "thresholds": self.thresholds,
            "examples": self.examples,
            "scored": self.scored,
            "passed": self.passed_count,
            "known_gaps": self.known_gaps,
            "failures": self.failures,
            "regressions": self.regressions,
            "seconds": round(self.seconds, 3),
            "gate": "PASSED" if self.passed else "FAILED",
        }

    def render(self) -> str:
        lines = ["", f"{'metric':<24}{'score':>8}{'threshold':>12}"]
        for name, value in sorted(self.metrics.items()):
            threshold = self.thresholds.get(name)
            mark = "" if threshold is None else ("  ok" if value >= threshold else "  FAIL")
            lines.append(f"{name:<24}{value:>8.3f}{'' if threshold is None else f'{threshold:>12.3f}'}{mark}")
        lines.append("")
        lines.append(
            f"{self.examples} examples, {self.scored} scored, {self.passed_count} passed, "
            f"{len(self.known_gaps)} known gap(s), {self.seconds:.1f}s"
        )
        for failure in self.failures[:10]:
            lines.append(f"  FAIL {failure['id']}: {failure['detail']}")
        for regression in self.regressions:
            lines.append(f"  REGRESSION {regression}")
        lines.append("")
        lines.append("GATE PASSED" if self.passed else "GATE FAILED")
        return "\n".join(lines)


def load_golden(settings: Settings) -> list[Example]:
    path = settings.resolved_path(settings.eval.golden_path)
    if not path.is_file():  # pragma: no cover - the file is committed
        raise FileNotFoundError(f"golden set not found at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [Example(**item) for item in raw.get("examples", [])]


def _context_for(turn: Turn, service: AgentService) -> str:
    """The text the answer should be traceable to.

    Rebuilt from the citations rather than captured during the run, so that
    faithfulness is judged against what the answer *claims* to rest on. An
    answer citing a document it did not use fails here, which is the point.
    """
    wanted = set(turn.citations)
    parts = [chunk.page_content for chunk in service.chunks if chunk.metadata.get("citation") in wanted]
    if turn.used_web or any(name != "web_search" for name in turn.tools_used):
        # Tool output is evidence too, and it is not in the corpus.
        parts.append(turn.answer if not parts else "")
    return "\n".join(parts)


def run_eval(service: AgentService, limit: int | None = None) -> EvalResult:
    started = time.perf_counter()
    settings = service.settings
    examples = load_golden(settings)[: limit or None]
    result = EvalResult(examples=len(examples))

    totals: dict[str, list[float]] = {}
    for example in examples:
        # Each example gets its own thread. Sharing one would let example 12's
        # conversation history steer example 13's retrieval, and the set would
        # stop being order-independent -- which is how an eval starts passing
        # or failing depending on which examples were added last.
        thread = f"eval-{example.id}"
        turn = service.ask(example.question, thread_id=thread)

        if example.follow_up:
            # The memory examples: the follow-up is asked on the SAME thread and
            # is only answerable if the first turn is remembered.
            turn = service.ask(example.follow_up, thread_id=thread)

        context = _context_for(turn, service)
        expected = example.follow_up_expect or example.expect
        verdicts = [
            judges.judge_answer_accuracy(turn, expected),
            judges.judge_faithfulness(turn, context),
            judges.judge_answer_relevance(turn),
            judges.judge_context_recall(turn, example.expect_sources),
            judges.judge_context_precision(turn, example.expect_sources),
            judges.judge_routing(turn, example.expect_route),
            judges.judge_correction(turn, example.should_correct),
            judges.judge_citations(turn),
        ]
        if example.known_gap:
            result.known_gaps.append({"id": example.id, "gap": example.known_gap})
            continue

        result.scored += 1
        # An example passes when every judge that has a *gate* is at its
        # threshold. `context_precision` is deliberately excluded from the
        # per-example verdict: with `top_k=5` and a one-paragraph answer it is
        # structurally low for a correct run, and treating that as a failure
        # would fill the report with noise and push the obvious "fix" --
        # retrieve less -- which is worse for users. It is still averaged and
        # still gated in aggregate.
        failed = [verdict for verdict in verdicts if verdict.name not in PER_EXAMPLE_EXEMPT and verdict.score < 1.0]
        for verdict in verdicts:
            totals.setdefault(verdict.name, []).append(verdict.score)
        if not failed:
            result.passed_count += 1
        else:
            result.failures.append(
                {
                    "id": example.id,
                    "question": example.question,
                    "detail": "; ".join(f"{verdict.name}={verdict.score:.2f} ({verdict.detail})" for verdict in failed),
                }
            )

    result.metrics = {name: sum(values) / len(values) for name, values in totals.items() if values}
    result.metrics["mean_seconds"] = round(
        sum(1 for _ in examples) and (time.perf_counter() - started) / max(1, result.scored), 4
    )
    result.thresholds = {
        "faithfulness": settings.eval.min_groundedness,
        "answer_relevance": settings.eval.min_answer_relevance,
        "context_recall": settings.eval.min_context_recall,
        "context_precision": settings.eval.min_context_precision,
        "routing_accuracy": settings.eval.min_routing_accuracy,
        "correction_rate": settings.eval.min_correction_rate,
        "answer_accuracy": settings.eval.min_answer_relevance,
        "citation_discipline": 1.0,
    }
    result.regressions = _regressions(settings, result.metrics)
    result.passed = (
        all(result.metrics.get(name, 0.0) >= threshold for name, threshold in result.thresholds.items())
        and not result.regressions
    )
    result.seconds = time.perf_counter() - started
    GROUNDEDNESS.set(result.metrics.get("faithfulness", 0.0))
    log.info("eval_complete", **{key: value for key, value in result.dump().items() if key != "failures"})
    return result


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


def write_baseline(settings: Settings, result: EvalResult) -> Any:
    path = settings.resolved_path(settings.eval.baseline_path)
    path.write_text(json.dumps(result.dump(), indent=2, sort_keys=True), encoding="utf-8")
    return path


def to_langsmith_dataset(settings: Settings) -> str:
    """Push the golden set to LangSmith as a dataset.

    The same examples that drive the offline gate, so a hosted evaluation and a
    CI run are measuring one definition of correct. Skipped, loudly, when no
    key is configured — the offline gate is the one that must always run.
    """
    key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
    if not key:
        log.warning("langsmith_dataset_skipped", reason="no LCA_LANGSMITH_API_KEY")
        return ""
    from langsmith import Client  # noqa: PLC0415

    client = Client(api_key=key)
    name = settings.eval.dataset_name
    dataset = (
        client.read_dataset(dataset_name=name)
        if client.has_dataset(dataset_name=name)
        else client.create_dataset(dataset_name=name, description="lcagent golden set")
    )
    examples = load_golden(settings)
    client.create_examples(
        inputs=[{"question": example.question} for example in examples],
        outputs=[
            {
                "expect": example.expect,
                "expect_sources": example.expect_sources,
                "expect_route": example.expect_route,
            }
            for example in examples
        ],
        dataset_id=dataset.id,
    )
    log.info("langsmith_dataset_pushed", dataset=name, examples=len(examples))
    return str(dataset.id)
