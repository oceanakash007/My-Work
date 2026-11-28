"""Running the golden set, and deciding whether the result is good enough.

Three things happen here, in order.

**Every example is run through the real agent.** Not a mocked graph, not a
retrieval call — `AgentService.ask`, the same entry point the API uses, so the
eval measures the system and not a model of it.

**Every example is also run through a single-pass baseline**: retrieve once
with the original question, keep everything, generate. No reflection, no
rewrite, no fallback, no tools. That baseline is what a conventional RAG
pipeline would produce on the same corpus, and the difference between it and
the agent is the only honest answer to "what does all this machinery buy?".
It is reported as `correction_gain`: the fraction of the corrective examples
the agent gets right *and the baseline does not*. If that number is zero, the
CRAG branch is spending budget for nothing and the gate fails.

**The result is compared against a committed baseline file** and gated. Two
kinds of failure are distinguished, because they need different responses:
an absolute floor (this system is not good enough to ship) and a regression
(this change made it worse than the last one). `docs/OPERATIONS.md` says what
to do about each.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agentrag.eval.judges import (
    ExampleResult,
    answer_relevancy,
    citation_coverage,
    citation_precision,
    context_precision,
    context_recall,
    corrected,
    correctness,
    faithfulness,
    leads_correctly,
    observed_route,
)
from agentrag.generate import Generator
from agentrag.logging_setup import get_logger
from agentrag.models import Chunk, Claim
from agentrag.service import AgentService
from agentrag.settings import Settings

log = get_logger(__name__)

EXTERNAL_TOOLS = frozenset({"web_search"})


@dataclass
class GoldenExample:
    id: str
    question: str
    category: str = "corpus"
    route: str = "retrieve"
    corrective: bool = False
    tools: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    abstain: bool = False
    ground_truth: str = ""
    known_gap: bool = False


def load_golden(path: Path) -> list[GoldenExample]:
    """Load the golden set, falling back to the packaged copy.

    The configured path is relative to the repository. A non-editable install
    has no repository, and an eval command that only works from a source
    checkout is an eval command that does not run in the container it is
    supposed to gate.
    """
    if not path.is_file():
        from importlib.resources import files

        resource = files("agentrag.eval.golden").joinpath("golden_set.yaml")
        raw = yaml.safe_load(resource.read_text(encoding="utf-8"))
    else:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "examples" not in raw:
        raise ValueError(f"{path} must be a mapping with an 'examples' list")
    known = set(GoldenExample.__dataclass_fields__)
    examples = []
    for item in raw["examples"]:
        unknown = set(item) - known
        if unknown:
            raise ValueError(f"golden example {item.get('id')} has unknown field(s): {sorted(unknown)}")
        examples.append(GoldenExample(**item))
    ids = [e.id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("golden example ids must be unique")
    return examples


class SinglePassBaseline:
    """What this corpus answers without any of the agent machinery.

    One retrieval with the original question, every passage kept, straight to
    generation. The comparison point for `correction_gain`.
    """

    def __init__(self, service: AgentService) -> None:
        self._index = service.index
        self._top_k = service.settings.retrieval.top_k
        self._generator = Generator(service.settings, service.model)

    def answer(self, question: str) -> tuple[str, list[Claim]]:
        passages = self._index.search(question, self._top_k)
        for passage in passages:
            passage.relevant = True
            passage.relevance_score = passage.score
        return self._generator.generate(question, passages, [])


def evaluate_one(
    service: AgentService,
    example: GoldenExample,
    sources: dict[str, Chunk],
) -> ExampleResult:
    answer, trace = service.ask(example.question)
    route = observed_route(answer, trace)
    called = [c.tool for c in trace.tool_calls() if c.ok]
    tool_results = [f"{c.tool}: {c.result}" for c in trace.tool_calls() if c.ok]

    missing_tools = [t for t in example.tools if t not in called]
    # Deduplicated: the fallback branch may call the web tool once per
    # retrieval attempt, and "unexpected: ['web_search', 'web_search',
    # 'web_search']" reads like three different problems.
    # An *external* tool called when the example did not ask for one is a
    # failure in its own right: it means the agent went to the web for
    # something the corpus covers, which is a disclosure, not just a cost.
    unexpected = sorted({t for t in called if t in EXTERNAL_TOOLS and t not in example.tools})
    tools_ok = not missing_tools and not unexpected

    score, problems = correctness(answer, example.must_contain, example.must_not_contain)
    abstention_ok = answer.abstained == example.abstain

    result = ExampleResult(
        id=example.id,
        category=example.category,
        question=example.question,
        answer=answer.answer,
        expected_route=example.route,
        actual_route=route,
        route_ok=route == example.route,
        tools_ok=tools_ok,
        corrective_expected=example.corrective,
        corrective_seen=corrected(trace),
        abstain_expected=example.abstain,
        abstained=answer.abstained,
        abstention_ok=abstention_ok,
        correctness=score,
        faithfulness=faithfulness(answer, sources, tool_results),
        answer_relevancy=answer_relevancy(answer, example.ground_truth),
        context_precision=context_precision(trace, example.documents),
        context_recall=context_recall(trace, example.documents),
        citation_coverage=citation_coverage(answer),
        citation_precision=citation_precision(answer, example.documents),
        lead_ok=leads_correctly(answer.claims, example.documents),
        steps=trace.usage.steps,
        retrievals=trace.usage.retrievals,
        tool_calls=trace.usage.tool_calls,
        hit_a_limit=answer.hit_a_limit,
        known_gap=example.known_gap,
    )

    if not result.route_ok:
        result.failures.append(f"route {route!r}, expected {example.route!r}")
    if missing_tools:
        result.failures.append(f"tool(s) not called: {missing_tools}")
    if unexpected:
        result.failures.append(f"unexpected external tool(s): {unexpected}")
    if not abstention_ok:
        result.failures.append("abstained" if answer.abstained else "did not abstain")
    if example.corrective and not result.corrective_seen:
        result.failures.append("no rewrite or fallback occurred")
    result.failures.extend(problems)
    return result


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def aggregate(results: list[ExampleResult], gains: dict[str, bool]) -> dict[str, Any]:
    scored = [r for r in results if not r.known_gap]
    corrective = [r for r in scored if r.corrective_expected]
    return {
        "examples": len(results),
        "scored": len(scored),
        "known_gaps": len(results) - len(scored),
        "passed": sum(1 for r in scored if r.passed),
        "route_accuracy": _mean([1.0 if r.route_ok else 0.0 for r in scored]),
        "tool_accuracy": _mean([1.0 if r.tools_ok else 0.0 for r in scored]),
        "correctness": _mean([r.correctness for r in scored]),
        "faithfulness": _mean([r.faithfulness for r in scored]),
        "answer_relevancy": _mean([r.answer_relevancy for r in scored]),
        "context_precision": _mean([r.context_precision for r in scored]),
        "context_recall": _mean([r.context_recall for r in scored]),
        "citation_coverage": _mean([r.citation_coverage for r in scored]),
        "citation_precision": _mean([r.citation_precision for r in scored]),
        "answer_precision": _mean([1.0 if r.lead_ok else 0.0 for r in scored]),
        "abstention": _mean([1.0 if r.abstention_ok else 0.0 for r in scored]),
        "correction_rate": _mean([1.0 if r.corrective_seen else 0.0 for r in corrective]),
        "correction_gain": _mean([1.0 if gains.get(r.id) else 0.0 for r in corrective]),
        "limit_hit_rate": _mean([1.0 if r.hit_a_limit else 0.0 for r in scored]),
        "mean_steps": _mean([float(r.steps) for r in scored]),
        "max_steps": max((r.steps for r in scored), default=0),
        "mean_retrievals": _mean([float(r.retrievals) for r in scored]),
        "mean_tool_calls": _mean([float(r.tool_calls) for r in scored]),
    }


@dataclass
class Report:
    metrics: dict[str, Any]
    results: list[ExampleResult]
    failures: list[str]
    regressions: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures and not self.regressions

    def dump(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "examples": [asdict(r) for r in self.results],
            "failures": self.failures,
            "regressions": self.regressions,
        }


GATES: tuple[tuple[str, str, str], ...] = (
    ("route_accuracy", "min_route_accuracy", "min"),
    ("tool_accuracy", "min_tool_accuracy", "min"),
    ("faithfulness", "min_faithfulness", "min"),
    ("answer_relevancy", "min_answer_relevancy", "min"),
    ("correctness", "min_correctness", "min"),
    ("citation_coverage", "min_citation_coverage", "min"),
    ("abstention", "min_abstention", "min"),
    ("correction_gain", "min_correction_gain", "min"),
    ("limit_hit_rate", "max_limit_hit_rate", "max"),
)

# Metrics where a drop is a regression. Step counts and limit hits are tracked
# but not regression-gated: they move for legitimate reasons (a new tool, a
# tighter budget) and gating them makes every improvement look like a failure.
TRACKED = (
    "route_accuracy",
    "tool_accuracy",
    "faithfulness",
    "answer_relevancy",
    "correctness",
    "citation_coverage",
    "citation_precision",
    "answer_precision",
    "context_recall",
    "abstention",
    "correction_gain",
)


def run(service: AgentService, settings: Settings, baseline: dict[str, Any] | None = None) -> Report:
    examples = load_golden(settings.resolved_path(settings.eval.golden_path))
    sources = {c.locator: c for c in service.index.chunks}
    single_pass = SinglePassBaseline(service)

    results: list[ExampleResult] = []
    gains: dict[str, bool] = {}
    for example in examples:
        result = evaluate_one(service, example, sources)
        results.append(result)
        if example.corrective:
            # The gain is only claimed where the agent is right *and* the
            # single-pass baseline is not. An example both get right measures
            # the corpus, not the correction.
            #
            # Both sides are judged by the same standard, and that standard is
            # deliberately "leads with the right document", not "mentions the
            # right figure somewhere". On a corpus this size a single pass sees
            # a quarter of it, so a baseline that quotes four sentences hits
            # most `must_contain` strings by volume. What it does not do is put
            # the right one first.
            naive_text, naive_claims = single_pass.answer(example.question)
            naive_ok = (
                all(needle.lower() in naive_text.lower() for needle in example.must_contain)
                and not any(bad.lower() in naive_text.lower() for bad in example.must_not_contain)
                and leads_correctly(naive_claims, example.documents)
            )
            if example.abstain:
                naive_ok = "don't know" in naive_text.lower()
            gains[example.id] = result.passed and result.lead_ok and not naive_ok

    metrics = aggregate(results, gains)

    failures: list[str] = []
    for metric, setting, direction in GATES:
        threshold = getattr(settings.eval, setting)
        value = metrics[metric]
        if direction == "min" and value + 1e-9 < threshold:
            failures.append(f"{metric} {value:.3f} < {threshold:.3f}")
        if direction == "max" and value > threshold + 1e-9:
            failures.append(f"{metric} {value:.3f} > {threshold:.3f}")
    for result in results:
        if not result.passed and not result.known_gap:
            failures.append(f"{result.id}: {'; '.join(result.failures)}")

    regressions: list[str] = []
    if baseline:
        previous = baseline.get("metrics", baseline)
        for metric in TRACKED:
            if metric not in previous:
                continue
            before, after = float(previous[metric]), float(metrics[metric])
            if after + settings.eval.regression_tolerance < before and not math.isclose(before, after):
                regressions.append(f"{metric} {before:.3f} → {after:.3f}")

    return Report(metrics=metrics, results=results, failures=failures, regressions=regressions)


def load_baseline(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def write_baseline(path: Path, report: Report) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"metrics": report.metrics}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
