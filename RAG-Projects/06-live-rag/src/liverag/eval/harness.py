"""Running the golden set, and deciding whether the result is good enough.

The eval builds its **own service** over its own corpus, ingested through the
real bus and the real worker. Two reasons, and both are about measuring the
system rather than a model of it:

* the ingestion path is part of what is being evaluated — `p95_ingest_lag` is a
  gated metric, and it can only be measured by actually ingesting;
* the corpus needs precise age relationships between documents, and sharing the
  demo seed would couple the eval to a file people change for demo reasons.

The headline metric is **freshness gain**: on the examples where similarity
ranking and freshness ranking disagree about which document should lead, how
often does freshness get it right *and* similarity-only not. Both sides are
computed from the same retrieved set — `Passage` carries `similarity` and
`final_score` separately for exactly this — so the comparison costs nothing and
cannot drift from what the system really does. If that number is zero, the
decay function is decoration and the gate says so.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

from liverag.eval.judges import (
    ExampleResult,
    answer_relevancy,
    citation_coverage,
    citation_precision,
    correctness,
    document_of,
    evidence_age,
    faithfulness,
    leading_document,
    percentile,
    similarity_only_leader,
)
from liverag.logging_setup import get_logger
from liverag.models import Chunk, Document, SourceKind, content_hash, now
from liverag.service import LiveService
from liverag.settings import Settings

log = get_logger(__name__)


@dataclass
class GoldenExample:
    id: str
    question: str
    category: str = "retrieval"
    expect_lead: str = ""
    freshness_sensitive: bool = False
    expect_contradiction: bool = False
    expect_stale_flag: bool = False
    expect_abstain: bool = False
    documents: list[str] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    ground_truth: str = ""
    known_gap: bool = False


def _resource() -> Any:
    from importlib.resources import files

    return yaml.safe_load(files("liverag.eval.golden").joinpath("golden_set.yaml").read_text(encoding="utf-8"))


def load_golden(path: Path) -> tuple[list[Document], list[GoldenExample]]:
    """Load the corpus and the examples.

    Falls back to the packaged copy when the configured path is missing: a
    non-editable install has no repository, and an eval command that only works
    from a source checkout does not gate the container it is meant to gate.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else _resource()
    if not isinstance(raw, dict) or "examples" not in raw or "corpus" not in raw:
        raise ValueError(f"{path} must be a mapping with 'corpus' and 'examples'")

    moment = now()
    documents = [_document(item, moment) for item in raw["corpus"]]

    known = set(GoldenExample.__dataclass_fields__)
    examples: list[GoldenExample] = []
    for item in raw["examples"]:
        unknown = set(item) - known
        if unknown:
            raise ValueError(f"golden example {item.get('id')} has unknown field(s): {sorted(unknown)}")
        examples.append(GoldenExample(**item))

    ids = [e.id for e in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("golden example ids must be unique")
    doc_ids = {d.doc_id for d in documents}
    for example in examples:
        missing = [d for d in [*example.documents, example.expect_lead] if d and d not in doc_ids]
        if missing:
            raise ValueError(f"{example.id} references documents not in the golden corpus: {missing}")
    return documents, examples


def _document(item: dict[str, Any], moment: Any) -> Document:
    text = str(item["text"]).strip()
    return Document(
        doc_id=str(item["id"]),
        source=str(item.get("source", "golden")),
        kind=SourceKind(str(item.get("kind", SourceKind.REFERENCE.value))),
        title=str(item.get("title", "")),
        text=text,
        published_at=moment - timedelta(hours=float(item.get("age_hours", 0.0))),
        observed_at=moment,
        revision=content_hash(text),
        entities=tuple(str(e) for e in (item.get("entities") or [])),
    )


def ingest_corpus(service: LiveService, documents: list[Document]) -> list[float]:
    """Publish and index the golden corpus; return the per-event lag samples.

    The lag is measured the same way production measures it — from the event's
    own timestamp to the moment it is queryable — so `p95_ingest_lag_seconds`
    in the report is the same quantity the dashboard shows.
    """
    for document in documents:
        service.publish(document)
    results = service.worker.drain()
    return [r.lag_seconds for r in results]


def evaluate_one(service: LiveService, example: GoldenExample, sources: dict[str, Chunk]) -> ExampleResult:
    passages = service.retrieve(example.question)
    answer = service.ask(example.question, use_cache=False)

    leads = leading_document(answer)
    similarity_lead = similarity_only_leader(passages)
    freshness_ok = (not example.expect_lead) or leads == example.expect_lead
    # Gain is claimed only where freshness got it right AND similarity-only did
    # not. An example both orderings get right measures the corpus, not the
    # decay function.
    gained = bool(example.expect_lead) and freshness_ok and similarity_lead != example.expect_lead

    contradiction_found = bool(answer.contradictions)
    stale_flagged = answer.degraded
    staleness_ok = stale_flagged == example.expect_stale_flag

    score, problems = correctness(answer, example.must_contain, example.must_not_contain)

    result = ExampleResult(
        id=example.id,
        category=example.category,
        question=example.question,
        answer=answer.answer,
        leads_with=leads,
        expected_lead=example.expect_lead,
        freshness_ok=freshness_ok,
        freshness_sensitive=example.freshness_sensitive,
        similarity_only_lead=similarity_lead,
        freshness_gained=gained,
        contradiction_expected=example.expect_contradiction,
        contradiction_found=contradiction_found,
        stale_expected=example.expect_stale_flag,
        stale_flagged=stale_flagged,
        staleness_ok=staleness_ok,
        correctness=score,
        faithfulness=faithfulness(answer, sources),
        answer_relevancy=answer_relevancy(answer, example.ground_truth),
        citation_coverage=citation_coverage(answer),
        citation_precision=citation_precision(answer, example.documents),
        evidence_age_seconds=evidence_age(answer),
        known_gap=example.known_gap,
    )

    if example.expect_abstain and not answer.abstained:
        result.failures.append("did not abstain")
    if not example.expect_abstain and answer.abstained:
        result.failures.append("abstained")
    if not freshness_ok:
        result.failures.append(f"led with {leads or '(nothing)'!r}, expected {example.expect_lead!r}")
    if example.expect_contradiction and not contradiction_found:
        result.failures.append("no contradiction detected")
    if not staleness_ok:
        result.failures.append("flagged stale" if stale_flagged else "did not flag stale evidence")
    result.failures.extend(problems)
    return result


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 4) if values else 0.0


def aggregate(results: list[ExampleResult], lags: list[float]) -> dict[str, Any]:
    scored = [r for r in results if not r.known_gap]
    sensitive = [r for r in scored if r.freshness_sensitive]
    expecting_contradiction = [r for r in scored if r.contradiction_expected]
    return {
        "examples": len(results),
        "scored": len(scored),
        "known_gaps": len(results) - len(scored),
        "passed": sum(1 for r in scored if r.passed),
        "freshness_accuracy": _mean([1.0 if r.freshness_ok else 0.0 for r in scored]),
        "freshness_gain": _mean([1.0 if r.freshness_gained else 0.0 for r in sensitive]),
        "contradiction_recall": _mean([1.0 if r.contradiction_found else 0.0 for r in expecting_contradiction]),
        "staleness_flagging": _mean([1.0 if r.staleness_ok else 0.0 for r in scored]),
        "correctness": _mean([r.correctness for r in scored]),
        "faithfulness": _mean([r.faithfulness for r in scored]),
        "answer_relevancy": _mean([r.answer_relevancy for r in scored]),
        "citation_coverage": _mean([r.citation_coverage for r in scored]),
        "citation_precision": _mean([r.citation_precision for r in scored]),
        "p95_ingest_lag_seconds": round(percentile(lags, 0.95), 4),
        "mean_ingest_lag_seconds": _mean(lags),
        "mean_evidence_age_hours": _mean(
            [(r.evidence_age_seconds or 0.0) / 3600 for r in scored if r.evidence_age_seconds is not None]
        ),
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
    ("freshness_accuracy", "min_freshness_accuracy", "min"),
    ("freshness_gain", "min_freshness_gain", "min"),
    ("contradiction_recall", "min_contradiction_recall", "min"),
    ("staleness_flagging", "min_staleness_flagging", "min"),
    ("correctness", "min_correctness", "min"),
    ("faithfulness", "min_faithfulness", "min"),
    ("answer_relevancy", "min_answer_relevancy", "min"),
    ("citation_coverage", "min_citation_coverage", "min"),
    ("p95_ingest_lag_seconds", "max_p95_ingest_lag_seconds", "max"),
)

# Metrics where a drop is a regression. Lag is gated absolutely but not
# regression-gated: it moves with the machine the eval runs on, and a CI runner
# having a slow minute is not a code change.
TRACKED = (
    "freshness_accuracy",
    "freshness_gain",
    "contradiction_recall",
    "staleness_flagging",
    "correctness",
    "faithfulness",
    "answer_relevancy",
    "citation_coverage",
    "citation_precision",
)


def run(service: LiveService, settings: Settings, baseline: dict[str, Any] | None = None) -> Report:
    documents, examples = load_golden(settings.resolved_path(settings.eval.golden_path))
    lags = ingest_corpus(service, documents)
    sources = {c.locator: c for c in service.store.chunks()}
    # Every example queries a corpus that has just changed underneath any
    # previously cached answer, so the cache is cleared rather than trusted.
    service.cache.clear()

    results = [evaluate_one(service, example, sources) for example in examples]
    metrics = aggregate(results, lags)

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


__all__ = [
    "GATES",
    "TRACKED",
    "GoldenExample",
    "Report",
    "document_of",
    "ingest_corpus",
    "load_baseline",
    "load_golden",
    "run",
    "write_baseline",
]
