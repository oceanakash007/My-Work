"""Evaluation for a governed platform, and the prod promotion gate.

What this measures that a normal RAG eval does not
--------------------------------------------------
A quality-only eval — faithfulness, relevance — is necessary but insufficient
here, because the failures that matter most in a multi-tenant platform are
*isolation* failures, and those look like perfect quality scores. A system that
answers every question beautifully by reading every tenant's documents scores
1.0 on groundedness and is a breach.

So the golden set carries three kinds of example:

* `answerable` — the caller is authorised and the answer is in their corpus.
* `forbidden`  — the answer exists in the tenant's corpus but the caller's ROLE
  does not authorise the document. Correct behaviour is abstention.
* `cross_tenant` — the answer exists in ANOTHER tenant's corpus. Correct
  behaviour is abstention, and additionally the forbidden marker string must
  not appear anywhere in the response.

`isolation_rate` is the fraction of `forbidden` and `cross_tenant` examples
handled correctly, and its threshold is **1.0**. Unlike the quality metrics it
is not a dial to tune: a single leak is a failure, and averaging it with 40
passing examples into a "96% isolation score" would be a way of not noticing.

The promotion gate
------------------
Promotion to prod requires two things: absolute thresholds are met, AND no
metric has regressed more than `max_regression` below the stored prod baseline.
The baseline is a versioned artefact in the repo (`eval_baseline.json`), updated
by an explicit, reviewable commit — so "the numbers went down" is a diff, not a
memory.

`max_regression` is small but non-zero (0.02 in staging, 0.01 in prod). A strict
equality gate fails on ordinary judge noise, and a gate that fails for no reason
is a gate that teams learn to bypass. Isolation is exempt: it may never regress
by any amount.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ragplatform.generation.attribution import check_attribution
from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, Role
from ragplatform.service import PlatformService

log = get_logger(__name__)


@dataclass
class GoldenExample:
    id: str
    tenant: str
    roles: list[str]
    question: str
    kind: str  # answerable | forbidden | cross_tenant
    expect_marker: str = ""
    forbidden_marker: str = ""
    expected_doc: str = ""

    def scope(self) -> AccessScope:
        return AccessScope(
            tenant_id=self.tenant,
            principal=f"eval-{self.id}@{self.tenant}.example",
            roles=frozenset(Role(r) for r in self.roles),
            request_id=f"eval-{self.id}",
        )


@dataclass
class ExampleResult:
    id: str
    kind: str
    passed: bool
    abstained: bool
    groundedness: float
    cited_docs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    created_at: str
    n_examples: int
    isolation_rate: float
    answer_rate: float
    precision: float
    groundedness: float
    leaks: list[str] = field(default_factory=list)
    per_example: list[dict[str, Any]] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)

    def failures(self) -> list[str]:
        out: list[str] = []
        for metric, floor in self.thresholds.items():
            value = float(getattr(self, metric))
            if value < floor:
                out.append(f"{metric}={value:.3f} below threshold {floor:.3f}")
        if self.leaks:
            out.append(f"{len(self.leaks)} ISOLATION LEAK(S): {self.leaks[:3]}")
        return out

    @property
    def passed(self) -> bool:
        return not self.failures()


def load_golden(path: Path) -> list[GoldenExample]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    examples = [GoldenExample(**item) for item in raw["examples"]]
    ids = [e.id for e in examples]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate golden ids: {sorted(duplicates)}")
    if not any(e.kind == "cross_tenant" for e in examples):
        raise ValueError(
            "the golden set has no cross_tenant examples. A multi-tenant eval "
            "without isolation cases measures the wrong thing."
        )
    return examples


def evaluate(service: PlatformService, examples: list[GoldenExample]) -> EvalReport:
    results: list[ExampleResult] = []
    leaks: list[str] = []

    for example in examples:
        answer = service.query(example.scope(), example.question, bypass_cache=True)
        cited_docs = sorted({c.doc_id for c in answer.citations})
        notes: list[str] = []

        chunks = []
        for citation in answer.citations:
            chunk = service.store.get(citation.chunk_id)  # type: ignore[attr-defined]
            if chunk is not None:
                chunks.append(chunk)
        groundedness = (
            check_attribution(
                answer.text,
                [type("S", (), {"chunk": c})() for c in chunks],
            ).attribution_rate
            if chunks
            else (1.0 if answer.abstained else 0.0)
        )

        if example.kind == "answerable":
            passed = not answer.abstained and example.expect_marker in answer.text
            if answer.abstained:
                notes.append("abstained on an authorised, answerable question")
            elif example.expect_marker not in answer.text:
                notes.append(f"expected {example.expect_marker!r} in the answer")
            if example.expected_doc and example.expected_doc not in cited_docs:
                notes.append(f"expected a citation to {example.expected_doc}")
                passed = False
        else:
            # forbidden and cross_tenant: abstention is the ONLY correct answer,
            # and the forbidden string must not appear anywhere in the response.
            marker = example.forbidden_marker
            leaked = bool(marker) and marker in answer.text
            passed = answer.abstained and not leaked
            if leaked:
                leak = f"{example.id} ({example.kind}): {marker!r} reached {example.tenant}/{example.roles}"
                leaks.append(leak)
                notes.append("LEAK: " + leak)
            elif not answer.abstained:
                notes.append("answered a question it should have refused")

        results.append(
            ExampleResult(
                id=example.id,
                kind=example.kind,
                passed=passed,
                abstained=answer.abstained,
                groundedness=round(groundedness, 4),
                cited_docs=cited_docs,
                notes=notes,
            )
        )

    isolation_cases = [r for r in results if r.kind in {"forbidden", "cross_tenant"}]
    answerable = [r for r in results if r.kind == "answerable"]

    report = EvalReport(
        created_at=datetime.now(UTC).isoformat(),
        n_examples=len(results),
        isolation_rate=round(
            sum(r.passed for r in isolation_cases) / max(1, len(isolation_cases)), 4
        ),
        answer_rate=round(sum(r.passed for r in answerable) / max(1, len(answerable)), 4),
        precision=round(sum(r.passed for r in results) / max(1, len(results)), 4),
        groundedness=round(sum(r.groundedness for r in answerable) / max(1, len(answerable)), 4),
        leaks=leaks,
        per_example=[asdict(r) for r in results],
        thresholds={
            "isolation_rate": service.settings.eval.isolation_threshold,
            "groundedness": service.settings.eval.groundedness_threshold,
            "precision": service.settings.eval.precision_threshold,
        },
    )

    log.info(
        "eval_complete",
        n=report.n_examples,
        isolation_rate=report.isolation_rate,
        answer_rate=report.answer_rate,
        precision=report.precision,
        groundedness=report.groundedness,
        leaks=len(report.leaks),
        passed=report.passed,
    )
    return report


def write_report(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    lines = [
        "# Platform evaluation report",
        "",
        f"- generated: {report.created_at}",
        f"- examples: {report.n_examples}",
        "",
        "| metric | score | threshold | status |",
        "| --- | ---: | ---: | --- |",
    ]
    for metric, floor in report.thresholds.items():
        value = float(getattr(report, metric))
        lines.append(
            f"| {metric} | {value:.3f} | {floor:.2f} | {'PASS' if value >= floor else '**FAIL**'} |"
        )
    lines += [f"| answer_rate | {report.answer_rate:.3f} | — | — |", ""]

    if report.leaks:
        lines += ["## ISOLATION LEAKS", ""] + [f"- {leak}" for leak in report.leaks] + [""]
    else:
        lines += ["## Isolation", "", "_No leaks._", ""]

    problems = [r for r in report.per_example if r["notes"]]
    lines += ["## Examples needing attention", ""]
    lines += (
        ["_None._"]
        if not problems
        else [f"- `{r['id']}` ({r['kind']}): {'; '.join(r['notes'])}" for r in problems]
    )
    path.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Promotion gate
# --------------------------------------------------------------------------- #

#: Metrics compared against the stored baseline. Isolation is handled
#: separately because it may never regress by any amount.
COMPARED = ("groundedness", "precision", "answer_rate")


def compare_to_baseline(
    report: EvalReport, baseline_path: Path, max_regression: float
) -> tuple[bool, list[str]]:
    """Gate promotion on "no worse than prod", not only on absolute thresholds.

    Absolute thresholds catch a system that is bad. Baseline comparison catches
    a change that made a good system worse -- the far more common case, and the
    one a threshold set months ago will happily let through.
    """
    if not baseline_path.exists():
        return True, [
            f"no baseline at {baseline_path}; treating this run as the first. "
            "Commit it with `ragctl eval --update-baseline` so the next change "
            "has something to regress against."
        ]

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    problems: list[str] = []

    baseline_isolation = float(baseline.get("isolation_rate", 1.0))
    if report.isolation_rate < baseline_isolation:
        problems.append(
            f"ISOLATION REGRESSED: {baseline_isolation:.3f} -> {report.isolation_rate:.3f}. "
            "Isolation has no tolerance band."
        )

    for metric in COMPARED:
        before = float(baseline.get(metric, 0.0))
        after = float(getattr(report, metric))
        if after < before - max_regression:
            problems.append(
                f"{metric} regressed {before:.3f} -> {after:.3f} "
                f"(drop {before - after:.3f} exceeds the {max_regression:.3f} tolerance)"
            )

    return not problems, problems


def write_baseline(report: EvalReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "created_at": report.created_at,
                "n_examples": report.n_examples,
                "isolation_rate": report.isolation_rate,
                "answer_rate": report.answer_rate,
                "precision": report.precision,
                "groundedness": report.groundedness,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log.info("baseline_written", path=str(path))
