"""The golden set, the judges, and the gate.

What is measured here is chosen from what goes wrong in this domain, not from
what is convenient to score.

* **field_accuracy** — is the extracted value right? The obvious one.
* **anchor_accuracy** — does the recorded rectangle actually contain the quoted
  text, on the page it claims? Gated at 1.0, with no tolerance, because an
  anchor is the entire compliance claim: a value with a citation that points
  somewhere else is worse than a value with no citation at all, since somebody
  will rely on it.
* **routing_accuracy** — did the field end up where it belongs, auto-accepted or
  in the review queue? Also gated at 1.0. It is structural and binary, and
  averaging it hides the regression it exists to catch: a threshold drifting
  upward until everything is flagged, or downward until nothing is.
* **validation_recall** — of the contradictions planted in the corpus, how many
  were found. A validation layer that stops firing is invisible in every other
  metric.
* **citation_integrity** — does every marker in an answer resolve to a retrieved
  source?
* **answer_accuracy** and **source_accuracy** — for questions: right answer, and
  answered by the right *route*. The second matters because a structured
  question answered by retrieval returns a plausible subset rather than a
  complete one, and nothing in the text says so.

Every judge is run against a deliberately broken input in
`tests/unit/test_judges.py`. A judge that has never returned zero has never been
tested.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import yaml
from pydantic import BaseModel, Field

from docint.logging_setup import get_logger
from docint.models import Answer, FieldStatus
from docint.parsing.render import verify_anchor
from docint.qa.answer import citations_resolve
from docint.service import DocumentService, schema_for
from docint.settings import Settings
from docint.store import Store

log = get_logger(__name__)


class FieldCase(BaseModel):
    """One expected extraction."""

    doc_id: str
    field: str
    expect: str = ""
    """The expected value, compared as a normalised string."""
    expect_page: int = 0
    expect_clause: str = ""
    expect_status: str = "auto_accepted"
    """auto_accepted | needs_review — the routing assertion."""
    expect_anchor: bool = True
    """False for a value derived from ABSENCE.

    "This agreement has no auto-renewal clause" is a real extracted value with no
    source location, because the evidence for it is that nothing in the document
    says otherwise. Demanding an anchor would force one to be invented, and an
    invented anchor is the failure this whole system is built to prevent. The
    exception is declared per case rather than inferred, so it stays visible.
    """
    notes: str = ""


class IssueCase(BaseModel):
    """A contradiction the corpus contains on purpose."""

    doc_id: str
    rule: str
    notes: str = ""


class QuestionCase(BaseModel):
    question: str
    expect: list[str] = Field(default_factory=list)
    expect_source: str = "retrieval"
    expect_docs: list[str] = Field(default_factory=list)
    expect_abstain: bool = False
    notes: str = ""


@dataclass
class EvalResult:
    metrics: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    cases: int = 0
    passed_count: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    seconds: float = 0.0
    passed: bool = True

    def dump(self) -> dict[str, Any]:
        return {
            "metrics": {name: round(value, 4) for name, value in sorted(self.metrics.items())},
            "thresholds": self.thresholds,
            "cases": self.cases,
            "passed": self.passed_count,
            "failures": self.failures,
            "regressions": self.regressions,
            "seconds": round(self.seconds, 3),
            "gate": "PASSED" if self.passed else "FAILED",
        }

    def render(self) -> str:
        lines = ["", f"{'metric':<22}{'score':>8}{'threshold':>12}"]
        for name, value in sorted(self.metrics.items()):
            threshold = self.thresholds.get(name)
            mark = "" if threshold is None else ("  ok" if value >= threshold else "  FAIL")
            lines.append(f"{name:<22}{value:>8.3f}{'' if threshold is None else f'{threshold:>12.3f}'}{mark}")
        lines.append("")
        lines.append(f"{self.cases} cases, {self.passed_count} passed, {self.seconds:.1f}s")
        for failure in self.failures[:12]:
            lines.append(f"  FAIL {failure['case']}: {failure['detail']}")
        for regression in self.regressions:
            lines.append(f"  REGRESSION {regression}")
        lines.append("")
        lines.append("GATE PASSED" if self.passed else "GATE FAILED")
        return "\n".join(lines)


def load_golden(settings: Settings) -> dict[str, Any]:
    path = settings.resolved_path(settings.eval.golden_path)
    if not path.is_file():  # pragma: no cover - the file is committed
        raise FileNotFoundError(f"golden set not found at {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _normalise(value: Any) -> str:
    """Compare values as strings, but forgivingly about presentation.

    "GBP 1,200,000" and "GBP 1200000" are the same cap; "2025-03-14" and
    "2025-03-14 00:00:00" the same date. A comparison that fails on a comma
    measures the formatter, not the extraction.
    """
    text = str(value if value is not None else "").strip().lower()
    return text.replace(",", "").replace("  ", " ").rstrip(".0 ") if "." in text else text.replace(",", "")


# -- the judges ------------------------------------------------------------------- #


def judge_field(row: dict[str, Any] | None, case: FieldCase) -> tuple[bool, str]:
    if row is None:
        return False, f"{case.doc_id}.{case.field} was not extracted at all"
    if case.expect:
        actual = _normalise(row.get("value_text") or row.get("value_json"))
        if _normalise(case.expect) not in actual and actual not in _normalise(case.expect):
            return False, f"expected {case.expect!r}, got {row.get('value_text')!r}"
    return True, "value matches"


def judge_anchor(row: dict[str, Any] | None, case: FieldCase, pdf_path: str) -> tuple[bool, str]:
    """The rectangle must be on the right page and contain the quoted text.

    Both halves. A box on the right page around the wrong paragraph passes a
    page check and fails a reviewer, which is the failure that makes
    bbox-anchoring worth the trouble in the first place.
    """
    if row is None:
        return False, "no field, so no anchor"
    anchor = Store.anchor_from_row(row)
    if anchor is None:
        if not case.expect_anchor:
            return True, "no anchor expected: this value is derived from absence"
        return False, "the field has no anchor"
    if case.expect_page and anchor.page != case.expect_page:
        return False, f"anchored to page {anchor.page}, expected {case.expect_page}"
    if case.expect_clause and case.expect_clause.lower() not in anchor.clause_label.lower():
        return False, f"anchored to clause {anchor.clause_label!r}, expected {case.expect_clause!r}"
    ok, detail = verify_anchor(anchor, pdf_path)
    return ok, detail


def judge_routing(row: dict[str, Any] | None, case: FieldCase) -> tuple[bool, str]:
    if row is None:
        return False, "no field to route"
    status = str(row["status"])
    wanted = case.expect_status
    if wanted == "auto_accepted" and status in {FieldStatus.AUTO_ACCEPTED.value, FieldStatus.HUMAN_APPROVED.value}:
        return True, status
    if wanted == status:
        return True, status
    return False, f"status is {status}, expected {wanted}"


def judge_answer(answer: Answer, case: QuestionCase) -> tuple[bool, str]:
    if case.expect_abstain:
        return (answer.abstained, "abstained" if answer.abstained else "answered when it should have abstained")
    missing = [item for item in case.expect if item.lower() not in answer.text.lower()]
    if missing:
        return False, f"missing {missing}"
    if case.expect_docs:
        cited = " ".join(citation.doc_id for citation in answer.citations)
        absent = [doc for doc in case.expect_docs if doc not in cited]
        if absent:
            return False, f"expected citations to {absent}, cited {sorted({c.doc_id for c in answer.citations})}"
    return True, "answer matches"


def judge_source(answer: Answer, case: QuestionCase) -> tuple[bool, str]:
    """Answered by the right route.

    A structured question answered by retrieval returns the documents that look
    relevant, not the ones that satisfy the predicate — a different set, with no
    indication in the text that it is incomplete.
    """
    if answer.abstained and case.expect_abstain:
        return True, "abstained"
    return (
        answer.source == case.expect_source,
        f"answered from {answer.source}, expected {case.expect_source}",
    )


def judge_citations(answer: Answer) -> tuple[bool, str]:
    dangling = citations_resolve(answer)
    return (not dangling, "all markers resolve" if not dangling else f"dangling markers: {dangling}")


# -- the run ----------------------------------------------------------------------- #


class ReviewedStoreError(RuntimeError):
    """The store under evaluation carries human decisions.

    The golden set describes what the *extractor* produces unaided: values,
    anchors and routing before anyone has looked at them. A store where a
    reviewer has corrected a value or approved a flagged field no longer holds
    that, so scoring it measures the reviewer.

    Raised rather than scored, because the failure it replaces was unreadable:
    running `di eval` against a working store after one correction reported a
    wrong value, a routing miss and a validation rule that "did not fire" — three
    alarms, none of them true, and nothing pointing at the review that caused
    them.
    """


def _refuse_a_reviewed_store(service: DocumentService, golden: dict[str, Any]) -> None:
    wanted = {str(case["doc_id"]) for case in golden.get("fields", []) if case.get("doc_id")}
    reviewed = sorted({str(row["doc_id"]) for row in service.store.reviews() if str(row["doc_id"]) in wanted})
    if not reviewed:
        return
    raise ReviewedStoreError(
        f"the store at {service.store.path} holds human review decisions for {', '.join(reviewed)}, "
        "and the golden set describes the extractor's unaided output. Evaluate a clean store: "
        "`di eval --env test`, or point DI_STORE__SQLITE_PATH at a fresh file."
    )


def run_eval(service: DocumentService) -> EvalResult:
    started = time.perf_counter()
    settings = service.settings
    golden = load_golden(settings)
    _refuse_a_reviewed_store(service, golden)
    result = EvalResult()
    scores: dict[str, list[float]] = {}

    def record(name: str, ok: bool) -> None:
        scores.setdefault(name, []).append(1.0 if ok else 0.0)

    # Fields: value, anchor, routing.
    for raw in golden.get("fields", []):
        case = FieldCase(**raw)
        result.cases += 1
        extraction_id = service.store.latest_extraction_id(case.doc_id, schema_for(case.doc_id))
        row = next((item for item in service.store.fields(extraction_id or "") if item["name"] == case.field), None)
        document = service.documents.get(case.doc_id)
        value_ok, value_detail = judge_field(row, case)
        anchor_ok, anchor_detail = (
            judge_anchor(row, case, document.path) if document else (False, "document not loaded")
        )
        routing_ok, routing_detail = judge_routing(row, case)
        record("field_accuracy", value_ok)
        record("anchor_accuracy", anchor_ok)
        record("routing_accuracy", routing_ok)
        if value_ok and anchor_ok and routing_ok:
            result.passed_count += 1
        else:
            result.failures.append(
                {
                    "case": f"{case.doc_id}.{case.field}",
                    "detail": "; ".join(
                        part
                        for part, ok in (
                            (value_detail, value_ok),
                            (anchor_detail, anchor_ok),
                            (routing_detail, routing_ok),
                        )
                        if not ok
                    ),
                }
            )

    # Validation: the contradictions planted in the corpus must be found.
    for raw in golden.get("issues", []):
        issue_case = IssueCase(**raw)
        result.cases += 1
        extraction_id = service.store.latest_extraction_id(issue_case.doc_id, schema_for(issue_case.doc_id))
        rules = {str(issue["rule"]) for issue in service.store.issues(extraction_id or "")}
        found = issue_case.rule in rules
        record("validation_recall", found)
        if found:
            result.passed_count += 1
        else:
            result.failures.append(
                {
                    "case": f"{issue_case.doc_id}!{issue_case.rule}",
                    "detail": f"rule did not fire; fired: {sorted(rules)}",
                }
            )

    # Questions: answer, route, citation integrity.
    for raw in golden.get("questions", []):
        question_case = QuestionCase(**raw)
        result.cases += 1
        answer = service.ask(question_case.question, principal="eval")
        answer_ok, answer_detail = judge_answer(answer, question_case)
        source_ok, source_detail = judge_source(answer, question_case)
        citations_ok, citations_detail = judge_citations(answer)
        record("answer_accuracy", answer_ok)
        record("source_accuracy", source_ok)
        record("citation_integrity", citations_ok)
        if answer_ok and source_ok and citations_ok:
            result.passed_count += 1
        else:
            result.failures.append(
                {
                    "case": question_case.question[:70],
                    "detail": "; ".join(
                        part
                        for part, ok in (
                            (answer_detail, answer_ok),
                            (source_detail, source_ok),
                            (citations_detail, citations_ok),
                        )
                        if not ok
                    ),
                }
            )

    result.metrics = {name: sum(values) / len(values) for name, values in scores.items() if values}
    result.thresholds = {
        "field_accuracy": settings.eval.min_field_accuracy,
        "anchor_accuracy": settings.eval.min_anchor_accuracy,
        "routing_accuracy": settings.eval.min_routing_accuracy,
        "validation_recall": settings.eval.min_validation_recall,
        "citation_integrity": settings.eval.min_citation_integrity,
        "answer_accuracy": settings.eval.min_answer_accuracy,
        "source_accuracy": 1.0,
    }
    result.regressions = _regressions(settings, result.metrics)
    result.passed = (
        all(result.metrics.get(name, 0.0) >= threshold for name, threshold in result.thresholds.items())
        and not result.regressions
    )
    result.seconds = time.perf_counter() - started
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
        if name in metrics and metrics[name] < previous - tolerance
    ]


def write_baseline(settings: Settings, result: EvalResult) -> Any:
    """Write the committed baseline — the scores, not the run.

    `seconds` is left out deliberately. It changes on every machine and every
    run, so committing it means a diff on a file whose whole purpose is that a
    diff is a regression.
    """
    path = settings.resolved_path(settings.eval.baseline_path)
    payload = {key: value for key, value in result.dump().items() if key != "seconds"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
