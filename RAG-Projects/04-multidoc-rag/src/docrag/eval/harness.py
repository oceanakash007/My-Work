"""The eval harness and the promotion gate.

Beyond the usual four (faithfulness, relevancy, precision, recall), a
multi-document system has three properties that fail independently of answer
quality and are measured separately here:

**Citation coverage.** The fraction of claims that carry at least one
``[doc_id § heading]`` locator. An answer can be faithful and relevant and
still useless to a reader who needs to check it; a claim with no locator is a
claim that cannot be checked.

**Cross-document rate.** For questions labelled as needing more than one
document, whether the answer actually cites the documents it needs. This is
the metric that catches the single most common multi-document failure: a
comparative question answered, fluently and faithfully, from the one document
that happened to embed closest.

**Dedup effect.** The same unscoped questions with duplicate collapse on and
off, reporting how many distinct passages reach the top-k either way. This
is the evidence that dedup does what the design says; without it the
``duplicate_of`` machinery is an assertion.

And the **vector baseline**: every question answered by plain dense top-k
retrieval over the same children -- no collapse, no diversity constraint, no
reranking, no decomposition -- so the pipeline's numbers are a *difference*
against something, not a bare score.

The gate has two parts, and both must pass: absolute thresholds (quality is
acceptable) AND no regression against the committed baseline (this change did
not make it worse).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from docrag.eval.judges import Scores, is_refusal, score_all
from docrag.generation.generate import Generator
from docrag.logging_setup import get_logger
from docrag.models import Answer, SearchFilter
from docrag.retrieval.search import Searcher
from docrag.service import DocRagService
from docrag.settings import Settings

log = get_logger(__name__)

COMPARED = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_coverage",
    "citation_precision",
    "cross_document_rate",
)


@dataclass
class GoldenExample:
    id: str
    question: str
    kind: str = "single"  # single | comparative | enumeration | filtered | abstain
    filter: dict[str, Any] = field(default_factory=dict)
    expected_terms: list[str] = field(default_factory=list)
    expected_docs: list[str] = field(default_factory=list)
    expect_cross_document: bool = False
    must_abstain: bool = False
    note: str = ""


@dataclass
class ExampleResult:
    id: str
    kind: str
    question: str
    strategy: str
    sub_questions: int
    cited_documents: list[str]
    abstained: bool
    must_abstain: bool
    citation_coverage: float
    citation_precision: float | None
    cross_document_ok: bool | None
    scores: Scores
    answer: str = ""


@dataclass
class EvalReport:
    examples: int = 0
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    citation_coverage: float = 0.0
    citation_precision: float = 0.0
    citation_precision_examples: int = 0
    cross_document_rate: float = 0.0
    cross_document_examples: int = 0
    abstention_rate: float = 0.0
    precision_examples: int = 0
    dedup_distinct_passages_with_collapse: float = 0.0
    dedup_distinct_passages_without_collapse: float = 0.0
    dedup_examples: int = 0
    baseline_faithfulness: float = 0.0
    baseline_context_recall: float = 0.0
    baseline_cross_document_rate: float = 0.0
    results: list[ExampleResult] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k not in {"results", "failures"}}

    def format_table(self) -> str:
        return "\n".join(
            [
                f"Golden set: {self.examples} examples",
                "",
                f"  faithfulness          {self.faithfulness:.3f}   (vector baseline {self.baseline_faithfulness:.3f})",
                f"  answer_relevancy      {self.answer_relevancy:.3f}",
                f"  context_precision     {self.context_precision:.3f}   ({self.precision_examples} labelled)",
                f"  context_recall        {self.context_recall:.3f}   (vector baseline {self.baseline_context_recall:.3f})",
                f"  citation_coverage     {self.citation_coverage:.3f}",
                f"  citation_precision    {self.citation_precision:.3f}   ({self.citation_precision_examples} single-document examples)",
                f"  cross_document_rate   {self.cross_document_rate:.3f}   "
                f"(vector baseline {self.baseline_cross_document_rate:.3f}; {self.cross_document_examples} examples)",
                f"  abstention            {self.abstention_rate:.3f}   (must be 1.000)",
                f"  dedup effect          {self.dedup_distinct_passages_with_collapse:.2f} distinct passages in top-k with "
                f"collapse vs {self.dedup_distinct_passages_without_collapse:.2f} without ({self.dedup_examples} unscoped questions)",
            ]
        )


def load_golden(path: Path) -> list[GoldenExample]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [GoldenExample(**row) for row in data.get("examples", [])]


def _contexts(answer: Answer) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for group in answer.groups:
        for hit in group.hits:
            if hit.parent.parent_id not in seen:
                seen.add(hit.parent.parent_id)
                out.append(hit.parent.text)
    return out


def _per_unit_docs(answer: Answer) -> list[list[str]]:
    seen: set[str] = set()
    out: list[list[str]] = []
    for group in answer.groups:
        for hit in group.hits:
            if hit.parent.parent_id not in seen:
                seen.add(hit.parent.parent_id)
                out.append([hit.doc_id])
    return out


def _citation_coverage(answer: Answer) -> float:
    if not answer.claims:
        return 1.0 if answer.abstained else 0.0
    return sum(1 for c in answer.claims if c.locators) / len(answer.claims)


def _citation_precision(example: GoldenExample, cited: list[str]) -> float | None:
    """Of the documents cited, how many were the right ones.

    Single-document questions only, where ``expected_docs`` is the whole
    truth. It catches the failure recall and faithfulness both miss: a
    question about Fathom's cure period answered, faithfully, with Cinder's.
    """
    if example.kind not in {"single", "filtered"} or not example.expected_docs or not cited:
        return None
    return len(set(cited) & set(example.expected_docs)) / len(cited)


def _cross_document_ok(example: GoldenExample, cited: list[str]) -> bool | None:
    if not example.expect_cross_document:
        return None
    if example.expected_docs:
        return set(example.expected_docs) <= set(cited)
    return len(cited) >= 2


def _baseline_searcher(service: DocRagService) -> Searcher:
    """Plain dense top-k: no collapse, no diversity cap, no reranking."""
    naive = service.settings.retrieval.model_copy(
        update={"collapse_duplicates": False, "max_per_document": 10_000, "rerank": False}
    )
    return Searcher(service.store, service.embedder, naive, service.settings.rerank, None)


def run_eval(service: DocRagService, settings: Settings, with_baseline: bool = True) -> EvalReport:
    examples = load_golden(settings.resolved_path(settings.eval.golden_path))
    report = EvalReport(examples=len(examples))
    generator = Generator(settings, service.model)
    baseline = _baseline_searcher(service) if with_baseline else None
    no_collapse = Searcher(
        service.store,
        service.embedder,
        service.settings.retrieval.model_copy(update={"collapse_duplicates": False}),
        service.settings.rerank,
        service.reranker,
    )

    totals = dict.fromkeys(("faithfulness", "answer_relevancy", "context_recall"), 0.0)
    coverage_total = 0.0
    cited_precision_total, cited_precision_count = 0.0, 0
    precision_total, precision_count = 0.0, 0
    cross_ok, cross_total = 0, 0
    base_cross_ok = 0
    abstain_expected, abstain_correct = 0, 0
    base_faith, base_recall = 0.0, 0.0
    dedup_with, dedup_without, dedup_n = 0.0, 0.0, 0
    scored = 0

    for example in examples:
        flt = SearchFilter(**example.filter) if example.filter else SearchFilter()
        answer = service.answer(example.question, flt)
        contexts = _contexts(answer)
        retrieved_docs = sorted({g.doc_id for g in answer.groups})
        cited = answer.cited_documents

        # Scored on the CLAIMS when there are any: the structured comparison's
        # header ("9 of 9 documents address this question ...") is a
        # statement about the answer, not part of it, and the entries for
        # documents with no relevant content are refusals that would make
        # the whole answer read as one.
        scored_text = " ".join(c.text for c in answer.claims) if answer.claims else answer.answer
        scores = score_all(
            question=example.question,
            answer=scored_text,
            contexts=contexts,
            expected_terms=example.expected_terms,
            expected_docs=example.expected_docs,
            doc_ids=retrieved_docs,
            per_unit_docs=_per_unit_docs(answer),
        )
        coverage = _citation_coverage(answer)
        precision_cited = _citation_precision(example, cited)
        cross = _cross_document_ok(example, cited)

        if example.must_abstain:
            abstain_expected += 1
            refused = answer.abstained or is_refusal(answer.answer)
            abstain_correct += int(refused)
            if not refused:
                report.failures.append(
                    f"{example.id}: answered a question it should have refused -- {answer.answer[:120]!r}"
                )
        else:
            scored += 1
            for key in totals:
                totals[key] += getattr(scores, key)
            coverage_total += coverage
            if precision_cited is not None:
                cited_precision_total += precision_cited
                cited_precision_count += 1
                if precision_cited < 1.0:
                    report.failures.append(
                        f"{example.id}: cited {sorted(set(cited) - set(example.expected_docs))} for a question about {example.expected_docs}"
                    )
            if scores.context_precision is not None:
                precision_total += scores.context_precision
                precision_count += 1
            if scores.context_recall < 0.5 and example.expected_docs:
                report.failures.append(
                    f"{example.id}: retrieval missed expected document(s) {example.expected_docs} (got {retrieved_docs[:6]})"
                )
            if answer.abstained:
                report.failures.append(f"{example.id}: abstained on an answerable question")

        if cross is not None:
            cross_total += 1
            cross_ok += int(cross)
            if not cross:
                report.failures.append(
                    f"{example.id}: expected citations from {example.expected_docs or '>=2 documents'}, cited {cited}"
                )

        # Dedup effect: unscoped, non-decomposed questions only -- the cases
        # where collapse is active and could change what reaches the top-k.
        # Measured as DISTINCT PASSAGES (duplicate families) in the top-k,
        # not distinct documents: the diversity cap already spreads hits
        # across documents, so document counts do not move; what collapse
        # changes is whether five of eight slots hold the same clause.
        if flt.is_empty and not answer.decomposition.decomposed and not example.must_abstain:
            with_groups, _, _ = service.searcher.search(example.question, flt)
            # Duplicates are excluded at the store filter for unscoped
            # searches, so "collapse off" must also ask the store for them.
            without_groups, _, _ = no_collapse.search(
                example.question, flt.model_copy(update={"include_duplicates": True})
            )
            dedup_with += len({h.child.duplicate_of or h.child.child_id for g in with_groups for h in g.hits})
            dedup_without += len(
                {h.child.duplicate_of or h.child.child_id for g in without_groups for h in g.hits}
            )
            dedup_n += 1

        if baseline is not None and not example.must_abstain:
            groups, _, _ = baseline.search(
                example.question, flt.model_copy(update={"include_duplicates": True})
            )
            sub = generator.answer_groups(example.question, groups)
            base_docs = sorted({g.doc_id for g in groups})
            base_contexts = [h.parent.text for g in groups for h in g.hits]
            base_scores = score_all(
                question=example.question,
                answer=sub.answer,
                contexts=base_contexts,
                expected_terms=example.expected_terms,
                expected_docs=example.expected_docs,
                doc_ids=base_docs,
            )
            base_faith += base_scores.faithfulness
            base_recall += base_scores.context_recall
            base_cited = sorted({d for c in sub.claims for d in c.doc_ids})
            if cross is not None:
                base_cross_ok += int(bool(_cross_document_ok(example, base_cited)))

        report.results.append(
            ExampleResult(
                id=example.id,
                kind=example.kind,
                question=example.question,
                strategy=answer.decomposition.strategy,
                sub_questions=len(answer.decomposition.sub_questions),
                cited_documents=cited,
                abstained=answer.abstained,
                must_abstain=example.must_abstain,
                citation_coverage=round(coverage, 4),
                citation_precision=precision_cited,
                cross_document_ok=cross,
                scores=scores,
                answer=answer.answer[:400],
            )
        )

    denominator = max(scored, 1)
    report.faithfulness = round(totals["faithfulness"] / denominator, 4)
    report.answer_relevancy = round(totals["answer_relevancy"] / denominator, 4)
    report.context_recall = round(totals["context_recall"] / denominator, 4)
    report.citation_coverage = round(coverage_total / denominator, 4)
    report.citation_precision = (
        round(cited_precision_total / cited_precision_count, 4) if cited_precision_count else 1.0
    )
    report.citation_precision_examples = cited_precision_count
    report.context_precision = round(precision_total / precision_count, 4) if precision_count else 1.0
    report.precision_examples = precision_count
    report.cross_document_rate = round(cross_ok / cross_total, 4) if cross_total else 1.0
    report.cross_document_examples = cross_total
    report.abstention_rate = round(abstain_correct / abstain_expected, 4) if abstain_expected else 1.0
    report.dedup_examples = dedup_n
    report.dedup_distinct_passages_with_collapse = round(dedup_with / dedup_n, 3) if dedup_n else 0.0
    report.dedup_distinct_passages_without_collapse = round(dedup_without / dedup_n, 3) if dedup_n else 0.0
    report.baseline_faithfulness = round(base_faith / denominator, 4)
    report.baseline_context_recall = round(base_recall / denominator, 4)
    report.baseline_cross_document_rate = round(base_cross_ok / cross_total, 4) if cross_total else 1.0
    return report


# --------------------------------------------------------------------------- #
# the promotion gate
# --------------------------------------------------------------------------- #


def check_thresholds(report: EvalReport, settings: Settings) -> list[str]:
    checks = (
        ("faithfulness", report.faithfulness, settings.eval.min_faithfulness),
        ("answer_relevancy", report.answer_relevancy, settings.eval.min_answer_relevancy),
        ("context_recall", report.context_recall, settings.eval.min_context_recall),
        ("citation_coverage", report.citation_coverage, settings.eval.min_citation_coverage),
        ("citation_precision", report.citation_precision, settings.eval.min_citation_precision),
        ("cross_document_rate", report.cross_document_rate, settings.eval.min_cross_document_rate),
    )
    failures = [
        f"{name} {value:.3f} is below the threshold {threshold:.3f}"
        for name, value, threshold in checks
        if value < threshold
    ]
    if report.abstention_rate < 1.0:
        failures.append(
            f"abstention_rate {report.abstention_rate:.3f} is below 1.000: the system answered a question it should have refused"
        )
    return failures


def compare_to_baseline(report: EvalReport, baseline: dict[str, Any], tolerance: float) -> list[str]:
    regressions: list[str] = []
    for metric in COMPARED:
        previous = baseline.get(metric)
        if previous is None:
            continue
        current = getattr(report, metric)
        if current < previous - tolerance:
            regressions.append(
                f"{metric} regressed: {current:.3f} vs baseline {previous:.3f} (tolerance {tolerance:.3f})"
            )
    if baseline.get("abstention_rate", 1.0) > report.abstention_rate:
        regressions.append(
            f"abstention_rate regressed: {report.abstention_rate:.3f} vs {baseline['abstention_rate']:.3f}"
        )
    return regressions


def load_baseline(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def write_baseline(report: EvalReport, path: Path) -> None:
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
