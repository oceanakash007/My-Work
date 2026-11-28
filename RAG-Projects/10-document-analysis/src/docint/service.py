"""The service: ingest, extract, validate, route, store, answer, review.

The one place that knows the order the stages run in, which is what lets the CLI,
the HTTP API, the review UI and the eval harness exercise *the same* pipeline
rather than four similar ones that drift.

Two decisions live here rather than in a component.

**Idempotency is enforced, not hoped for.** Re-extracting an unchanged document
with an unchanged extractor must produce an identical result, and `ingest`
checks: it compares the new extraction's fingerprint against the stored one and
records `extraction_unchanged` rather than writing a duplicate row. That is what
makes "re-running extraction is safe" a property rather than a claim, and it is
what an auditor is really asking when they ask whether the process is
reproducible.

**Human decisions are never overwritten by a re-run.** A field a reviewer
approved or corrected keeps its status and value when the document is
re-extracted with the same extractor version. Silently discarding a human
judgement because a batch job ran again is the single worst thing a system like
this can do — it destroys the very record that makes the pipeline auditable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docint.extract.engine import Extractor
from docint.extract.financial import FinancialExtractor
from docint.extract.validate import apply_review_policy, validate_contract, validate_financial
from docint.logging_setup import configure_logging, get_logger
from docint.models import (
    Answer,
    Document,
    ExtractedField,
    Extraction,
    FieldStatus,
    UncorrectableFieldError,
    coerce_like,
)
from docint.parsing.pipeline import ScannedDocumentError, load_corpus, parse_pdf
from docint.qa.answer import answer_from_clauses
from docint.qa.retrieval import ClauseRetriever
from docint.qa.structured import StructuredQuery
from docint.schemas.contract import SCHEMA_NAME as CONTRACT_SCHEMA
from docint.schemas.financial import SCHEMA_NAME as FINANCIAL_SCHEMA
from docint.settings import Settings, build_settings
from docint.store import AuditLog, Store
from docint.telemetry import ANSWERS, REVIEW_DECISIONS, REVIEW_QUEUE, SCANNED, configure_tracing

log = get_logger(__name__)

# Which schema a document gets. Filename-based, and that is a deliberate
# simplification with a documented upgrade path: a real deployment classifies by
# content (see `docs/OPERATIONS.md`), and the seam is this one function.
FINANCIAL_PREFIXES = ("fs-", "accounts-", "annual-report-")


def schema_for(doc_id: str) -> str:
    return FINANCIAL_SCHEMA if doc_id.lower().startswith(FINANCIAL_PREFIXES) else CONTRACT_SCHEMA


@dataclass
class IngestReport:
    documents: int = 0
    pages: int = 0
    clauses: int = 0
    tables: int = 0
    extractions: int = 0
    unchanged: int = 0
    fields: int = 0
    flagged: int = 0
    issues: int = 0
    skipped: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def dump(self) -> dict[str, object]:
        return {
            "documents": self.documents,
            "pages": self.pages,
            "clauses": self.clauses,
            "tables": self.tables,
            "extractions": self.extractions,
            "unchanged": self.unchanged,
            "fields": self.fields,
            "flagged": self.flagged,
            "issues": self.issues,
            "skipped": self.skipped,
            "seconds": round(self.seconds, 3),
        }


class DocumentService:
    """One pipeline, used by every entry point."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.tracing = configure_tracing(
            settings.observability.service_name,
            settings.observability.trace_exporter,
            settings.observability.otlp_endpoint,
        )
        self.store = Store(settings)
        self.audit = AuditLog(settings)
        self.contracts = Extractor(settings)
        self.financials = FinancialExtractor(settings)
        self.retriever = ClauseRetriever(settings)
        self.structured = StructuredQuery(settings, self.store)
        self.documents: dict[str, Document] = {}
        self.report = IngestReport()
        self._built = False

    @classmethod
    def build(cls, env: str | None = None, ingest: bool = True) -> DocumentService:
        settings = build_settings(env)
        configure_logging(settings.observability.log_level, settings.observability.log_json)
        service = cls(settings)
        if ingest:
            service.ingest()
        return service

    # -- ingestion ------------------------------------------------------------- #

    def ingest(self, paths: list[Path] | None = None) -> IngestReport:
        started = time.perf_counter()
        report = IngestReport()

        if paths:
            documents = []
            for path in paths:
                try:
                    documents.append(parse_pdf(path, self.settings))
                except ScannedDocumentError as exc:
                    SCANNED.inc()
                    report.skipped.append(f"{path.stem}: needs OCR")
                    self.audit.append("document_skipped", doc_id=path.stem, reason=str(exc)[:300])
        else:
            documents = load_corpus(self.settings)
            report.skipped = [
                f"{path.stem}: needs OCR"
                for path in sorted(self.settings.resolved_path(self.settings.parsing.corpus_dir).glob("*.pdf"))
                if path.stem not in {document.doc_id for document in documents}
            ]

        for document in documents:
            self.documents[document.doc_id] = document
            self.retriever.add(document)
            self.store.record_document(
                document.doc_id,
                document.path,
                document.title,
                document.pages,
                document.document_hash,
                document.parser_version,
            )
            self.audit.append(
                "document_ingested",
                doc_id=document.doc_id,
                document_hash=document.document_hash,
                pages=document.pages,
                clauses=len(document.clauses),
                parser_version=document.parser_version,
            )
            report.documents += 1
            report.pages += document.pages
            report.clauses += len(document.clauses)
            report.tables += len(document.tables)

            extraction = self.extract(document, save=True)
            report.fields += len(extraction.fields)
            report.flagged += len(extraction.needs_review)
            report.issues += len(extraction.issues)
            if extraction.extraction_id.startswith("ex_") and self._was_unchanged(extraction):
                report.unchanged += 1
            else:
                report.extractions += 1

        self.retriever.build()
        self._built = True
        REVIEW_QUEUE.set(len(self.store.review_queue()))
        report.seconds = time.perf_counter() - started
        self.report = report
        log.info("ingested", **report.dump())
        return report

    def _was_unchanged(self, extraction: Extraction) -> bool:
        return getattr(extraction, "_unchanged", False)

    def extract(self, document: Document, save: bool = True) -> Extraction:
        """Extract, validate, route, and store — preserving human decisions.

        The order is load-bearing, and it is not the obvious one:

        1. Extract.
        2. Re-apply corrected **values**, before anything reads them.
        3. Validate, so cross-field rules compare the values now on the record.
        4. Route, so a contradiction can override a high confidence.
        5. Re-apply human **statuses** last, so the policy cannot re-flag a
           field a reviewer has already settled.

        Steps 2 and 3 were once the other way round. A reviewer corrected the
        Harbourgate expiry date to 2027, the rerun validated the *uncorrected*
        2026 date, and the saved record carried the old value, the old
        contradiction, and the reviewer's name against all three.
        """
        schema = schema_for(document.doc_id)
        if schema == FINANCIAL_SCHEMA:
            extraction = self.financials.extract(document)
        else:
            extraction = self.contracts.extract_contract(document, few_shot=self.few_shot(schema))

        decisions = self._decisions_for(extraction)
        extraction = self._reapply_corrected_values(extraction, decisions)

        validate = validate_financial if schema == FINANCIAL_SCHEMA else validate_contract
        extraction = extraction.model_copy(update={"issues": validate(extraction, self.settings)})
        extraction = apply_review_policy(extraction, self.settings)
        extraction = self._reapply_human_statuses(extraction, decisions)

        previous_id = self.store.latest_extraction_id(document.doc_id, schema)
        unchanged = False
        if previous_id:
            previous = next(
                (row for row in self.store.extractions(document.doc_id) if row["extraction_id"] == previous_id),
                None,
            )
            if previous and previous["fingerprint"] == extraction.fingerprint():
                unchanged = True

        if unchanged:
            object.__setattr__(extraction, "_unchanged", True)
            self.audit.append(
                "extraction_unchanged",
                doc_id=document.doc_id,
                schema=schema,
                extractor_version=extraction.extractor_version,
                fingerprint=extraction.fingerprint(),
            )
            log.info("extraction_unchanged", doc_id=document.doc_id, schema=schema)
            return extraction

        if save:
            self.store.save_extraction(extraction)
            self.audit.append(
                "extraction_saved",
                doc_id=document.doc_id,
                schema=schema,
                extraction_id=extraction.extraction_id,
                extractor_version=extraction.extractor_version,
                prompt_version=extraction.prompt_version,
                model_name=extraction.model_name,
                document_hash=extraction.document_hash,
                fingerprint=extraction.fingerprint(),
                fields=len(extraction.fields),
                auto_accepted=sum(1 for item in extraction.fields if item.status is FieldStatus.AUTO_ACCEPTED),
                flagged=len(extraction.needs_review),
                issues=[issue.rule for issue in extraction.issues],
            )
        return extraction

    def _decisions_for(self, extraction: Extraction) -> dict[str, dict[str, Any]]:
        """Reviews that still apply to this extractor version, by field name.

        A decision made against a *different* extractor version is deliberately
        excluded here and re-queued in `_reapply_human_statuses`. A new extractor
        version is a new opinion about the document, and a correction made
        against the old one may no longer apply. That is the conservative
        direction: an unnecessary review costs a minute, a stale correction
        survives an audit unnoticed.
        """
        reviews = [
            row for row in self.store.reviews(extraction.doc_id) if str(row["schema_name"]) == extraction.schema_name
        ]
        if not reviews:
            return {}
        versions = {
            str(row["extraction_id"]): str(row["extractor_version"])
            for row in self.store.extractions(extraction.doc_id)
        }
        out: dict[str, dict[str, Any]] = {}
        for row in reviews:
            decision = dict(row)
            decision["_same_version"] = versions.get(str(row["extraction_id"])) == extraction.extractor_version
            out[str(row["field_name"])] = decision
        return out

    def _reapply_corrected_values(self, extraction: Extraction, decisions: dict[str, dict[str, Any]]) -> Extraction:
        """Put corrected values back on the fields, before validation reads them.

        The anchor is left pointing at the sentence the *original* reading came
        from: that is where the value was found, and a reviewer disagreeing with
        it does not move it. `di verify` still passes, because it checks the
        quote against the page and not the value against the quote — so the
        divergence is recorded in words on the field instead.
        """
        applicable = {
            name: decision
            for name, decision in decisions.items()
            if decision["_same_version"] and str(decision["decision"]) == "corrected"
        }
        if not applicable:
            return extraction
        fields: list[ExtractedField] = []
        for item in extraction.fields:
            decision = applicable.get(item.name)
            if decision is None:
                fields.append(item)
                continue
            try:
                value = coerce_like(item.value, str(decision["new_value"]))
            except UncorrectableFieldError as exc:
                # Stored before the type check existed, or stored by a caller that
                # bypassed it. Keep the extracted value and say so; substituting a
                # string for a number here would corrupt every structured query.
                log.warning(
                    "correction_not_applicable",
                    doc_id=extraction.doc_id,
                    field=item.name,
                    error=str(exc),
                )
                fields.append(item.flag(f"a recorded correction could not be applied to this field: {exc}"))
                continue
            if value == item.value:
                fields.append(item)
                continue
            fields.append(
                item.model_copy(
                    update={
                        "value": value,
                        "reasons": [
                            f"value corrected by {decision['reviewer']} from {item.value} to {value}; "
                            "the anchor still points at the sentence the original reading came from",
                            *item.reasons,
                        ],
                    }
                )
            )
        return extraction.model_copy(update={"fields": fields})

    def _reapply_human_statuses(self, extraction: Extraction, decisions: dict[str, dict[str, Any]]) -> Extraction:
        """Settle the status of every field a human has ruled on — last."""
        if not decisions:
            return extraction
        fields: list[ExtractedField] = []
        for item in extraction.fields:
            decision = decisions.get(item.name)
            if not decision:
                fields.append(item)
                continue
            if not decision["_same_version"]:
                fields.append(
                    item.flag(
                        "a human decision exists for this field but was made against a different extractor "
                        "version, so it has been re-queued rather than carried forward"
                    )
                )
                continue
            fields.append(
                item.model_copy(
                    update={
                        "status": FieldStatus.HUMAN_CORRECTED
                        if str(decision["decision"]) == "corrected"
                        else FieldStatus.HUMAN_APPROVED,
                        "reasons": [
                            f"{decision['decision']} by {decision['reviewer']} at {decision['decided_at']}",
                            *item.reasons,
                        ],
                    }
                )
            )
        return extraction.model_copy(update={"fields": fields})

    # -- review ---------------------------------------------------------------- #

    def review_queue(self, schema_name: str | None = None) -> list[dict[str, Any]]:
        queue = self.store.review_queue(schema_name)
        REVIEW_QUEUE.set(len(queue))
        return queue

    def decide(
        self,
        doc_id: str,
        field_name: str,
        decision: str,
        reviewer: str,
        new_value: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Record a human decision. Approve or correct, always attributed.

        `reviewer` is required and is stored on the row and in the audit log.
        "Who checked this, and when" is the question a compliance audit opens
        with, and a review trail without an identity answers none of it.
        """
        if decision not in {"approved", "corrected"}:
            raise ValueError("decision must be 'approved' or 'corrected'")
        if decision == "corrected" and not new_value.strip():
            raise ValueError("a correction must supply a new value")
        if not reviewer.strip():
            raise ValueError("a review must record who made it")

        schema = schema_for(doc_id)
        extraction_id = self.store.latest_extraction_id(doc_id, schema)
        if not extraction_id:
            raise ValueError(f"no extraction found for {doc_id}")
        rows = {str(row["name"]): row for row in self.store.fields(extraction_id)}
        row = rows.get(field_name)
        if row is None:
            raise ValueError(f"{doc_id} has no field named {field_name}")

        old_value = str(row.get("value_text") or row.get("value_json") or "")
        coerced: Any = None
        if decision == "corrected":
            coerced = coerce_like(self.store.field_value(row), new_value)
        self.store.record_review(
            extraction_id=extraction_id,
            doc_id=doc_id,
            schema_name=schema,
            field_name=field_name,
            decision=decision,
            old_value=old_value,
            new_value=new_value,
            reviewer=reviewer,
            note=note,
            coerced_value=coerced if decision == "corrected" else None,
        )
        entry = self.audit.append(
            "review_decision",
            actor=reviewer,
            doc_id=doc_id,
            schema=schema,
            extraction_id=extraction_id,
            field=field_name,
            decision=decision,
            old_value=old_value,
            new_value=new_value,
            note=note,
            confidence=row.get("confidence"),
        )
        REVIEW_DECISIONS.labels(decision=decision).inc()
        REVIEW_QUEUE.set(len(self.store.review_queue()))
        log.info("review_decision", doc_id=doc_id, field=field_name, decision=decision, reviewer=reviewer)
        return entry

    def few_shot(self, schema_name: str) -> list[dict[str, str]]:
        """Corrections as few-shot examples for later extractions.

        A reviewer correcting the same field on the fifth document is telling the
        system something it should have learned on the first. These pairs are
        made available to the model path as examples; the rule path cannot use
        them directly, and says so rather than pretending to improve.
        """
        if not self.settings.review.collect_corrections:
            return []
        out: list[dict[str, str]] = []
        for row in self.store.reviews():
            if str(row["schema_name"]) != schema_name or str(row["decision"]) != "corrected":
                continue
            out.append(
                {
                    "field": str(row["field_name"]),
                    "extracted": str(row["old_value"]),
                    "corrected": str(row["new_value"]),
                    "note": str(row["note"] or ""),
                }
            )
        return out[-self.settings.review.max_few_shot_examples :]

    # -- questions --------------------------------------------------------------- #

    def ask(self, question: str, principal: str = "anonymous") -> Answer:
        """Structured first, retrieval second, and the answer says which.

        Structured first because a question that *is* a predicate over the
        extracted data has a complete answer, and retrieval would give a
        plausible one. The `source` field on the answer is not decoration: a
        reader needs to know whether they are looking at every matching document
        or the five that looked most relevant.
        """
        self._require_index()
        started = time.perf_counter()

        structured = self.structured.answer(question)
        if structured is not None:
            if self.settings.auth.log_access:
                self.audit.append(
                    "question_answered",
                    actor=principal,
                    question=question[:300],
                    source="structured",
                    rows=len(structured.rows),
                )
            structured.seconds = round(time.perf_counter() - started, 4)
            return structured

        results = self.retriever.search(question)
        answer = answer_from_clauses(question, results, self.settings)
        if self.settings.auth.log_access:
            self.audit.append(
                "question_answered",
                actor=principal,
                question=question[:300],
                source="retrieval",
                citations=[citation.marker for citation in answer.citations],
                abstained=answer.abstained,
            )
        answer.seconds = round(time.perf_counter() - started, 4)
        return answer

    def read_document(self, doc_id: str, principal: str) -> Document:
        """Fetch a parsed document, logging the access.

        Every read of document *content* is an audited event. In a legal or
        financial context "who looked at this" is itself a fact a compliance
        review asks about, and it cannot be reconstructed later if it was not
        recorded at the time.
        """
        document = self.documents.get(doc_id)
        if document is None:
            raise ValueError(f"unknown document: {doc_id}")
        if self.settings.auth.log_access:
            self.audit.append("document_read", actor=principal, doc_id=doc_id)
        return document

    # -- operations --------------------------------------------------------------- #

    def verify_anchors(self) -> list[dict[str, Any]]:
        """Re-check every stored anchor against the document it points at."""
        from docint.parsing.render import verify_anchor  # noqa: PLC0415
        from docint.telemetry import ANCHOR_DRIFT  # noqa: PLC0415

        problems: list[dict[str, Any]] = []
        for document in self.documents.values():
            extraction_id = self.store.latest_extraction_id(document.doc_id, schema_for(document.doc_id))
            if not extraction_id:
                continue
            for row in self.store.fields(extraction_id):
                anchor = Store.anchor_from_row(row)
                if anchor is None:
                    continue
                ok, detail = verify_anchor(anchor, document.path)
                if not ok:
                    ANCHOR_DRIFT.inc()
                    problems.append(
                        {"doc_id": document.doc_id, "field": row["name"], "page": anchor.page, "detail": detail}
                    )
        return problems

    def status(self) -> dict[str, object]:
        return {
            "env": self.settings.env,
            "extraction_provider": self.settings.extraction.provider,
            "extractor_version": self.settings.extraction.extractor_version,
            "confidence_threshold": self.settings.review.confidence_threshold,
            "tracing": self.tracing,
            "documents": sorted(self.documents),
            "ingest": self.report.dump(),
            "store": self.store.counts(),
            "retriever": self.retriever.counts(),
            "audit_chain": "intact" if not self.audit.verify() else "broken",
        }

    def health(self) -> list[str]:
        problems = list(self.settings.insecure_defaults())
        if self._built and not self.documents:
            problems.append("no documents were ingested; the corpus directory is empty or unreadable")
        golden = self.settings.resolved_path(self.settings.eval.golden_path)
        if not golden.is_file():
            problems.append(f"eval golden set missing at {golden}")
        chain = self.audit.verify()
        if chain:
            problems.extend(f"audit log: {problem}" for problem in chain)
        if self._built and not self.retriever.chunks:
            problems.append("the retriever has no chunks; open-ended questions cannot be answered")
        return problems

    def _require_index(self) -> None:
        if not self._built:
            raise RuntimeError("documents have not been ingested; call ingest() first")


def answered_counter() -> Any:  # pragma: no cover - convenience for tests
    return ANSWERS
