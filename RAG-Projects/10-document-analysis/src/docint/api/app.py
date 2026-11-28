"""The HTTP surface: the API, the review UI, and the audit endpoints.

Three groups of endpoints with three different audiences, and the access
controls differ accordingly:

* **Questions and extractions** (`rag:read`) — the register and the reporting
  jobs.
* **The review UI** (`review:write`) — a human deciding on a flagged field. The
  UI is server-rendered HTML and lives behind the same guard as the API.
* **Audit** (`audit:read`) — exports and chain verification. A separate scope
  because an audit export quotes source text from every document and is the
  single most sensitive thing this service produces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, PlainTextResponse

from docint.api.auth import Guard, Principal
from docint.api.review_ui import decided_page, error_page, queue_page, review_page
from docint.api.schemas import (
    AnswerOut,
    AskRequest,
    AuditVerifyResponse,
    CitationOut,
    DecideRequest,
    ExtractionOut,
    FieldOut,
    HealthResponse,
    QueueOut,
)
from docint.logging_setup import get_logger
from docint.models import Answer
from docint.parsing.render import render_anchor
from docint.service import DocumentService, schema_for
from docint.store import Store
from docint.telemetry import ACCESS_EVENTS, metrics_payload

log = get_logger(__name__)


def _answer_out(answer: Answer) -> AnswerOut:
    return AnswerOut(
        question=answer.question,
        answer=answer.text,
        source=answer.source,
        citations=[
            CitationOut(
                doc_id=citation.doc_id,
                page=citation.page,
                bbox=citation.bbox.model_dump(),
                quote=citation.quote,
                clause_label=citation.clause_label,
                marker=citation.marker,
            )
            for citation in answer.citations
        ],
        rows=answer.rows,
        abstained=answer.abstained,
        redacted=answer.redacted,
        seconds=answer.seconds,
    )


def _field_out(row: dict[str, Any]) -> FieldOut:
    value_json = row.get("value_json")
    bbox_json = row.get("bbox_json")
    return FieldOut(
        doc_id=str(row["doc_id"]),
        schema_name=str(row.get("schema_name") or row.get("schema_of") or ""),
        name=str(row["name"]),
        value=json.loads(str(value_json)) if value_json else None,
        raw=str(row.get("raw") or ""),
        confidence=float(row.get("confidence") or 0.0),
        status=str(row["status"]),
        reasons=json.loads(str(row.get("reasons") or "[]")),
        method=str(row.get("method") or ""),
        page=int(row["page"]) if row.get("page") is not None else None,
        bbox=json.loads(str(bbox_json)) if bbox_json else None,
        quote=str(row.get("quote") or ""),
        clause_label=str(row.get("clause_label") or ""),
    )


def create_app(service: DocumentService | None = None, env: str | None = None) -> FastAPI:
    service = service or DocumentService.build(env)
    guard = Guard(service.settings)
    app = FastAPI(
        title="docint",
        version="0.1.0",
        summary="Anchored extraction, cross-field validation, human review and an auditable trail.",
    )
    app.state.service = service

    # -- questions ----------------------------------------------------------- #

    @app.post("/ask", response_model=AnswerOut)
    def ask(body: AskRequest, principal: Principal = Depends(guard)) -> AnswerOut:
        principal.require("rag:read")
        ACCESS_EVENTS.labels(principal_kind="authenticated" if principal.authenticated else "anonymous").inc()
        return _answer_out(service.ask(body.question, principal=principal.subject))

    @app.get("/documents")
    def documents(principal: Principal = Depends(guard)) -> list[dict[str, Any]]:
        principal.require("rag:read")
        return service.store.documents()

    @app.get("/extractions/{doc_id}", response_model=ExtractionOut)
    def extraction(doc_id: str, principal: Principal = Depends(guard)) -> ExtractionOut:
        principal.require("rag:read")
        schema = schema_for(doc_id)
        extraction_id = service.store.latest_extraction_id(doc_id, schema)
        if not extraction_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"no extraction for {doc_id}")
        header = next(row for row in service.store.extractions(doc_id) if row["extraction_id"] == extraction_id)
        # An audited read: this endpoint returns quoted source text.
        service.audit.append("extraction_read", actor=principal.subject, doc_id=doc_id, extraction_id=extraction_id)
        return ExtractionOut(
            extraction_id=extraction_id,
            doc_id=doc_id,
            schema_name=str(header["schema_name"]),
            schema_version=str(header["schema_version"]),
            extractor_version=str(header["extractor_version"]),
            prompt_version=str(header["prompt_version"]),
            model_name=str(header["model_name"]),
            status=str(header["status"]),
            document_hash=str(header["document_hash"]),
            fingerprint=str(header["fingerprint"]),
            created_at=str(header["created_at"]),
            fields=[_field_out(row) for row in service.store.fields(extraction_id)],
            issues=service.store.issues(extraction_id),
        )

    # -- review -------------------------------------------------------------- #

    @app.get("/queue", response_model=QueueOut)
    def queue(schema: str | None = None, principal: Principal = Depends(guard)) -> QueueOut:
        principal.require("rag:read")
        items = service.review_queue(schema)
        return QueueOut(count=len(items), items=[_field_out(row) for row in items])

    @app.post("/decide")
    def decide(body: DecideRequest, principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("review:write")
        try:
            return service.decide(
                doc_id=body.doc_id,
                field_name=body.field_name,
                decision=body.decision,
                reviewer=body.reviewer,
                new_value=body.new_value,
                note=body.note,
            )
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/review", response_class=HTMLResponse)
    def review_queue_page(principal: Principal = Depends(guard)) -> HTMLResponse:
        principal.require("review:write")
        return HTMLResponse(queue_page(service.review_queue(), service.store.counts()))

    @app.get("/review/{doc_id}/{field_name}", response_class=HTMLResponse)
    def review_field_page(doc_id: str, field_name: str, principal: Principal = Depends(guard)) -> HTMLResponse:
        """One flagged field, beside the highlighted source location.

        The page that makes human review fast enough to actually happen: the
        value, why it was flagged, the quoted sentence, and the page image with
        the exact rectangle boxed.
        """
        principal.require("review:write")
        row = next(
            (item for item in service.review_queue() if item["doc_id"] == doc_id and item["name"] == field_name),
            None,
        )
        if row is None:
            return HTMLResponse(error_page(f"{doc_id}.{field_name} is not in the review queue."), status_code=404)
        extraction_id = str(row["extraction_id"])
        issues = [
            issue
            for issue in service.store.issues(extraction_id)
            if field_name in json.loads(str(issue.get("fields") or "[]"))
        ]
        service.audit.append("review_page_viewed", actor=principal.subject, doc_id=doc_id, field=field_name)
        return HTMLResponse(
            review_page(row, issues, image_url=f"/render/{doc_id}/{field_name}", reviewer=principal.subject)
        )

    @app.post("/review/decide", response_class=HTMLResponse)
    def review_decide_form(
        doc_id: str = Form(...),
        field_name: str = Form(...),
        decision: str = Form(...),
        reviewer: str = Form(...),
        new_value: str = Form(default=""),
        note: str = Form(default=""),
        principal: Principal = Depends(guard),
    ) -> HTMLResponse:
        """A plain form POST. No JavaScript, no build step, no version skew."""
        principal.require("review:write")
        try:
            body = DecideRequest(
                doc_id=doc_id,
                field_name=field_name,
                decision=decision,
                reviewer=reviewer,
                new_value=new_value,
                note=note,
            )
            service.decide(
                doc_id=body.doc_id,
                field_name=body.field_name,
                decision=body.decision,
                reviewer=body.reviewer,
                new_value=body.new_value,
                note=body.note,
            )
        except ValueError as exc:
            return HTMLResponse(error_page(str(exc)), status_code=400)
        return HTMLResponse(decided_page(doc_id, field_name, decision, reviewer))

    @app.get("/render/{doc_id}/{field_name}")
    def render(doc_id: str, field_name: str, principal: Principal = Depends(guard)) -> Response:
        """The page image with the field's anchor highlighted."""
        principal.require("review:write")
        schema = schema_for(doc_id)
        extraction_id = service.store.latest_extraction_id(doc_id, schema)
        if not extraction_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"no extraction for {doc_id}")
        row = next((item for item in service.store.fields(extraction_id) if item["name"] == field_name), None)
        anchor = Store.anchor_from_row(row) if row else None
        if anchor is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="this field has no anchor to render")
        document = service.documents.get(doc_id)
        if document is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"{doc_id} is not loaded")
        image = render_anchor(anchor, document.path, service.settings)
        return Response(content=Path(image).read_bytes(), media_type="image/png")

    # -- audit ----------------------------------------------------------------- #

    @app.get("/audit/verify", response_model=AuditVerifyResponse)
    def audit_verify(principal: Principal = Depends(guard)) -> AuditVerifyResponse:
        principal.require("audit:read")
        problems = service.audit.verify()
        return AuditVerifyResponse(
            chain="intact" if not problems else "broken",
            problems=problems,
            entries=sum(1 for _ in service.audit.entries()),
        )

    @app.get("/audit/export", response_class=PlainTextResponse)
    def audit_export(
        since: str | None = None,
        doc_id: str | None = None,
        redact: bool = True,
        principal: Principal = Depends(guard),
    ) -> PlainTextResponse:
        """The audit trail as JSONL, redacted by default.

        Redacted by default because this is the document most likely to leave the
        building, and it quotes source text. `redact=false` is a deliberate act
        and is itself recorded in the log.
        """
        principal.require("audit:read")
        from docint.redact import redact_text  # noqa: PLC0415

        service.audit.append(
            "audit_exported", actor=principal.subject, since=since or "", doc_id=doc_id or "", redacted=redact
        )
        lines = []
        for entry in service.audit.entries(since=since, doc_id=doc_id):
            payload = dict(entry)
            if redact:
                for key in ("quote", "old_value", "new_value", "note", "question"):
                    if isinstance(payload.get(key), str):
                        payload[key] = redact_text(payload[key], service.settings)[0]
            lines.append(json.dumps(payload, sort_keys=True))
        return PlainTextResponse("\n".join(lines), media_type="application/x-ndjson")

    # -- operations ------------------------------------------------------------- #

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        problems = service.health()
        if problems:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="ok" if not problems else "degraded", env=service.settings.env, problems=problems)

    @app.get("/status")
    def status_endpoint(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("rag:read")
        return service.status()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> Response:
        return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4")

    @app.middleware("http")
    async def rate_limit_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        remaining = getattr(request.state, "rate_remaining", None)
        if remaining is not None:
            response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response

    return app
