"""The HTTP service.

The service object is built once in the lifespan handler and stored on
``app.state``. Endpoints read it through a dependency, which is what makes
``dependency_overrides`` work in tests -- a module-level global would be
constructed at import time and could not be replaced.

Endpoints:
  GET  /health     readiness, collection statistics, insecure-default warnings
  GET  /metrics    Prometheus exposition
  GET  /stats      corpus breakdown by type, department, year
  POST /query      ask a question (filters, optional forced decomposition)
  POST /ingest     ingest a directory (idempotent; re-running is safe)
  POST /delete     delete documents and confirm the purge
"""

from __future__ import annotations

from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from docrag.api.auth import require_auth
from docrag.api.schemas import (
    ClaimView,
    DeleteRequest,
    DeleteResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceView,
    StatsResponse,
    SubAnswerView,
)
from docrag.logging_setup import configure_logging, get_logger
from docrag.models import SearchFilter
from docrag.rate_limit import SlidingWindowRateLimiter
from docrag.service import DocRagService
from docrag.settings import Settings, get_settings
from docrag.telemetry import configure_tracing, metrics_payload

log = get_logger(__name__)


def get_service(request: Request) -> DocRagService:
    service: DocRagService | None = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - lifespan always sets it
        raise HTTPException(status_code=503, detail="service is not ready")
    return service


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Only build if a test has not already injected a service; overwriting
        # an injected one means the tests silently run against the real store.
        if getattr(app.state, "service", None) is None:
            app.state.service = DocRagService.open(settings)
            log.info("service_opened", documents=app.state.service.health().documents)
        yield

    app = FastAPI(
        title="docrag",
        version="0.1.0",
        description="Multi-document RAG with parent-child retrieval, dedup and cross-document synthesis.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limiter = SlidingWindowRateLimiter(settings.auth.rate_limit_per_minute)

    @app.get("/health", response_model=HealthResponse)
    def health(service: Annotated[DocRagService, Depends(get_service)]) -> HealthResponse:
        report = service.health()
        return HealthResponse(
            ready=report.ready,
            live_collection=report.live,
            collections=report.collections,
            points=report.stats.points if report.stats else 0,
            documents=report.documents,
            duplicates=report.stats.duplicates if report.stats else 0,
            embedder=report.embedder,
            generator=report.generator,
            reranker=report.reranker,
            insecure_defaults=report.insecure,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=metrics_payload(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/stats", response_model=StatsResponse)
    def stats(
        service: Annotated[DocRagService, Depends(get_service)],
        _: Annotated[str, Depends(require_auth)],
    ) -> StatsResponse:
        collection = service.store.stats()
        metas = [entry.get("meta", {}) for entry in service.manifest.documents.values()]
        return StatsResponse(
            collection=collection.name,
            points=collection.points,
            duplicates=collection.duplicates,
            documents=len(service.manifest.documents),
            doc_types=dict(Counter(str(m.get("doc_type", "other")) for m in metas)),
            departments=dict(Counter(str(m.get("department", "")) for m in metas)),
            years=dict(Counter(str(m.get("year", 0)) for m in metas)),
            embedder=collection.embedder,
        )

    @app.post("/query", response_model=QueryResponse)
    def query(
        body: QueryRequest,
        service: Annotated[DocRagService, Depends(get_service)],
        _: Annotated[str, Depends(require_auth)],
    ) -> QueryResponse:
        flt = SearchFilter(**body.filter.model_dump())
        answer = service.answer(
            body.question, flt, decompose=body.decompose, max_per_document=body.max_per_document
        )
        sources: list[SourceView] = []
        if body.include_sources:
            for group in answer.groups:
                for hit in group.hits:
                    sources.append(
                        SourceView(
                            doc_id=hit.doc_id,
                            doc_title=hit.doc_title,
                            locator=hit.locator,
                            score=round(hit.score, 4),
                            is_duplicate=hit.child.is_duplicate,
                            excerpt=hit.child.text[:300],
                        )
                    )
        trace: dict[str, Any] = answer.trace.model_dump(mode="json")
        return QueryResponse(
            question=answer.question,
            answer=answer.answer,
            abstained=answer.abstained,
            degraded=answer.degraded,
            degraded_reason=answer.degraded_reason,
            latency_ms=answer.latency_ms,
            model=answer.model,
            strategy=answer.decomposition.strategy,
            decomposed=answer.decomposition.decomposed,
            population=answer.decomposition.population,
            capped=answer.decomposition.capped,
            cited_documents=answer.cited_documents,
            claims=[ClaimView(text=c.text, locators=c.locators, doc_ids=c.doc_ids) for c in answer.claims],
            sub_answers=[
                SubAnswerView(
                    question=s.question,
                    doc_ids=sorted({g.doc_id for g in s.groups}),
                    answer=s.answer,
                    abstained=s.abstained,
                    confidence=round(s.confidence, 3),
                )
                for s in answer.sub_answers
            ],
            sources=sources,
            trace=trace,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(
        body: IngestRequest,
        service: Annotated[DocRagService, Depends(get_service)],
        _: Annotated[str, Depends(require_auth)],
    ) -> IngestResponse:
        directory = Path(body.directory) if body.directory else None
        if directory is not None and not directory.is_dir():
            raise HTTPException(status_code=400, detail="directory not found")
        try:
            report = service.ingest_directory(directory)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            summary=report.summary,
            records=[r.model_dump(mode="json") for r in report.records],
            seconds=report.seconds,
        )

    @app.post("/delete", response_model=DeleteResponse)
    def delete(
        body: DeleteRequest,
        service: Annotated[DocRagService, Depends(get_service)],
        _: Annotated[str, Depends(require_auth)],
    ) -> DeleteResponse:
        report = service.delete(body.doc_ids)
        return DeleteResponse(
            summary=report.summary,
            purged={doc_id: service.pipeline.confirm_purged(doc_id) for doc_id in body.doc_ids},
        )

    return app
