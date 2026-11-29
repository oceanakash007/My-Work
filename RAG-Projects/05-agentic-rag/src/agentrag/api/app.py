"""The HTTP surface.

Five routes and no more: ask, fetch a trace, list the tools, health, metrics.

The one piece of judgement in here is what happens to a request's budget. A
client may ask the agent to do *less* work than the deployment allows — a
latency-sensitive caller capping the run at eight seconds is legitimate — but
never more. Every override is clamped to the configured ceiling, so the budget
remains a property of the deployment rather than of whoever is calling it.
That is also why the injection screen lists phrasings aimed at the limits: the
limits are not negotiable through any surface, prose included.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from agentrag.api.auth import Guard, Principal
from agentrag.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    HealthResponse,
    ToolInfo,
    TraceResponse,
)
from agentrag.graph.budget import Budget
from agentrag.logging_setup import configure_logging, get_logger
from agentrag.models import Trace
from agentrag.service import AgentService
from agentrag.settings import Settings, get_settings
from agentrag.telemetry import configure_tracing, metrics_payload

log = get_logger(__name__)

TRACE_ID = re.compile(r"^[0-9a-f]{6,64}$")


def _budget_for(request: AskRequest, settings: Settings) -> Budget | None:
    """A per-request budget, clamped downward only."""
    overrides: dict[str, Any] = {}
    if request.max_steps is not None:
        overrides["max_steps"] = min(request.max_steps, settings.budget.max_steps)
    if request.max_retrievals is not None:
        overrides["max_retrievals"] = min(request.max_retrievals, settings.budget.max_retrievals)
    if request.max_seconds is not None:
        overrides["max_seconds"] = min(request.max_seconds, settings.budget.max_seconds)
    if not overrides:
        return None
    return Budget(settings.budget.model_copy(update=overrides), settings.llm)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    guard = Guard(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Built once at startup rather than per request: the index and the
        # embedder are the expensive parts and neither is request-scoped.
        app.state.service = AgentService.build(settings)
        for warning in settings.insecure_defaults():
            log.warning("insecure_default", detail=warning)
        yield

    app = FastAPI(
        title="agentrag",
        version="0.1.0",
        description="Agentic RAG: Self-RAG reflection and Corrective RAG as a bounded state machine.",
        lifespan=lifespan,
        responses={
            401: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )

    def service(request: Request) -> AgentService:
        svc: AgentService | None = getattr(request.app.state, "service", None)
        if svc is None:  # pragma: no cover - only before startup completes
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="not ready")
        return svc

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
        del request
        code = {401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited"}.get(
            exc.status_code, "error"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=str(exc.detail), code=code).model_dump(),
            headers=exc.headers,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        body: AskRequest,
        request: Request,
        principal: Principal = Depends(guard),
    ) -> AskResponse:
        principal.require("agent:ask")
        svc = service(request)
        answer, trace = svc.ask(body.question, _budget_for(body, settings))
        log.info(
            "ask",
            subject=principal.subject,
            trace_id=trace.trace_id,
            stop=answer.stop_reason.value,
            steps=answer.usage.steps,
            retrievals=answer.usage.retrievals,
            abstained=answer.abstained,
        )
        include = body.include_trace and (not principal.authenticated or "agent:trace" in principal.scopes)
        return AskResponse(answer=answer, trace_id=trace.trace_id, trace=trace if include else None)

    @app.get("/trace/{trace_id}", response_model=TraceResponse)
    def read_trace(
        trace_id: str,
        request: Request,
        principal: Principal = Depends(guard),
    ) -> TraceResponse:
        principal.require("agent:trace")
        svc = service(request)
        # Validated against a pattern rather than sanitised: the id is used to
        # build a filesystem path, and "sanitising" a path fragment is how
        # traversal bugs are written.
        if not TRACE_ID.match(trace_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such trace")
        path = svc.settings.resolved_path(svc.settings.observability.trace_dir) / f"{trace_id}.json"
        if not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such trace")
        trace = Trace.model_validate(json.loads(path.read_text(encoding="utf-8")))
        return TraceResponse(trace=trace, rendered=trace.render())

    @app.get("/tools", response_model=list[ToolInfo])
    def tools(request: Request, principal: Principal = Depends(guard)) -> list[ToolInfo]:
        del principal
        return [
            ToolInfo(
                name=spec.name,
                description=spec.description,
                arguments=dict(spec.arguments),
                required=list(spec.required),
                external=spec.external,
            )
            for spec in service(request).tools.specs()
        ]

    @app.get("/healthz", response_model=HealthResponse)
    def healthz(request: Request) -> HealthResponse:
        health = service(request).health()
        return HealthResponse(
            status="degraded" if health.insecure else "ok",
            ready=health.ready,
            chunks=health.chunks,
            documents=health.documents,
            tools=health.tools,
            reflector=health.reflector,
            generator=health.generator,
            warnings=health.insecure,
            budget=settings.budget.model_dump(),
        )

    @app.get("/readyz")
    def readyz(request: Request) -> Response:
        ready = service(request).health().ready
        return Response(status_code=200 if ready else 503, content="ready" if ready else "not ready")

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4; charset=utf-8")

    return app
