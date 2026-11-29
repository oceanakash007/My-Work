"""The HTTP surface.

`POST /ask` is the whole product; the rest exists because operating this system
means being able to see inside it.

`GET /explain` is the one worth pointing at. When a figure comes back for a
question it should not have, the first thing anyone needs to know is *which
signal put it there* — its caption sharing a word, or its pixels matching. That
distinction is two different bugs with two different fixes, and without an
endpoint that reports it, the investigation starts with guesswork.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse

from multirag.api.auth import Guard, Principal
from multirag.api.schemas import (
    AnswerResponse,
    AskRequest,
    CitationOut,
    DegradationOut,
    HealthResponse,
    RetrievedOut,
    SearchRequest,
)
from multirag.logging_setup import get_logger
from multirag.models import Answer
from multirag.service import MultimodalService
from multirag.telemetry import metrics_payload

log = get_logger(__name__)


def _response(answer: Answer) -> AnswerResponse:
    return AnswerResponse(
        question=answer.question,
        answer=answer.text,
        visual=answer.visual,
        modalities=answer.modalities,
        citations=[
            CitationOut(
                marker=citation.marker,
                modality=citation.modality,
                doc_id=citation.doc_id,
                page=citation.page,
                label=citation.label,
            )
            for citation in answer.citations
        ],
        retrieved=[
            RetrievedOut(
                rank=item.rank,
                modality=item.chunk.modality,
                label=item.chunk.label or item.chunk.citation,
                page=item.chunk.page,
                doc_id=item.chunk.doc_id,
                matched_on=item.matched_on,
                text_score=item.text_score,
                image_score=item.image_score,
                rerank_score=item.rerank_score,
            )
            for item in answer.retrieved
        ],
        images=answer.images,
        degradations=[
            DegradationOut(stage=item.stage, reason=item.reason, fell_back_to=item.fell_back_to)
            for item in answer.degradations
        ],
        generator=answer.generator,
        seconds=answer.seconds,
    )


def create_app(service: MultimodalService | None = None, env: str | None = None) -> FastAPI:
    service = service or MultimodalService.build(env)
    guard = Guard(service.settings)
    app = FastAPI(
        title="multirag",
        version="0.1.0",
        summary="Multimodal RAG: layout-aware ingestion, joint text-image retrieval, visually grounded answers.",
    )
    app.state.service = service

    @app.post("/ask", response_model=AnswerResponse)
    def ask(body: AskRequest, principal: Principal = Depends(guard)) -> AnswerResponse:
        principal.require("rag:read")
        return _response(service.answer(body.question))

    @app.post("/search")
    def search(body: SearchRequest, principal: Principal = Depends(guard)) -> dict[str, Any]:
        """Retrieval without generation — the cheap way to debug a bad answer."""
        principal.require("rag:read")
        results = service.search(body.question, body.top_k)
        return {
            "question": body.question,
            "results": [
                {
                    "rank": item.rank,
                    "modality": item.chunk.modality.value,
                    "label": item.chunk.label or item.chunk.citation,
                    "page": item.chunk.page,
                    "doc_id": item.chunk.doc_id,
                    "matched_on": item.matched_on,
                    "text_score": item.text_score,
                    "image_score": item.image_score,
                    "rerank_score": item.rerank_score,
                    "preview": item.chunk.text[:200],
                }
                for item in results
            ],
        }

    @app.get("/explain")
    def explain(question: str, figure_id: str = "", principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("rag:read")
        return service.explain(question, figure_id)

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

    @app.get("/images/{name}")
    def image(name: str, principal: Principal = Depends(guard)) -> Response:
        """Serve a figure crop, for `generation.inline_images=url`.

        The name is resolved inside the cache directory and the result is
        checked to be under it — a path parameter that reaches the filesystem
        is a directory-traversal bug waiting to happen.
        """
        principal.require("rag:read")

        root = service.settings.resolved_path(service.settings.ingest.cache_dir).resolve()
        candidate = (root / name).resolve()
        if not candidate.is_file() or root not in candidate.parents:
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail="no such image")
        return Response(content=candidate.read_bytes(), media_type="image/png")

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
