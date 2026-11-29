"""FastAPI service: /ingest, /query (SSE), /health, /metrics."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from ragscratch.index.store import IndexFingerprintMismatch
from ragscratch.logging_setup import configure_logging, get_logger, set_request_id
from ragscratch.models import (
    Answer,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
)
from ragscratch.security import SlidingWindowRateLimiter, constant_time_equals, screen_query
from ragscratch.service import RagService
from ragscratch.settings import Settings, get_settings
from ragscratch.telemetry import QUERY_COUNT, configure_tracing, metrics_payload

log = get_logger(__name__)

_state: dict[str, object] = {}
_bearer = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.otel_exporter,
        settings.observability.otel_endpoint,
    )
    try:
        service = RagService(settings)
    except IndexFingerprintMismatch as exc:
        # Fail fast and loudly. Serving an index built by a different embedding
        # model is worse than not starting.
        log.error("index_incompatible", error=str(exc))
        raise

    _state["service"] = service
    _state["settings"] = settings
    _state["limiter"] = SlidingWindowRateLimiter(settings.security.rate_limit_per_minute)
    try:
        yield
    finally:
        service.close()
        _state.clear()


app = FastAPI(
    title="RAG From Scratch",
    version="1.0.0",
    description=(
        "A production-grade Retrieval-Augmented Generation service built without "
        "orchestration frameworks. Hybrid BM25 + dense retrieval, Reciprocal Rank "
        "Fusion, MMR diversification and cross-encoder reranking."
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #


def get_service() -> RagService:
    service = _state.get("service")
    if service is None:  # pragma: no cover - only reachable outside lifespan
        raise HTTPException(status_code=503, detail="service not ready")
    return service  # type: ignore[return-value]


def get_app_settings() -> Settings:
    return _state.get("settings") or get_settings()  # type: ignore[return-value]


def get_limiter() -> SlidingWindowRateLimiter:
    """Resolved as a dependency rather than read from module state, so tests
    (and any future multi-tenant limiter) can substitute one without patching
    globals."""
    limiter = _state.get("limiter")
    if limiter is None:  # pragma: no cover - only outside lifespan
        raise HTTPException(status_code=503, detail="service not ready")
    return limiter  # type: ignore[return-value]


async def authorise(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_app_settings),
    limiter: SlidingWindowRateLimiter = Depends(get_limiter),
) -> str:
    """Bearer-token auth + per-caller rate limiting.

    The limiter key is the API key when one is presented, falling back to the
    client IP. Keying on the token matters: without it, everyone behind one
    corporate NAT shares a bucket.
    """
    principal = request.client.host if request.client else "anonymous"

    if settings.security.require_auth:
        expected = (
            settings.security.api_key.get_secret_value() if settings.security.api_key else None
        )
        if not expected:
            raise HTTPException(
                status_code=500, detail="auth required but RAG_SECURITY__API_KEY is unset"
            )
        if credentials is None or not constant_time_equals(credentials.credentials, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        principal = f"key:{credentials.credentials[:8]}"
    elif credentials is not None:
        principal = f"key:{credentials.credentials[:8]}"

    allowed, remaining, retry_after = limiter.check(principal)
    if not allowed:
        QUERY_COUNT.labels(outcome="rate_limited").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    request.state.rate_remaining = remaining
    return principal


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Bind a request id for the whole request and echo it back.

    Every log line and every span emitted while handling this request carries
    the same id, which is what makes the OPERATIONS runbook's "grep for the
    request id and read the pipeline top to bottom" workflow possible.
    """
    rid = set_request_id(request.headers.get("x-request-id"))
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    return response


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(service: RagService = Depends(get_service)) -> HealthResponse:
    ok, detail = service.health()
    return HealthResponse(
        status="ok" if ok else "degraded",
        version=service.settings.version,
        index_ready=service.store.count() > 0,
        chunks=service.store.count(),
        embedding_model=service.embedder.fingerprint,
        llm_model=f"{service.llm.name}:{service.llm.model}",
        detail=detail,
    )


@app.get("/metrics", tags=["ops"])
def metrics() -> Response:
    return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4")


@app.post("/ingest", response_model=IngestResponse, tags=["ingest"])
def ingest(
    body: IngestRequest,
    service: RagService = Depends(get_service),
    _principal: str = Depends(authorise),
) -> IngestResponse:
    if body.strategy is not None and body.strategy != service.settings.chunking.strategy:
        raise HTTPException(
            status_code=409,
            detail=(
                f"the index was built with chunking strategy "
                f"'{service.settings.chunking.strategy.value}'. Changing strategy per-request "
                "would mix incompatible chunkings in one index; change the config and re-index."
            ),
        )
    try:
        return service.ingest_path(body.path, force=body.force)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/query", tags=["query"])
def query(
    body: QueryRequest,
    request: Request,
    service: RagService = Depends(get_service),
    settings: Settings = Depends(get_app_settings),
    _principal: str = Depends(authorise),
) -> Response:
    screening = screen_query(body.query, max_chars=settings.security.max_query_chars)
    if screening.blocked and settings.security.block_on_injection:
        QUERY_COUNT.labels(outcome="blocked").inc()
        raise HTTPException(
            status_code=400, detail={"error": "query rejected", "reasons": screening.reasons}
        )

    clean_query = screening.sanitised

    if not body.stream:
        answer = service.generator.answer(clean_query, top_k=body.top_k, mode=body.mode)
        return JSONResponse(content=json.loads(answer.model_dump_json()))

    streamed = service.generator.answer_stream(clean_query, top_k=body.top_k, mode=body.mode)

    def _sse() -> Iterator[str]:
        # Emit the citations up front so a UI can render the sources while the
        # answer is still streaming.
        citations = streamed._state.get("citations", [])
        yield _event("citations", [json.loads(c.model_dump_json()) for c in citations])
        try:
            for delta in streamed.deltas:
                yield _event("token", {"text": delta})
        except Exception as exc:
            log.error("stream_failed", error=str(exc))
            yield _event("error", {"message": "generation failed"})
            return
        answer: Answer = streamed.final()
        yield _event("done", json.loads(answer.model_dump_json()))

    return StreamingResponse(
        _sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Nginx buffers SSE by default, which makes streaming look broken.
            "X-Accel-Buffering": "no",
        },
    )


def _event(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/explain", tags=["query"])
def explain(
    q: str,
    chunk_id: str,
    service: RagService = Depends(get_service),
    _principal: str = Depends(authorise),
) -> dict[str, object]:
    return service.retriever.explain(q, chunk_id)


@app.get("/documents", tags=["ingest"])
def list_documents(
    service: RagService = Depends(get_service),
    _principal: str = Depends(authorise),
) -> list[dict[str, object]]:
    return service.list_documents()


@app.delete("/documents/{doc_id:path}", tags=["ingest"])
def delete_document(
    doc_id: str,
    service: RagService = Depends(get_service),
    _principal: str = Depends(authorise),
) -> dict[str, object]:
    removed = service.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"no indexed document '{doc_id}'")
    return {"doc_id": doc_id, "chunks_removed": removed}


@app.exception_handler(IndexFingerprintMismatch)
async def _fingerprint_handler(_request: Request, exc: IndexFingerprintMismatch) -> JSONResponse:
    return JSONResponse(
        status_code=503, content={"error": "index incompatible", "detail": str(exc)}
    )


# --------------------------------------------------------------------------- #
# Static Web Interface Mount
# --------------------------------------------------------------------------- #
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_DIR.mkdir(parents=True, exist_ok=True)

if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return FileResponse(Path(__file__).resolve())  # fallback
