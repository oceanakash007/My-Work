"""The HTTP surface: query, stream, ingest, observe.

The design decision visible here is that **the write path and the read path are
different trust boundaries with different authentication**. `/ask` takes a
bearer token from a user. `/webhook` takes an HMAC signature from a publisher
over the exact bytes it sent. Using one mechanism for both would mean a leaked
query token grants write access to the search index — and a write to a live
index is not a nuisance, it is a source of confidently wrong, freshly-timestamped
answers.

The streaming endpoint sends a `meta` frame **before** the first token. A cited
answer whose citations arrive last cannot be read while it streams, which is
most of the reason to stream it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from liverag.api.auth import Guard, Principal
from liverag.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    FreshnessRow,
    HealthResponse,
    PassageView,
    SourceView,
    WebhookEvent,
    WebhookResponse,
)
from liverag.dashboard import render
from liverag.ingest.sources.webhook import (
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    WebhookError,
    to_document,
    verify,
)
from liverag.logging_setup import configure_logging, get_logger
from liverag.models import now
from liverag.service import LiveService
from liverag.settings import Settings, get_settings
from liverag.telemetry import WEBHOOK_EVENTS, configure_tracing, metrics_payload

log = get_logger(__name__)


def create_app(settings: Settings | None = None, service: LiveService | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    guard = Guard(settings)
    prebuilt = service

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = prebuilt or LiveService.build(settings)
        for warning in settings.insecure_defaults():
            log.warning("insecure_default", detail=warning)
        yield

    app = FastAPI(
        title="liverag",
        version="0.1.0",
        description="Real-time RAG: event-driven incremental indexing, time-decayed ranking, staleness-aware caching.",
        lifespan=lifespan,
        responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )

    def live(request: Request) -> LiveService:
        svc: LiveService | None = getattr(request.app.state, "service", None)
        if svc is None:  # pragma: no cover - only before startup completes
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="not ready")
        return svc

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
        del request
        code = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited"}.get(
            exc.status_code, "error"
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=str(exc.detail), code=code).model_dump(),
            headers=exc.headers,
        )

    # -- query ------------------------------------------------------------------ #

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request, principal: Principal = Depends(guard)) -> AskResponse:
        principal.require("live:ask")
        svc = live(request)
        answer = svc.ask(body.question, use_cache=body.use_cache)
        passages = None
        if body.include_passages:
            passages = [PassageView.of(p) for p in svc.retrieve(body.question)]
        log.info(
            "ask",
            subject=principal.subject,
            cached=answer.from_cache,
            degraded=answer.degraded,
            contradictions=len(answer.contradictions),
            evidence_age=answer.evidence_age_seconds,
        )
        return AskResponse(answer=answer, passages=passages)

    @app.get("/ask/stream")
    async def ask_stream(
        request: Request,
        q: str,
        use_cache: bool = True,
        principal: Principal = Depends(guard),
    ) -> EventSourceResponse:
        """Server-sent events: `meta`, then `token`s, then `done`.

        The generator is synchronous, so it runs in a worker thread and its
        frames are handed across a queue. Iterating a blocking generator
        directly inside the event loop would stall every other request for the
        duration of the answer — which on a system whose selling point is
        low latency is the one thing that must not happen.
        """
        principal.require("live:ask")
        svc = live(request)

        async def frames() -> AsyncIterator[dict[str, str]]:
            queue: asyncio.Queue[dict[str, str] | None] = asyncio.Queue(maxsize=64)
            loop = asyncio.get_running_loop()

            def produce() -> None:
                try:
                    stream: Iterator[tuple[str, str]] = svc.stream(q, use_cache=use_cache)
                    for event, data in stream:
                        asyncio.run_coroutine_threadsafe(queue.put({"event": event, "data": data}), loop).result()
                except Exception as exc:
                    log.warning("stream_failed", error=str(exc)[:200])
                    asyncio.run_coroutine_threadsafe(
                        queue.put({"event": "error", "data": json.dumps({"detail": "generation failed"})}), loop
                    ).result()
                finally:
                    asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()

            task = loop.run_in_executor(None, produce)
            try:
                while True:
                    frame = await queue.get()
                    if frame is None:
                        break
                    yield frame
            finally:
                await task

        return EventSourceResponse(frames())

    # -- ingest ------------------------------------------------------------------- #

    @app.post("/webhook", response_model=WebhookResponse, status_code=status.HTTP_202_ACCEPTED)
    async def webhook(request: Request) -> WebhookResponse:
        """Accept pushed events. Signed, size-limited, and queued — not indexed.

        202 rather than 200, and it is not pedantry: the caller is being told
        "durably queued", which is what actually happened. Returning 200 would
        imply the content is queryable, and a publisher that retries on
        anything but success would then never retry a document that failed to
        index.
        """
        svc = live(request)
        raw = await request.body()
        if len(raw) > svc.settings.ingest.webhook_max_body_bytes:
            WEBHOOK_EVENTS.labels(outcome="too_large").inc()
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, detail="body too large")
        try:
            verify(
                svc.settings.auth.webhook_secret,
                request.headers.get(TIMESTAMP_HEADER, ""),
                raw,
                request.headers.get(SIGNATURE_HEADER, ""),
                svc.settings.auth.webhook_max_skew_seconds,
            )
        except WebhookError as exc:
            WEBHOOK_EVENTS.labels(outcome="rejected").inc()
            log.warning("webhook_rejected", reason=str(exc))
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="invalid signature") from exc

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            WEBHOOK_EVENTS.labels(outcome="malformed").inc()
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="malformed JSON") from exc

        items = payload if isinstance(payload, list) else [payload]
        message_ids: list[str] = []
        for item in items:
            try:
                event = WebhookEvent.model_validate(item)
                document = to_document(event.model_dump(exclude_none=True))
            except (ValueError, WebhookError) as exc:
                WEBHOOK_EVENTS.labels(outcome="malformed").inc()
                raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)[:200]) from exc
            message_ids.append(svc.publish(document))
        WEBHOOK_EVENTS.labels(outcome="accepted").inc(len(message_ids))
        return WebhookResponse(accepted=len(message_ids), message_ids=message_ids, queued_at=now())

    # -- observe -------------------------------------------------------------------- #

    @app.get("/healthz", response_model=HealthResponse)
    def healthz(request: Request) -> HealthResponse:
        health = live(request).health()
        return HealthResponse(
            status="degraded" if (health.insecure or health.degraded) else "ok",
            ready=health.ready,
            chunks=health.chunks,
            documents=health.documents,
            store=health.store,
            bus=health.bus,
            generator=health.generator,
            queue_depth=health.queue_depth,
            pending=health.pending,
            dead_letters=health.dead_letters,
            sources=[
                SourceView(
                    name=s.name,
                    kind=s.kind,
                    health=s.health,
                    seconds_since_success=None if s.age_seconds() is None else round(s.age_seconds() or 0.0, 2),
                    consecutive_failures=s.consecutive_failures,
                    items_ingested=s.items_ingested,
                    last_error=s.last_error,
                )
                for s in health.sources
            ],
            cache=health.cache,
            warnings=health.insecure,
        )

    @app.get("/readyz")
    def readyz(request: Request) -> Response:
        ready = live(request).health().ready
        return Response(status_code=200 if ready else 503, content="ready" if ready else "not ready")

    @app.get("/freshness", response_model=list[FreshnessRow])
    def freshness(request: Request) -> list[FreshnessRow]:
        return [
            FreshnessRow(kind=kind, half_life_hours=half_life, half_weight_after=half, tenth_weight_after=tenth)
            for kind, half_life, half, tenth in live(request).policy.describe()
        ]

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        svc = live(request)
        return HTMLResponse(render(svc.health(), svc.policy))

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4; charset=utf-8")

    return app
