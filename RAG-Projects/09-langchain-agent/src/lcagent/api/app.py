"""The HTTP surface, and the cancellation story.

`POST /ask` is the product. `GET /stream` is the interesting one.

**Cancellation.** A streamed answer that keeps generating after the client has
gone is the most expensive bug in this whole design: it costs real money, it
costs it silently, and every load test looks fine because load tests do not
hang up. Three things have to be true, and all three are easy to get wrong:

1. The endpoint must not materialise the answer before streaming it. An
   `async def` that builds the whole response and then wraps it in a streaming
   response is a streaming response in name only — the work is already done and
   paid for before the first byte leaves.
2. Something must actually *notice* the disconnect. `Request.is_disconnected()`
   is the only portable way, and it has to be polled between chunks; nothing
   raises on its own while the generator is busy awaiting the model.
3. The underlying async generator must be **closed**, not merely abandoned.
   Dropping the reference and waiting for the garbage collector means the graph
   keeps running to completion. `AgentService.astream_answer` closes the graph
   stream in its `finally`; this endpoint's job is to stop consuming so that
   `finally` runs.

`tests/integration/test_streaming_cancellation.py` asserts the outcome rather
than the mechanism: it disconnects mid-stream and checks that the server-side
counter stopped advancing.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse, StreamingResponse

from lcagent.agent.state import Turn
from lcagent.api.auth import Guard, Principal
from lcagent.api.schemas import AskRequest, HealthResponse, HistoryOut, PruneResponse, TurnOut
from lcagent.logging_setup import get_logger
from lcagent.service import AgentService
from lcagent.telemetry import STREAMS_CANCELLED, metrics_payload

log = get_logger(__name__)

# How often the stream checks whether the client is still there. Small enough
# that a disconnect stops the work within a chunk, large enough not to spin.
DISCONNECT_POLL_SECONDS = 0.05


def _out(turn: Turn) -> TurnOut:
    return TurnOut(**turn.model_dump())


def create_app(service: AgentService | None = None, env: str | None = None) -> FastAPI:
    service = service or AgentService.build(env)
    guard = Guard(service.settings)
    app = FastAPI(
        title="lcagent",
        version="0.1.0",
        summary="A LangGraph RAG agent: hybrid retrieval, corrective control flow, checkpointed memory.",
    )
    app.state.service = service

    @app.post("/ask", response_model=TurnOut)
    def ask(body: AskRequest, principal: Principal = Depends(guard)) -> TurnOut:
        principal.require("rag:read")
        return _out(service.ask(body.question, body.thread_id))

    @app.get("/stream")
    async def stream(
        request: Request,
        question: str,
        thread_id: str | None = None,
        principal: Principal = Depends(guard),
    ) -> StreamingResponse:
        """Server-sent events: one per graph node, then the answer.

        Node events rather than raw tokens because they are what a caller can
        use — "retrieving", "grading documents", "rewriting the query" is a
        progress indicator that says something true about a graph that may loop.
        """
        principal.require("rag:read")
        body = AskRequest(question=question, thread_id=thread_id)

        async def events() -> AsyncIterator[bytes]:
            # Typed as the concrete async generator, not AsyncIterator: `aclose`
            # is the whole point of holding the reference.
            agen: AsyncGenerator[dict[str, Any], None] = service.astream_answer(body.question, body.thread_id)
            try:
                async for event in agen:
                    if await request.is_disconnected():
                        # Stop consuming. Closing the generator runs its
                        # `finally`, which closes the graph stream underneath.
                        STREAMS_CANCELLED.inc()
                        log.info("client_disconnected", question=body.question[:80])
                        break
                    yield f"event: {event['event']}\ndata: {json.dumps(event)}\n\n".encode()
                    # Yield to the loop so `is_disconnected()` can observe a
                    # close that happened while the previous chunk was in
                    # flight.
                    await asyncio.sleep(0)
                else:
                    yield b"event: done\ndata: {}\n\n"
            finally:
                await agen.aclose()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # Without this, a buffering reverse proxy holds the whole
                # response and the stream arrives as one block at the end --
                # which also means the disconnect is never seen.
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/history/{thread_id}", response_model=HistoryOut)
    def history(thread_id: str, principal: Principal = Depends(guard)) -> HistoryOut:
        """What this thread has said, read back from the checkpointer.

        The endpoint that makes multi-turn memory inspectable rather than
        merely claimed.
        """
        principal.require("rag:read")
        AskRequest(question="read history", thread_id=thread_id)  # reuses the id validation
        return HistoryOut(thread_id=thread_id, messages=service.history(thread_id))

    @app.post("/admin/prune", response_model=PruneResponse)
    def prune_checkpoints(
        dry_run: bool = True,
        ttl_hours: int | None = None,
        principal: Principal = Depends(guard),
    ) -> PruneResponse:
        """Checkpoint retention, on demand.

        Behind a distinct scope: this deletes conversations, and a token that
        can read answers should not be able to do that.
        """
        principal.require("admin:write")
        from lcagent.memory import prune  # noqa: PLC0415

        report = prune(service.settings, dry_run=dry_run, ttl_hours=ttl_hours)
        return PruneResponse.model_validate(report.dump())

    @app.get("/graph", response_class=PlainTextResponse)
    def graph(principal: Principal = Depends(guard)) -> str:
        """The compiled graph as Mermaid — what is actually running."""
        principal.require("rag:read")
        return service.mermaid()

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

    @app.exception_handler(ValueError)
    async def value_error(request: Request, exc: ValueError) -> Response:  # noqa: ARG001  # pragma: no cover
        # FastAPI passes the request to every exception handler; this one does
        # not need it, and the signature is the framework's contract.
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    return app
