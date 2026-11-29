"""Client disconnect must stop the work.

This is the test the Definition of Done asks for, and it is worth being precise
about what "stop" means, because the obvious version of this test passes
against a service that does not stop at all.

The dominant failure is **buffering**: an endpoint that computes the whole
answer and then streams the result is a streaming endpoint in name only. Every
token is paid for before the first byte leaves, so hanging up costs the client
nothing and the operator everything. It looks identical from the outside --
same content type, same event sequence -- and the last test in this file builds
exactly such an endpoint and shows that it keeps running.

Two mechanisms stop the real one, and they are layered deliberately:

* `graph.astream` is a **pull-based** async generator. Nothing advances unless
  something consumes it, so the moment the endpoint stops iterating, the graph
  stops. This is the property that does most of the work, and it is the reason
  the endpoint must not materialise first.
* Starlette cancels the response task when the client disconnects, and the
  explicit `is_disconnected()` poll stops the loop between chunks. Belt and
  braces: the poll bounds how long the last in-flight node can run, and the
  `finally: await agen.aclose()` guarantees the generator's own cleanup runs
  rather than waiting on the garbage collector.

The assertion is behavioural: count how many graph nodes have executed,
disconnect mid-stream, wait longer than the remaining run would have taken, and
require that the count has not moved.

`agent.node_delay_seconds` gives the test a window. Without it this graph
finishes in about twenty milliseconds and there is nothing to interrupt; with
it, each node takes long enough that a disconnect lands in the middle, which is
the situation a real deployment is in permanently because its nodes call a
model over a network.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from lcagent.api.app import create_app
from lcagent.service import AgentService
from lcagent.settings import build_settings
from lcagent.telemetry import NODE_SECONDS

pytestmark = pytest.mark.slow

NODE_DELAY = 0.25


def nodes_executed() -> int:
    """Total node executions recorded by the metric, across all nodes."""
    total = 0.0
    for metric in NODE_SECONDS.collect():
        for sample in metric.samples:
            if sample.name.endswith("_count"):
                total += sample.value
    return int(total)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def paced_service() -> AgentService:
    settings = build_settings("test")
    settings.agent.node_delay_seconds = NODE_DELAY
    settings.auth.require_auth = False
    settings.auth.rate_limit_per_minute = 1000
    return AgentService(settings)


@pytest.fixture(scope="module")
def server(paced_service: AgentService) -> Iterator[str]:
    app = create_app(paced_service)
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=2).status_code in {200, 503}:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:  # pragma: no cover
        pytest.fail("the server did not start")

    yield base
    running.should_exit = True
    thread.join(timeout=10)


def test_the_stream_delivers_the_nodes_then_the_answer(server: str) -> None:
    """The happy path first: a stream that is allowed to finish, finishes."""
    seen: list[str] = []
    with httpx.stream(
        "GET",
        f"{server}/stream",
        params={"question": "What is the Standard tier ingest rate per GB?"},
        timeout=120,
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("event: "):
                seen.append(line.removeprefix("event: ").strip())

    assert "node" in seen
    assert seen[-2:] == ["turn", "done"] or seen[-1] == "done"
    assert seen.count("answer") == 1


def test_disconnecting_stops_the_graph(server: str) -> None:
    """Hang up after the first event and require that the work stops."""
    before = nodes_executed()

    with httpx.stream(
        "GET",
        f"{server}/stream",
        # The refusal path: two rewrites, a web search, two generations -- more
        # than a dozen node executions, so there is a great deal left to stop.
        params={"question": "What is the current market price of Bitcoin in US dollars?"},
        timeout=120,
    ) as response:
        assert response.status_code == 200
        for _ in response.iter_lines():
            break  # read one line, then leave the context, which closes the socket

    # Let the server notice. The disconnect is observed between chunks, so the
    # node in flight finishes -- one more is expected and acceptable; a dozen
    # more is the bug.
    time.sleep(NODE_DELAY * 3)
    after_disconnect = nodes_executed()

    # Now wait for as long as the whole run would have taken, and require that
    # nothing further happened.
    time.sleep(NODE_DELAY * 8)
    settled = nodes_executed()

    assert settled == after_disconnect, (
        f"the graph kept running after the client disconnected: {settled - after_disconnect} further nodes"
    )
    full_run = 13  # what that question costs when allowed to finish
    assert settled - before < full_run, (
        f"{settled - before} nodes ran despite the disconnect; the stream was not cancelled"
    )


def test_the_service_generator_closes_its_graph_stream(paced_service: AgentService) -> None:
    """The same property, one layer down, without HTTP in the way.

    `aclose()` on the service's async generator must close the LangGraph stream
    underneath it. If it merely dropped the reference, the graph would keep
    running until the garbage collector got round to it -- which on a hosted
    model means paying for tokens nobody will read.
    """

    async def run() -> tuple[int, int]:
        stream = paced_service.astream_answer("What is the current market price of Bitcoin in US dollars?")
        first = await anext(stream)
        assert first["event"] == "node"
        stopped_at = nodes_executed()
        await stream.aclose()
        await asyncio.sleep(NODE_DELAY * 6)
        return stopped_at, nodes_executed()

    stopped_at, settled = asyncio.run(run())
    assert settled - stopped_at <= 1, f"{settled - stopped_at} nodes ran after aclose()"


def test_a_completed_stream_is_not_counted_as_cancelled(server: str) -> None:
    """The metric has to mean something, so it must not fire on success."""
    from lcagent.telemetry import STREAMS_CANCELLED

    def cancelled_total() -> float:
        return sum(
            sample.value
            for metric in STREAMS_CANCELLED.collect()
            for sample in metric.samples
            if sample.name.endswith("_total")
        )

    before = cancelled_total()
    with httpx.stream(
        "GET",
        f"{server}/stream",
        params={"question": "What is the write API rate limit per minute per key?"},
        timeout=120,
    ) as response:
        for _ in response.iter_lines():
            pass
    assert cancelled_total() == before


def test_a_buffering_endpoint_would_fail_this_test(paced_service: AgentService) -> None:
    """Testing the test: build the wrong thing and watch it keep running.

    This is the endpoint everybody writes first -- compute the answer, then
    stream it out. It is a `StreamingResponse` with the right media type and
    the right events, and it burns every token before the client sees a single
    byte. If the assertions above could not tell this apart from the real
    endpoint, they would be measuring nothing.
    """
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    naive = FastAPI()

    @naive.get("/stream")
    async def buffered(question: str) -> StreamingResponse:
        # The mistake: the whole run happens HERE, before anything is yielded.
        turn = paced_service.ask(question)

        async def replay() -> Iterator[bytes]:  # type: ignore[misc]
            for step in turn.trail:
                yield f"event: node\ndata: {step}\n\n".encode()

        return StreamingResponse(replay(), media_type="text/event-stream")

    port = free_port()
    config = uvicorn.Config(naive, host="127.0.0.1", port=port, log_level="error")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                httpx.get(f"http://127.0.0.1:{port}/docs", timeout=2)
                break
            except httpx.HTTPError:
                time.sleep(0.1)

        before = nodes_executed()
        try:
            with httpx.stream(
                "GET",
                f"http://127.0.0.1:{port}/stream",
                params={"question": "What is the current market price of Bitcoin in US dollars?"},
                timeout=2.0,
            ) as response:
                for _ in response.iter_lines():
                    break
        except httpx.HTTPError:
            # The client gives up before the server has produced anything --
            # which is itself the symptom: nothing streams until everything is
            # done.
            pass
        time.sleep(NODE_DELAY * 14)
        assert nodes_executed() - before >= 10, (
            "the buffering endpoint did not run to completion, so this test proves nothing"
        )
    finally:
        running.should_exit = True
        thread.join(timeout=10)
