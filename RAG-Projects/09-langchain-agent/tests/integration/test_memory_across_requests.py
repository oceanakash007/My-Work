"""Multi-turn memory, proved over two separate HTTP requests.

The Definition of Done for this system says memory persistence must be
*demonstrated*, not claimed, and the distinction is real: calling
`service.ask()` twice in one process proves almost nothing, because the graph
object is the same object and could be holding state in memory. Two HTTP
requests against a running server, with the second one answerable only from
what the first said, is the claim actually being tested.

A live `uvicorn` server on a real socket, not `TestClient`, because
`TestClient` runs the app in the same process and the point is to cross a
process-shaped boundary the way a real caller does.
"""

from __future__ import annotations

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

pytestmark = pytest.mark.slow


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A real server, with a real SQLite checkpointer.

    `memory.checkpointer=sqlite` rather than the test default of `memory`,
    because a SQLite file is what production uses and it is the configuration
    where "the second request reads what the first wrote" means something. An
    in-memory saver would pass this test while proving only that a Python dict
    persists inside one process.
    """
    settings = build_settings("test")
    settings.memory.checkpointer = "sqlite"
    settings.memory.sqlite_path = str(tmp_path_factory.mktemp("memory") / "checkpoints.sqlite")
    settings.auth.require_auth = False
    settings.auth.rate_limit_per_minute = 1000

    app = create_app(AgentService(settings))
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if httpx.get(f"{base}/health", timeout=2).status_code in {200, 503}:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:  # pragma: no cover - the server failed to come up
        pytest.fail("the server did not start")

    yield base
    server.should_exit = True
    thread.join(timeout=10)


def test_a_follow_up_in_a_second_request_resolves_against_the_first(server: str) -> None:
    """The claim, tested: two requests, one thread, and an anaphoric follow-up.

    The second question names neither queries nor limits. It is answerable only
    if the server resumed the conversation from the checkpoint the first
    request wrote.
    """
    thread = "memory-demo-1"

    first = httpx.post(
        f"{server}/ask",
        json={"question": "What is the maximum query scan size?", "thread_id": thread},
        timeout=60,
    )
    assert first.status_code == 200, first.text
    assert "500 GB" in first.json()["answer"]

    # A separate HTTP request. Nothing is carried over but the thread id.
    second = httpx.post(
        f"{server}/ask",
        json={"question": "What is the time limit for the same thing?", "thread_id": thread},
        timeout=60,
    )
    assert second.status_code == 200, second.text
    body = second.json()
    assert "120 seconds" in body["answer"], "the follow-up was answered without the first turn's context"
    assert body["thread_id"] == thread


def test_a_different_thread_cannot_see_that_conversation(server: str) -> None:
    """The other half, and the one that matters for privacy.

    Memory that leaks across threads is worse than no memory: one user's
    question would appear in another user's prompt.
    """
    other = httpx.post(
        f"{server}/ask",
        json={"question": "What is the time limit for the same thing?", "thread_id": "memory-demo-2"},
        timeout=60,
    )
    assert other.status_code == 200
    assert other.json()["outcome"] in {"refused", "web_assisted"} or "120 seconds" not in other.json()["answer"]


def test_the_history_endpoint_reads_the_conversation_back(server: str) -> None:
    response = httpx.get(f"{server}/history/memory-demo-1", timeout=30)
    assert response.status_code == 200
    messages = response.json()["messages"]
    assert len(messages) >= 4
    assert messages[0]["content"] == "What is the maximum query scan size?"
    assert {message["role"] for message in messages} == {"human", "ai"}


def test_a_third_request_still_sees_the_whole_thread(server: str) -> None:
    """History accumulates rather than being replaced.

    `messages` uses LangGraph's `add_messages` reducer. Getting that wrong
    replaces the list instead of appending, and the symptom is a conversation
    that remembers only the previous turn -- which looks like working memory
    until the third turn.
    """
    third = httpx.post(
        f"{server}/ask",
        json={"question": "And what happens when a query exceeds it?", "thread_id": "memory-demo-1"},
        timeout=60,
    )
    assert third.status_code == 200
    history = httpx.get(f"{server}/history/memory-demo-1", timeout=30).json()["messages"]
    assert len(history) >= 6, "earlier turns were dropped rather than appended to"


def test_per_turn_counters_reset_between_turns(server: str) -> None:
    """The bug this caught: state carried into the next turn.

    LangGraph resumes a thread from its last checkpoint, so anything left in
    state carries forward. `generations` did, so the second question on any
    thread started with its correction budget already spent -- and its reported
    `trail` was both turns concatenated.
    """
    thread = "memory-demo-3"
    httpx.post(
        f"{server}/ask",
        json={"question": "What is the Standard tier ingest rate per GB?", "thread_id": thread},
        timeout=60,
    )
    second = httpx.post(
        f"{server}/ask",
        json={"question": "What is the maximum retention in the queryable tier?", "thread_id": thread},
        timeout=60,
    ).json()

    assert second["generations"] == 1, "the second turn inherited the first turn's generation count"
    assert second["rewrites"] == 0
    assert second["trail"][0] == "call_tools:none", "the trail includes the previous turn"
    assert second["trail"].count("finish:answered") == 1


def test_an_invalid_thread_id_is_rejected(server: str) -> None:
    """A thread id selects whose conversation to resume: it is a capability."""
    response = httpx.post(
        f"{server}/ask",
        json={"question": "What is the ingest rate?", "thread_id": "../../etc/passwd"},
        timeout=30,
    )
    assert response.status_code == 422
