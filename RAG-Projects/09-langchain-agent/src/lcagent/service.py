"""The service: build everything once, then answer questions.

The only place that knows the assembly order, which is what lets the CLI, the
HTTP API and the eval harness exercise *the same* graph rather than three
similar ones that drift apart.

Streaming lives here too, including cancellation. The rule it enforces is
simple and is the difference between a demo and a service: **when the client
goes away, stop spending money.** `astream` is an async generator, and when the
consumer stops consuming, Python throws `GeneratorExit` into it — but only if
the generator is actually awaited on, which means the endpoint must not have
buffered the whole response first. `stream_answer` yields as it goes and closes
the underlying graph stream on exit; `api/app.py` detects the disconnect and
drops the consumer.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from lcagent.agent.graph import build_checkpointer, build_graph, mermaid
from lcagent.agent.state import Turn
from lcagent.api.schemas import sanitise
from lcagent.llm.factory import build_chat_model
from lcagent.logging_setup import configure_logging, get_logger
from lcagent.retrieval.hybrid import build_retriever
from lcagent.retrieval.store import build_vector_store
from lcagent.settings import Settings, build_settings
from lcagent.telemetry import ANSWER_SECONDS, ANSWERS, STREAMS_CANCELLED, configure_tracing
from lcagent.tools.calculator import calculator
from lcagent.tools.websearch import web_search

log = get_logger(__name__)


@dataclass
class BuildReport:
    documents: int = 0
    chunks: int = 0
    seconds: float = 0.0
    tracing: str = "none"
    notes: list[str] = field(default_factory=list)

    def dump(self) -> dict[str, object]:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "seconds": round(self.seconds, 3),
            "tracing": self.tracing,
            "notes": self.notes,
        }


class AgentService:
    """One graph, shared by every entry point."""

    def __init__(self, settings: Settings, checkpointer: Any | None = None) -> None:
        started = time.perf_counter()
        self.settings = settings
        self.tracing = configure_tracing(settings)
        self.model = build_chat_model(settings)
        self.store, self.chunks = build_vector_store(settings)
        self.retriever = build_retriever(self.store, self.chunks, settings)
        self.tools = [calculator, web_search]
        self.checkpointer = checkpointer or build_checkpointer(settings)
        self.graph = build_graph(self.retriever, self.model, self.tools, settings, self.checkpointer)
        self.report = BuildReport(
            documents=len({chunk.metadata.get("doc_id") for chunk in self.chunks}),
            chunks=len(self.chunks),
            seconds=time.perf_counter() - started,
            tracing=self.tracing,
        )

    @classmethod
    def build(cls, env: str | None = None) -> AgentService:
        settings = build_settings(env)
        configure_logging(settings.observability.log_level, settings.observability.log_json)
        return cls(settings)

    # -- answering ------------------------------------------------------------ #

    def config_for(self, thread_id: str | None) -> dict[str, Any]:
        """The LangGraph config. `thread_id` is what makes memory work.

        Every checkpoint is keyed by it, so two HTTP requests carrying the same
        thread id resume the same conversation even in different processes —
        and two requests with different ids cannot see each other, which is the
        property that keeps one user's history out of another's prompt.
        """
        return {
            "configurable": {"thread_id": thread_id or uuid.uuid4().hex},
            "recursion_limit": self.settings.agent.recursion_limit,
            "metadata": {"env": self.settings.env},
        }

    def _turn_input(self, question: str) -> dict[str, Any]:
        """The state a new turn starts from.

        Every per-turn counter is reset explicitly, and that is not
        defensive tidiness. LangGraph resumes a thread from its last
        checkpoint, so anything left in state carries into the next turn: the
        second question on a thread began with `generations=1` inherited from
        the first, hit `max_generations` on its first attempt, and lost its
        correction budget entirely. Its `trail` was the two turns concatenated,
        which is how the eval noticed -- every follow-up was being reported as
        "corrected" when nothing had been corrected.

        `messages` is the one key that must NOT be reset. It is the
        conversation, and its reducer appends.
        """
        return {
            "question": question,
            "search_query": question,
            "messages": [HumanMessage(content=question)],
            "documents": [],
            "graded": [],
            "citations": [],
            "answer": "",
            "groundedness": 0.0,
            "addresses_question": True,
            "unsupported": [],
            "relevant_fraction": 0.0,
            "rewrites": 0,
            "generations": 0,
            "tool_calls": 0,
            "used_web": False,
            "arithmetic_only": False,
            "trail": [],
            "outcome": "answered",
        }

    def ask(self, question: str, thread_id: str | None = None) -> Turn:
        started = time.perf_counter()
        question = sanitise(question)
        config = self.config_for(thread_id)
        state = self.graph.invoke(self._turn_input(question), config=config)
        turn = self._turn(question, state, config, time.perf_counter() - started)
        ANSWERS.labels(outcome=turn.outcome).inc()
        ANSWER_SECONDS.observe(turn.seconds)
        return turn

    async def astream_answer(self, question: str, thread_id: str | None = None) -> AsyncGenerator[dict[str, Any], None]:
        """Stream node-by-node progress, then the answer, then the turn.

        Node events rather than raw tokens because they are what a caller can
        *use*: "retrieving", "grading documents", "rewriting the query" is a
        progress indicator that says something true. Token streaming is
        available underneath via `astream_events` and is what the cancellation
        test drives.
        """
        question = sanitise(question)
        config = self.config_for(thread_id)
        started = time.perf_counter()
        final: dict[str, Any] = {}
        stream = self.graph.astream(self._turn_input(question), config=config, stream_mode="updates")
        try:
            async for update in stream:
                for node, payload in update.items():
                    final = {**final, **(payload or {})}
                    yield {
                        "event": "node",
                        "node": node,
                        "trail": list(final.get("trail", []))[-1:],
                        "elapsed": round(time.perf_counter() - started, 3),
                    }
            turn = self._turn(question, final, config, time.perf_counter() - started)
            ANSWERS.labels(outcome=turn.outcome).inc()
            ANSWER_SECONDS.observe(turn.seconds)
            yield {"event": "answer", "answer": turn.answer, "citations": turn.citations}
            yield {"event": "turn", "turn": turn.model_dump()}
        except BaseException:
            # Covers GeneratorExit and CancelledError alike. `aclose()` on the
            # graph stream is what actually stops the work in flight -- without
            # it the graph keeps running to completion, and on a hosted model
            # that means paying for tokens nobody will ever read.
            STREAMS_CANCELLED.inc()
            log.info("stream_cancelled", thread_id=config["configurable"]["thread_id"])
            await stream.aclose()
            raise

    def history(self, thread_id: str) -> list[dict[str, str]]:
        """The conversation as stored, read back from the checkpointer."""
        state = self.graph.get_state(self.config_for(thread_id))
        messages = (state.values or {}).get("messages", []) if state else []
        return [{"role": message.type, "content": str(message.content)} for message in messages]

    def _turn(self, question: str, state: dict[str, Any], config: dict[str, Any], seconds: float) -> Turn:
        trail = list(state.get("trail", []))
        tools_used = sorted(
            {
                name
                for step in trail
                if step.startswith("call_tools:") and step != "call_tools:none"
                for name in step.split(":", 1)[1].split(",")
            }
            | ({"web_search"} if state.get("used_web") else set())
        )
        return Turn(
            question=question,
            answer=state.get("answer", ""),
            citations=list(dict.fromkeys(state.get("citations", []))),
            groundedness=float(state.get("groundedness", 0.0)),
            relevant_fraction=float(state.get("relevant_fraction", 0.0)),
            rewrites=int(state.get("rewrites", 0)),
            generations=int(state.get("generations", 0)),
            used_web=bool(state.get("used_web", False)),
            tools_used=tools_used,
            trail=trail,
            outcome=state.get("outcome", "answered"),
            thread_id=str(config["configurable"]["thread_id"]),
            seconds=round(seconds, 4),
        )

    # -- operations ------------------------------------------------------------ #

    def search(self, question: str) -> list[Document]:
        return list(self.retriever.invoke(question))

    def mermaid(self) -> str:
        return mermaid(self.graph)

    def status(self) -> dict[str, object]:
        from lcagent.memory import checkpoint_stats  # noqa: PLC0415

        return {
            "env": self.settings.env,
            "llm": self.settings.llm.provider,
            "embeddings": self.settings.embeddings.provider,
            "reranker": self.settings.retrieval.reranker if self.settings.retrieval.rerank else "off",
            "tracing": self.tracing,
            "tools": [tool.name for tool in self.tools],
            "index": self.report.dump(),
            "memory": checkpoint_stats(self.settings),
            "versions": versions(),
        }

    def health(self) -> list[str]:
        problems = list(self.settings.insecure_defaults())
        if not self.chunks:
            problems.append("the index is empty; ingestion produced no chunks")
        golden = self.settings.resolved_path(self.settings.eval.golden_path)
        if not golden.is_file():
            problems.append(f"eval golden set missing at {golden}")
        if self.settings.tracing.backend != "none" and self.tracing == "none":
            problems.append(
                f"tracing.backend={self.settings.tracing.backend} but no backend is active; "
                "traces are not being recorded"
            )
        return problems


def versions() -> dict[str, str]:
    """The pinned versions, read at runtime.

    In `/status` and in `lca status` because these packages move fast enough
    that "which version is actually running" is the first question of half the
    debugging sessions this repository will ever have.
    """
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    out: dict[str, str] = {}
    for package in (
        "langchain",
        "langchain-core",
        "langchain-classic",
        "langchain-community",
        "langchain-text-splitters",
        "langgraph",
        "langgraph-checkpoint",
        "langchain-chroma",
        "chromadb",
    ):
        try:
            out[package] = version(package)
        except PackageNotFoundError:  # pragma: no cover - an optional package
            out[package] = "not installed"
    return out
