"""The `StateGraph`: the agent's control flow, written down.

    START
      ↓
    call_tools ──────────────┐            (tool-calling; may call calculator/web)
      ↓ (after_tools)        │
    retrieve ←───────────────┘
      ↓
    grade_documents
      ├── generate           relevant_fraction >= threshold
      ├── rewrite_query ──→ retrieve      (bounded by max_rewrites)
      └── web_search ───→ generate        (CRAG fallback, once)
    generate
      ↓
    grade_answer
      ├── generate                        (bounded by max_generations)
      └── finish
      ↓
    END

Everything here is deliberate about one thing: **the loops are bounded in the
graph, not in a prompt.** `max_rewrites` and `max_generations` are counters in
typed state, checked by the routing functions, and `recursion_limit` is a hard
stop underneath them. An agent whose termination depends on a model choosing to
stop is an agent that will not stop on the one question a week that nothing
answers.

Why `StateGraph` rather than the legacy `AgentExecutor` loop is argued in
`docs/ARCHITECTURE.md`; the short version is that the branches above are edges
you can see, count and test, instead of a model's private decision inside an
opaque while-loop.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from lcagent.agent.nodes import Nodes, route_after_answer_grading, route_after_grading, route_after_tools
from lcagent.agent.state import AgentState
from lcagent.logging_setup import get_logger
from lcagent.settings import Settings

log = get_logger(__name__)

# Held open for the process's lifetime. `SqliteSaver.from_conn_string` is a
# context manager, and letting it close would close the connection the compiled
# graph still holds -- which surfaces much later as "no such table:
# checkpoints" on a request, not at startup.
_RESOURCES = ExitStack()


def build_checkpointer(settings: Settings) -> BaseCheckpointSaver[Any]:
    """Conversation memory. The thing that makes multi-turn work across requests.

    LangGraph checkpoints the whole state after every node, keyed by
    `thread_id`. That is what lets request two of a conversation land in a
    different process from request one and still know what was said -- and it
    is also why the store grows without bound unless something prunes it (see
    `memory.py` and `docs/OPERATIONS.md`).
    """
    kind = settings.memory.checkpointer
    if kind == "memory":
        return InMemorySaver()
    if kind == "postgres":  # pragma: no cover - needs a live database
        try:
            from langgraph.checkpoint.postgres import PostgresSaver  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError("memory.checkpointer=postgres requires: pip install 'lcagent[postgres]'") from exc
        if not settings.memory.postgres_dsn:
            raise RuntimeError("memory.checkpointer=postgres but LCA_MEMORY__POSTGRES_DSN is empty")
        postgres: BaseCheckpointSaver[Any] = _RESOURCES.enter_context(
            PostgresSaver.from_conn_string(settings.memory.postgres_dsn)
        )
        postgres.setup()  # type: ignore[attr-defined]
        return postgres

    from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: PLC0415

    path = settings.resolved_path(settings.memory.sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saver: BaseCheckpointSaver[Any] = _RESOURCES.enter_context(SqliteSaver.from_conn_string(str(path)))
    log.info("checkpointer", kind="sqlite", path=str(path))
    return saver


def build_graph(
    retriever: BaseRetriever,
    model: BaseChatModel,
    tools: list[BaseTool],
    settings: Settings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the graph. The shape above, in code."""
    nodes = Nodes(retriever=retriever, model=model, tools=tools, settings=settings)
    paced = _pacer(settings.agent.node_delay_seconds)

    builder = StateGraph(AgentState)
    # `cast` because LangGraph's `add_node` overloads are written against its
    # own internal node protocols; a plain `Callable[[AgentState], AgentState]`
    # is exactly what it runs but is not one of the named variants.
    builder.add_node("call_tools", cast(Any, paced(nodes.call_tools)))
    builder.add_node("retrieve", cast(Any, paced(nodes.retrieve)))
    builder.add_node("grade_documents", cast(Any, paced(nodes.grade_documents)))
    builder.add_node("rewrite_query", cast(Any, paced(nodes.rewrite_query)))
    builder.add_node("web_search", cast(Any, paced(nodes.web_search)))
    builder.add_node("generate", cast(Any, paced(nodes.generate)))
    builder.add_node("grade_answer", cast(Any, paced(nodes.grade_answer)))
    builder.add_node("finish", cast(Any, paced(nodes.finish)))

    builder.add_edge(START, "call_tools")
    builder.add_conditional_edges(
        "call_tools",
        route_after_tools,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        lambda state: route_after_grading(state, settings),
        {"generate": "generate", "rewrite_query": "rewrite_query", "web_search": "web_search"},
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("web_search", "generate")
    builder.add_edge("generate", "grade_answer")
    builder.add_conditional_edges(
        "grade_answer",
        lambda state: route_after_answer_grading(state, settings),
        {"generate": "generate", "web_search": "web_search", "finish": "finish"},
    )
    builder.add_edge("finish", END)

    compiled = builder.compile(checkpointer=checkpointer or build_checkpointer(settings))
    log.info(
        "graph_compiled",
        nodes=8,
        max_rewrites=settings.agent.max_rewrites,
        max_generations=settings.agent.max_generations,
    )
    return compiled


Node = Callable[[AgentState], AgentState]


def _pacer(delay: float) -> Callable[[Node], Node]:
    """Wrap every node in an optional delay. A no-op unless configured.

    One wrapper in one place, applied uniformly, rather than a `sleep` sprinkled
    through the nodes -- and when the delay is zero it returns the node
    untouched, so the production path has not even a branch in it.
    """
    if delay <= 0.0:
        return lambda node: node

    def wrap(node: Node) -> Node:
        @wraps(node)
        def paced(state: AgentState) -> AgentState:
            time.sleep(delay)
            return node(state)

        return paced

    return wrap


def mermaid(graph: Any) -> str:
    """The graph as LangGraph itself draws it.

    Used by `lca graph` and by a test that fails when the diagram in
    `docs/ARCHITECTURE.md` stops matching the code — documentation drift, made
    into a build failure.
    """
    text: str = graph.get_graph().draw_mermaid()
    return text
