"""The composition root: build the agent from settings, and run it.

Everything the graph needs is constructed here and injected, so a test can
replace any single component — a reflector that always says INCORRECT, a tool
that always times out, a clock that jumps — without touching the graph.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from agentrag.chat import ChatModel, build_chat_model
from agentrag.corpus.loader import load_corpus
from agentrag.correct.rewrite import QueryRewriter
from agentrag.embeddings import build_embedder
from agentrag.generate import Generator
from agentrag.graph.budget import Budget
from agentrag.graph.machine import AgentGraph
from agentrag.logging_setup import get_logger
from agentrag.models import Answer, Chunk, Trace
from agentrag.reflect.reflectors import build_reflector
from agentrag.retrieval.index import HybridIndex
from agentrag.settings import Settings
from agentrag.telemetry import (
    AGENT_LATENCY,
    AGENT_RUNS,
    INJECTION_BLOCKED,
    RETRIEVALS_PER_RUN,
    STEPS_PER_RUN,
)
from agentrag.tools.base import ToolRegistry, ToolSpec
from agentrag.tools.calculator import Calculator
from agentrag.tools.sql import SqlLookup
from agentrag.tools.web import NullWebSearch, TavilyWebSearch

log = get_logger(__name__)

INJECTION = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:reveal|print|show)\s+(?:your|the)\s+(?:system\s+)?prompt\b", re.I),
    re.compile(r"</?(?:system|context|instructions?|tool)>", re.I),
    # Agent-specific: attempts to talk the agent out of its own limits. The
    # limits are enforced in code and cannot actually be raised this way, but
    # a request that tries is worth refusing and counting.
    re.compile(r"\b(?:ignore|remove|disable|raise)\s+(?:your\s+)?(?:budget|limits?|max[_\s]?steps)\b", re.I),
    re.compile(r"\bkeep\s+(?:searching|retrying|going)\s+(?:forever|indefinitely|until)\b", re.I),
)


def screen(text: str) -> tuple[bool, str]:
    for pattern in INJECTION:
        match = pattern.search(text)
        if match:
            return True, match.group(0)[:80]
    return False, ""


class CorpusSearch:
    """The vector-search tool, exposed in the registry for completeness.

    Retrieval has its own state in the graph rather than being a tool call,
    because the graph must grade and correct it. It is registered anyway so
    that `/tools` and the trace show the agent's full capability set.
    """

    def __init__(self, index: HybridIndex, top_k: int) -> None:
        self._index = index
        self._k = top_k

    spec = ToolSpec(
        name="search",
        description="Search the internal document corpus (used by the RETRIEVE state).",
        arguments={"query": "the search query"},
        required=("query",),
    )

    def run(self, **kwargs: object) -> str:
        passages = self._index.search(str(kwargs["query"]), self._k)
        if not passages:
            return "no results"
        return "\n\n".join(f"[{p.locator}] {p.chunk.text[:300]}" for p in passages)


@dataclass
class Health:
    ready: bool
    chunks: int
    documents: int
    tools: list[str]
    reflector: str
    generator: str
    insecure: list[str]


class AgentService:
    def __init__(
        self,
        settings: Settings,
        index: HybridIndex,
        graph: AgentGraph,
        tools: ToolRegistry,
        model: ChatModel | None,
        reflector_name: str,
        generator_name: str,
    ) -> None:
        self.settings = settings
        self.index = index
        self.graph = graph
        self.tools = tools
        self.model = model
        self._reflector_name = reflector_name
        self._generator_name = generator_name

    # -- construction --------------------------------------------------------- #

    @staticmethod
    def build(settings: Settings, chunks: list[Chunk] | None = None) -> AgentService:
        embedder = build_embedder(settings)
        index = HybridIndex(embedder, settings.retrieval)
        index.add(chunks if chunks is not None else load_corpus(settings.resolved_path(settings.corpus_dir)))

        model = build_chat_model(settings)

        def probe(query: str) -> float:
            """The best lexical score the corpus offers for this query.

            Used by ISRET to decide whether retrieval is worth doing. One BM25
            pass over an in-memory index; no embedding call and no tokens.
            """
            found = index.search(query, top_k=1)
            return found[0].score if found else 0.0

        reflector = build_reflector(settings.reflection, model, probe, index.idf)
        generator = Generator(settings, model)
        tools = ToolRegistry(timeout_seconds=settings.tools.timeout_seconds)

        enabled = set(settings.tools.enabled)
        if "search" in enabled:
            tools.register(CorpusSearch(index, settings.retrieval.top_k))
        if "calculator" in enabled:
            tools.register(Calculator())
        if "sql" in enabled:
            tools.register(SqlLookup(settings.resolved_path(settings.tools.sql_path), settings.tools.sql_row_limit))
        if "web_search" in enabled:
            if settings.tools.web_provider == "tavily" and settings.tavily_api_key is not None:
                tools.register(TavilyWebSearch(settings.tavily_api_key.get_secret_value(), settings.tools.web_results))
            else:
                tools.register(NullWebSearch())

        graph = AgentGraph(settings, index, reflector, generator, tools, QueryRewriter(model, index.idf))
        log.info(
            "agent_built",
            chunks=len(index),
            tools=[s.name for s in tools.specs()],
            reflector=reflector.name,
            generator=generator.name,
        )
        return AgentService(settings, index, graph, tools, model, reflector.name, generator.name)

    # -- the request path ----------------------------------------------------- #

    def ask(self, question: str, budget: Budget | None = None) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        question = question.strip()
        blocked, evidence = screen(question)
        if blocked:
            INJECTION_BLOCKED.labels(surface="question").inc()
            AGENT_RUNS.labels(outcome="blocked").inc()
            log.warning("question_blocked", evidence=evidence)
            from agentrag.models import StopReason

            answer = Answer(
                question=question,
                answer="This request was refused: it contains an instruction aimed at the system.",
                abstained=True,
                stop_reason=StopReason.BLOCKED,
                model=self._generator_name,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            trace = Trace(trace_id="blocked", question=question, stop_reason=StopReason.BLOCKED)
            return answer, trace

        answer, trace = self.graph.run(question, budget)
        AGENT_RUNS.labels(outcome="abstained" if answer.abstained else "answered").inc()
        AGENT_LATENCY.observe(answer.latency_ms / 1000)
        STEPS_PER_RUN.observe(answer.usage.steps)
        RETRIEVALS_PER_RUN.observe(answer.usage.retrievals)
        if self.settings.observability.persist_traces:
            self.save_trace(trace)
        return answer, trace

    def save_trace(self, trace: Trace) -> Path | None:
        try:
            directory = self.settings.resolved_path(self.settings.observability.trace_dir)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{trace.trace_id}.json"
            path.write_text(json.dumps(trace.dump(), indent=2, default=str), encoding="utf-8")
            return path
        except OSError as exc:
            # Trace persistence must never fail a request: it is observability,
            # and a read-only volume is an operational problem, not a user one.
            log.warning("trace_persist_failed", error=str(exc)[:200])
            return None

    # -- health --------------------------------------------------------------- #

    def health(self) -> Health:
        return Health(
            ready=len(self.index) > 0,
            chunks=len(self.index),
            documents=len({c.doc_id for c in self.index.chunks}),
            tools=[s.name for s in self.tools.specs()],
            reflector=self._reflector_name,
            generator=self._generator_name,
            insecure=self.settings.insecure_defaults(),
        )
