"""Metrics, and the two tracing backends.

**Both tracing paths are implemented and config-selectable**, because the
choice is not a preference. LangSmith is the right answer when you are in the
LangChain ecosystem and can send traces to a third party: it understands runs,
nests them the way the graph nests, and shows retrieval results and grading
decisions without any instrumentation of ours. It is the wrong answer in an
estate that already runs its own collector, or one that cannot send prompt
text outside its own network. So `tracing.backend` selects, `none` is a
supported value, and no node imports either library directly.

The metrics are chosen to answer specific questions rather than to be
comprehensive:

* `lcagent_node_seconds` — per node, because "the agent is slow" is never
  actionable and "grade_documents is slow" always is.
* `lcagent_route` — which conditional edge was taken. This is the series that
  shows an agent that has silently stopped correcting itself.
* `lcagent_tokens` — by node, so a correction loop that runs twice shows up as
  cost, not just as latency.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from lcagent.logging_setup import get_logger

log = get_logger(__name__)

REGISTRY = CollectorRegistry()

# -- ingestion ------------------------------------------------------------------ #
DOCUMENTS = Counter("lcagent_documents", "Documents loaded", registry=REGISTRY)
CHUNKS = Counter("lcagent_chunks", "Chunks indexed", registry=REGISTRY)
INDEX_SECONDS = Histogram("lcagent_index_seconds", "Time to build the index", registry=REGISTRY)

# -- retrieval ------------------------------------------------------------------ #
RETRIEVALS = Counter("lcagent_retrievals", "Retriever invocations", ["branch"], registry=REGISTRY)
RETRIEVAL_SECONDS = Histogram(
    "lcagent_retrieval_seconds",
    "Retrieval latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    registry=REGISTRY,
)
RERANK_MOVES = Histogram(
    "lcagent_rerank_moves",
    "How far reranking moved a document from its retrieval rank",
    buckets=(0, 1, 2, 3, 5, 8, 13),
    registry=REGISTRY,
)
RERANK_DROPPED = Counter("lcagent_rerank_dropped", "Documents dropped below the rerank floor", registry=REGISTRY)

# -- the graph -------------------------------------------------------------------- #
NODE_SECONDS = Histogram(
    "lcagent_node_seconds",
    "Time spent in each graph node",
    ["node"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
    registry=REGISTRY,
)
ROUTE = Counter("lcagent_route", "Conditional edge taken", ["decision"], registry=REGISTRY)
TOOL_CALLS = Counter("lcagent_tool_calls", "Tool invocations", ["tool", "outcome"], registry=REGISTRY)
TOKENS = Counter("lcagent_tokens", "Token usage", ["node", "kind"], registry=REGISTRY)
GRADES = Counter("lcagent_grades", "Grading outcomes", ["grader", "verdict"], registry=REGISTRY)

# -- answers ------------------------------------------------------------------------ #
ANSWERS = Counter("lcagent_answers", "Answers produced", ["outcome"], registry=REGISTRY)
ANSWER_SECONDS = Histogram("lcagent_answer_seconds", "End-to-end answer latency", registry=REGISTRY)
GROUNDEDNESS = Gauge("lcagent_groundedness", "Groundedness of the last eval run", registry=REGISTRY)
STREAMS_CANCELLED = Counter("lcagent_streams_cancelled", "Streams stopped by client disconnect", registry=REGISTRY)
CHECKPOINTS = Gauge("lcagent_checkpoints", "Rows in the checkpoint store", registry=REGISTRY)
DEGRADATIONS = Counter("lcagent_degradations", "Recorded fallbacks", ["stage", "reason"], registry=REGISTRY)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)


@contextmanager
def timed(node: str) -> Iterator[None]:
    import time  # noqa: PLC0415

    started = time.perf_counter()
    try:
        yield
    finally:
        NODE_SECONDS.labels(node=node).observe(time.perf_counter() - started)


def configure_tracing(settings: Any) -> str:
    """Turn on one tracing backend. Returns the one actually enabled.

    Returning the name matters: a service that believes it is tracing and is
    not is worse than one that knows it is not, because the first time anyone
    looks for a trace is during an incident.
    """
    backend = settings.tracing.backend
    if backend == "langsmith":
        key = settings.langsmith_api_key.get_secret_value() if settings.langsmith_api_key else ""
        if not key:
            log.warning("langsmith_disabled", reason="no LCA_LANGSMITH_API_KEY")
            return "none"
        # LangChain reads these from the environment at callback-manager
        # construction, so they are set here rather than passed anywhere.
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = key
        os.environ["LANGSMITH_PROJECT"] = settings.tracing.project
        log.info("tracing_enabled", backend="langsmith", project=settings.tracing.project)
        return "langsmith"
    if backend == "otel":
        return _configure_otel(settings)
    os.environ.pop("LANGSMITH_TRACING", None)
    return "none"


def _configure_otel(settings: Any) -> str:
    try:
        from opentelemetry import trace  # noqa: PLC0415
        from opentelemetry.sdk.resources import Resource  # noqa: PLC0415
        from opentelemetry.sdk.trace import TracerProvider  # noqa: PLC0415
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter  # noqa: PLC0415
    except ImportError:  # pragma: no cover - the sdk is a hard dependency
        log.warning("otel_unavailable")
        return "none"

    provider = TracerProvider(resource=Resource.create({"service.name": settings.observability.service_name}))
    if settings.tracing.otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.tracing.otlp_endpoint)))
        except ImportError:  # pragma: no cover - optional extra
            log.warning("otlp_exporter_missing", hint="pip install 'lcagent[otlp]'")
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    log.info("tracing_enabled", backend="otel", endpoint=settings.tracing.otlp_endpoint or "console")
    return "otel"


def tracer() -> Any:
    from opentelemetry import trace  # noqa: PLC0415

    return trace.get_tracer("lcagent")
