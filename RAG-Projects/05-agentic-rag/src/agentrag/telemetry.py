"""Metrics and tracing.

An agent needs one metric family that a single-shot RAG system does not:
**how often it hits its limits**. Hard limits make the system safe; hitting
them often means something upstream is wrong — a grader that never says
CORRECT, a corpus that does not cover the traffic, a rewrite loop that does
not improve. `docs/OPERATIONS.md` treats the limit-hit rate as the primary
agent health signal for exactly that reason.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry(auto_describe=True)

# -- the agent loop ---------------------------------------------------------- #

AGENT_RUNS = Counter("agentrag_runs", "Agent runs", ["outcome"], registry=REGISTRY)
AGENT_STEPS = Counter("agentrag_steps", "State transitions taken", ["state"], registry=REGISTRY)
AGENT_LATENCY = Histogram(
    "agentrag_latency_seconds",
    "End-to-end agent latency",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    registry=REGISTRY,
)
STEPS_PER_RUN = Histogram(
    "agentrag_steps_per_run", "Steps taken per run", buckets=(1, 2, 3, 5, 8, 12, 16, 24, 40), registry=REGISTRY
)
LIMIT_HITS = Counter("agentrag_limit_hits", "Runs stopped by a hard limit", ["limit"], registry=REGISTRY)

# -- retrieval and correction ------------------------------------------------ #

RETRIEVAL_ATTEMPTS = Counter("agentrag_retrieval_attempts", "Retrieval attempts", registry=REGISTRY)
RETRIEVALS_PER_RUN = Histogram(
    "agentrag_retrievals_per_run", "Retrievals per run", buckets=(0, 1, 2, 3, 4, 5, 8), registry=REGISTRY
)
REWRITES = Counter("agentrag_rewrites", "Query rewrites", ["strategy"], registry=REGISTRY)
REFLECTIONS = Counter("agentrag_reflections", "Reflection verdicts", ["kind", "verdict"], registry=REGISTRY)
PASSAGES_DROPPED = Counter("agentrag_passages_dropped", "Passages dropped by ISREL", registry=REGISTRY)
WEB_FALLBACKS = Counter(
    "agentrag_web_fallbacks", "CRAG INCORRECT fallbacks to web search", ["outcome"], registry=REGISTRY
)

# -- tools ------------------------------------------------------------------- #

TOOL_CALLS = Counter("agentrag_tool_calls", "Tool calls", ["tool", "outcome"], registry=REGISTRY)
TOOL_LATENCY = Histogram(
    "agentrag_tool_seconds",
    "Tool latency",
    ["tool"],
    buckets=(0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10),
    registry=REGISTRY,
)

# -- cost -------------------------------------------------------------------- #

LLM_TOKENS = Counter("agentrag_llm_tokens", "Tokens charged to the budget", ["direction"], registry=REGISTRY)
LLM_COST = Counter("agentrag_llm_cost_usd", "Estimated spend", registry=REGISTRY)
PROVIDER_ERRORS = Counter("agentrag_provider_errors", "Provider failures", ["service", "kind"], registry=REGISTRY)
BREAKER_OPEN = Gauge("agentrag_circuit_breaker_open", "Breaker state (1 = open)", ["service"], registry=REGISTRY)
INJECTION_BLOCKED = Counter("agentrag_injection_blocked", "Injection attempts blocked", ["surface"], registry=REGISTRY)

_tracer: trace.Tracer | None = None


def configure_tracing(service_name: str = "agentrag", exporter: str = "none", endpoint: str = "") -> None:
    global _tracer
    if exporter == "none":
        _tracer = None
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        # The OTLP exporter is an optional extra. An ImportError here would
        # take the whole service down at startup because a *telemetry*
        # dependency is missing -- an observability gap turned into an outage.
        # It degrades to no tracing and says so loudly instead; the missing
        # extra then shows up as absent spans, which is what it is.
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError:
            logging.getLogger(__name__).warning(
                "otlp exporter requested but not installed; tracing is disabled. Install the 'otlp' extra."
            )
            _tracer = None
            return
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint or None)))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """A span for one agent state, whose attributes the caller can fill in."""
    payload: dict[str, Any] = dict(attributes)
    if _tracer is None:
        yield payload
        return
    with _tracer.start_as_current_span(f"agent.{name}") as span:
        try:
            yield payload
        finally:
            for key, value in payload.items():
                span.set_attribute(key, value)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
