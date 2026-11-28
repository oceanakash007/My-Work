"""Metrics and tracing.

A live RAG system needs two metric families a static one has no use for.

**Ingestion lag** — the time from the source's own event timestamp to the
moment the content became queryable. It is measured end to end rather than as
a sum of stage timings, because the interesting delays are the ones between
stages: queue depth, a retry's backoff, a consumer that has stopped.

**Freshness of what is actually retrieved** — the age distribution of the
chunks that ended up in answers. This is the metric that catches the failure
mode nothing else does: ingestion is green, the index is growing, queries are
fast, and every answer is drawn from data six hours old because the connector
is quietly re-ingesting the same snapshot. `docs/OPERATIONS.md` treats this
panel as the primary health signal for that reason.

Bucket choice matters here more than usual. Both histograms use buckets that
span seconds to days, because a live pipeline's healthy case is milliseconds
and its interesting case is "how many hours behind are we?", and a histogram
that tops out at 10s reports every outage identically.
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

# Seconds to days. A live pipeline is healthy in milliseconds and broken in
# hours; one scale cannot describe both, so the buckets cover both.
LAG_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 300, 1800, 7200, 86400)

# -- ingestion --------------------------------------------------------------- #

INGEST_EVENTS = Counter("liverag_ingest_events", "Events consumed", ["source", "outcome"], registry=REGISTRY)
INGEST_LAG = Histogram(
    "liverag_ingest_lag_seconds",
    "Source event timestamp to queryable in the index",
    ["source"],
    buckets=LAG_BUCKETS,
    registry=REGISTRY,
)
INGEST_STAGE = Histogram(
    "liverag_ingest_stage_seconds",
    "Time in one ingestion stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5),
    registry=REGISTRY,
)
CHUNKS_INDEXED = Counter("liverag_chunks_indexed", "Chunks upserted", ["source"], registry=REGISTRY)
DEAD_LETTERED = Counter("liverag_dead_lettered", "Events sent to the dead-letter queue", ["source"], registry=REGISTRY)
RETRIES = Counter("liverag_ingest_retries", "Ingestion retries", ["source"], registry=REGISTRY)
QUEUE_DEPTH = Gauge("liverag_queue_depth", "Pending events on the bus", ["stream"], registry=REGISTRY)
CONSUMER_LAG = Gauge("liverag_consumer_lag", "Events delivered but not acknowledged", ["stream"], registry=REGISTRY)

# -- sources ------------------------------------------------------------------ #

SOURCE_HEALTH = Gauge(
    "liverag_source_health", "1 healthy, 0.5 degraded, 0 unavailable", ["source", "kind"], registry=REGISTRY
)
SOURCE_AGE = Gauge(
    "liverag_source_seconds_since_success", "Seconds since a source last succeeded", ["source"], registry=REGISTRY
)
POLL_RESULTS = Counter("liverag_poll_results", "Polling connector outcomes", ["source", "outcome"], registry=REGISTRY)
WEBHOOK_EVENTS = Counter("liverag_webhook_events", "Webhook deliveries", ["outcome"], registry=REGISTRY)

# -- query path --------------------------------------------------------------- #

QUERIES = Counter("liverag_queries", "Queries answered", ["outcome"], registry=REGISTRY)
QUERY_LATENCY = Histogram(
    "liverag_query_seconds",
    "End-to-end query latency",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
    registry=REGISTRY,
)
TIME_TO_FIRST_TOKEN = Histogram(
    "liverag_time_to_first_token_seconds",
    "Request to first streamed token — what the user actually perceives",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2),
    registry=REGISTRY,
)
CACHE_EVENTS = Counter("liverag_cache_events", "Answer cache outcomes", ["outcome"], registry=REGISTRY)

# The panel that catches the failure nothing else does: everything green, every
# answer six hours old.
RETRIEVED_AGE = Histogram(
    "liverag_retrieved_age_seconds",
    "Age of chunks that actually reached an answer",
    ["kind"],
    buckets=LAG_BUCKETS,
    registry=REGISTRY,
)
RECENCY_WEIGHT = Histogram(
    "liverag_recency_weight",
    "Decay weight applied to retrieved chunks",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0),
    registry=REGISTRY,
)
CONTRADICTIONS = Counter("liverag_contradictions", "Contradictions detected between old and new", registry=REGISTRY)
STALE_ANSWERS = Counter("liverag_stale_answers", "Answers flagged as drawing on stale evidence", registry=REGISTRY)

# -- shared -------------------------------------------------------------------- #

PROVIDER_ERRORS = Counter("liverag_provider_errors", "Provider failures", ["service", "kind"], registry=REGISTRY)
BREAKER_OPEN = Gauge("liverag_circuit_breaker_open", "Breaker state (1 = open)", ["service"], registry=REGISTRY)
INJECTION_BLOCKED = Counter("liverag_injection_blocked", "Injection attempts blocked", ["surface"], registry=REGISTRY)
LLM_TOKENS = Counter("liverag_llm_tokens", "Tokens used", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter("liverag_llm_cost_usd", "Estimated spend", ["model"], registry=REGISTRY)

_tracer: trace.Tracer | None = None


def configure_tracing(service_name: str = "liverag", exporter: str = "none", endpoint: str = "") -> None:
    global _tracer
    if exporter == "none":
        _tracer = None
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        # An ImportError here would take the service down because a *telemetry*
        # extra is missing. It degrades to no tracing and says so.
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
    payload: dict[str, Any] = dict(attributes)
    if _tracer is None:
        yield payload
        return
    with _tracer.start_as_current_span(name) as span:
        try:
            yield payload
        finally:
            for key, value in payload.items():
                span.set_attribute(key, value)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
