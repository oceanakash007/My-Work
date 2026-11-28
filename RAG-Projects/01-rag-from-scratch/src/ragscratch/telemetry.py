"""OpenTelemetry traces + Prometheus metrics.

Design notes
------------
* Tracing is always *available* but the exporter defaults to "none" so the demo
  runs with no collector. Set RAG_OBSERVABILITY__OTEL_EXPORTER=console|otlp.
* Every retrieval and generation stage gets its own span, and the span
  attributes mirror the fields in `RetrievalDiagnostics` so a trace and a log
  line can be joined on request_id.
* Metrics are deliberately low-cardinality: no user text, no chunk ids in
  labels. Chunk-level detail lives in traces, not in Prometheus.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry()

QUERY_COUNT = Counter(
    "rag_queries_total", "Queries served, by outcome.", ["outcome"], registry=REGISTRY
)
QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "End-to-end query latency.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
    registry=REGISTRY,
)
STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds",
    "Per-stage latency.",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4),
    registry=REGISTRY,
)
RETRIEVAL_HITS = Counter(
    "rag_retrieval_results_total",
    "Chunks returned by each retrieval stage.",
    ["stage"],
    registry=REGISTRY,
)
EMPTY_RETRIEVAL = Counter(
    "rag_empty_retrieval_total", "Queries that retrieved nothing.", registry=REGISTRY
)
ABSTENTIONS = Counter(
    "rag_abstentions_total", "Queries answered with 'I don't know'.", registry=REGISTRY
)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total", "Tokens consumed.", ["direction", "model"], registry=REGISTRY
)
LLM_COST = Counter("rag_llm_cost_usd_total", "Estimated spend.", ["model"], registry=REGISTRY)
EXTERNAL_ERRORS = Counter(
    "rag_external_errors_total",
    "Failed calls to external services.",
    ["service", "kind"],
    registry=REGISTRY,
)
BREAKER_STATE = Gauge(
    "rag_circuit_breaker_open",
    "1 when a circuit breaker is open.",
    ["service"],
    registry=REGISTRY,
)
INDEXED_CHUNKS = Gauge("rag_indexed_chunks", "Chunks currently in the index.", registry=REGISTRY)
INGEST_DURATION = Histogram(
    "rag_ingest_duration_seconds",
    "Ingestion run duration.",
    buckets=(0.1, 0.5, 1, 5, 15, 60, 300),
    registry=REGISTRY,
)

_TRACER_CONFIGURED = False


def configure_tracing(
    service_name: str = "rag-from-scratch",
    exporter: str = "none",
    endpoint: str = "",
) -> None:
    global _TRACER_CONFIGURED
    if _TRACER_CONFIGURED or exporter == "none":
        _TRACER_CONFIGURED = True
        return

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except ImportError:  # pragma: no cover - optional dependency
            pass
    trace.set_tracer_provider(provider)
    _TRACER_CONFIGURED = True


def get_tracer(name: str = "ragscratch") -> trace.Tracer:
    return trace.get_tracer(name)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Time a pipeline stage, emit a span, record the Prometheus histogram.

    Yields a mutable dict; anything put in it becomes a span attribute on exit.
    """
    started = time.perf_counter()
    extra: dict[str, Any] = {}
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        for k, v in attributes.items():
            span.set_attribute(f"rag.{k}", v)
        try:
            yield extra
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise
        finally:
            elapsed = time.perf_counter() - started
            STAGE_LATENCY.labels(stage=name).observe(elapsed)
            span.set_attribute("rag.duration_ms", round(elapsed * 1000, 3))
            for k, v in extra.items():
                if isinstance(v, (str, int, float, bool)):
                    span.set_attribute(f"rag.{k}", v)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
