"""Metrics and tracing.

Metric design rule for a multi-tenant platform: `tenant` is an acceptable label
because tenant count is bounded and operators genuinely need per-tenant
breakdowns for cost attribution and noisy-neighbour diagnosis. `principal`,
`doc_id` and `chunk_id` are NOT labels -- they are unbounded and would blow up
the time-series cardinality. Per-request detail belongs in traces and the audit
log, which are built for it.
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

QUERIES = Counter("rag_queries_total", "Queries served.", ["tenant", "outcome"], registry=REGISTRY)
QUERY_LATENCY = Histogram(
    "rag_query_latency_seconds",
    "End-to-end query latency.",
    ["tenant"],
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

# --- the isolation tripwire. Any non-zero value is a page, not a ticket. ---
ACL_VIOLATIONS = Counter(
    "rag_acl_violations_total",
    "Backend returned a chunk the caller was not authorised for. MUST be zero.",
    ["tenant"],
    registry=REGISTRY,
)
ACCESS_DENIED = Counter(
    "rag_access_denied_total",
    "Requests rejected by authorisation.",
    ["tenant", "reason"],
    registry=REGISTRY,
)
ACL_FILTERED = Counter(
    "rag_acl_filtered_chunks_total",
    "Chunks excluded by the ACL pre-filter (expected, informational).",
    ["tenant"],
    registry=REGISTRY,
)

INJECTION_BLOCKED = Counter(
    "rag_injection_blocked_total",
    "Queries blocked by injection screening.",
    ["tenant"],
    registry=REGISTRY,
)
PII_FOUND = Counter(
    "rag_pii_detected_total",
    "PII instances found at ingest.",
    ["tenant", "kind", "action"],
    registry=REGISTRY,
)

CACHE_EVENTS = Counter(
    "rag_cache_events_total",
    "Semantic cache outcomes.",
    ["tenant", "event"],
    registry=REGISTRY,
)
CACHE_SIZE = Gauge("rag_cache_entries", "Entries currently cached.", registry=REGISTRY)

ROUTING = Counter(
    "rag_routing_decisions_total",
    "Model routing decisions.",
    ["tenant", "tier", "complexity"],
    registry=REGISTRY,
)
ROUTING_SAVINGS = Counter(
    "rag_routing_savings_usd_total",
    "Estimated spend avoided by routing down.",
    ["tenant"],
    registry=REGISTRY,
)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total",
    "Tokens consumed.",
    ["tenant", "model", "direction"],
    registry=REGISTRY,
)
LLM_COST = Counter(
    "rag_llm_cost_usd_total", "Estimated spend.", ["tenant", "model"], registry=REGISTRY
)
BUDGET_EXCEEDED = Counter(
    "rag_budget_exceeded_total",
    "Requests refused for exceeding a tenant budget.",
    ["tenant"],
    registry=REGISTRY,
)

PROVIDER_ERRORS = Counter(
    "rag_provider_errors_total",
    "Failed provider calls.",
    ["service", "kind"],
    registry=REGISTRY,
)
BREAKER_OPEN = Gauge("rag_circuit_breaker_open", "1 when open.", ["service"], registry=REGISTRY)
FAILOVERS = Counter(
    "rag_provider_failovers_total",
    "Times the chain fell through to a secondary.",
    ["from_provider", "to_provider"],
    registry=REGISTRY,
)
DEGRADED = Counter(
    "rag_degraded_responses_total",
    "Answers served in a degraded mode.",
    ["tenant", "mode"],
    registry=REGISTRY,
)

SCOPE_MISMATCH = Counter(
    "rag_entity_scope_mismatch_total",
    "Queries refused because they named an entity absent from the caller's context.",
    ["tenant"],
    registry=REGISTRY,
)
ATTRIBUTION_FLAGS = Counter(
    "rag_attribution_flagged_total",
    "Answers containing claims not traceable to authorised context.",
    ["tenant"],
    registry=REGISTRY,
)

INDEXED_CHUNKS = Gauge("rag_indexed_chunks", "Chunks in the store.", ["tenant"], registry=REGISTRY)
AUDIT_RECORDS = Counter(
    "rag_audit_records_total", "Audit records written.", ["action"], registry=REGISTRY
)
AUDIT_CHAIN_VALID = Gauge(
    "rag_audit_chain_valid", "1 when the hash chain verifies.", registry=REGISTRY
)

_TRACER_CONFIGURED = False


def configure_tracing(
    service_name: str = "rag-platform", exporter: str = "none", endpoint: str = ""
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
            # Lazy: the OTLP exporter lives in the optional `otlp` extra, so
            # importing it at module scope would make tracing a hard dependency
            # of every process that merely imports this module.
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except ImportError:  # pragma: no cover - optional extra
            pass
    trace.set_tracer_provider(provider)
    _TRACER_CONFIGURED = True


def get_tracer(name: str = "ragplatform") -> trace.Tracer:
    return trace.get_tracer(name)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    extra: dict[str, Any] = {}
    with get_tracer().start_as_current_span(name) as span:
        for key, value in attributes.items():
            span.set_attribute(f"rag.{key}", value)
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
            for key, value in extra.items():
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(f"rag.{key}", value)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
