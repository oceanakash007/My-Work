"""Metrics and tracing."""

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

QUERIES = Counter("docrag_queries_total", "Queries served.", ["outcome", "decomposed"], registry=REGISTRY)
QUERY_LATENCY = Histogram(
    "docrag_query_latency_seconds",
    "End-to-end query latency.",
    ["decomposed"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8),
    registry=REGISTRY,
)
STAGE_LATENCY = Histogram(
    "docrag_stage_latency_seconds",
    "Per-stage latency.",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4),
    registry=REGISTRY,
)
SUB_QUESTIONS = Histogram(
    "docrag_sub_questions",
    "Sub-questions per decomposed query.",
    buckets=(1, 2, 3, 4, 6, 8, 12),
    registry=REGISTRY,
)
CANDIDATES = Histogram(
    "docrag_candidates",
    "Children fetched before grouping.",
    buckets=(10, 20, 40, 60, 100, 200),
    registry=REGISTRY,
)
DIVERSITY_CAP_HITS = Counter(
    "docrag_diversity_cap_hits_total",
    "Times the per-document cap dropped a candidate. Rising = one document is dominating.",
    registry=REGISTRY,
)
DUPLICATES_COLLAPSED = Counter(
    "docrag_duplicates_collapsed_total", "Duplicate candidates removed at query time.", registry=REGISTRY
)
DOCUMENTS_CITED = Histogram(
    "docrag_documents_cited",
    "Distinct documents cited per answer.",
    buckets=(0, 1, 2, 3, 4, 6, 8),
    registry=REGISTRY,
)
ABSTENTIONS = Counter("docrag_abstentions_total", "Answers refused for want of evidence.", registry=REGISTRY)

DOCS_INGESTED = Counter(
    "docrag_documents_ingested_total", "Documents by outcome.", ["outcome"], registry=REGISTRY
)
INGEST_LATENCY = Histogram(
    "docrag_ingest_seconds",
    "Wall time per ingest call.",
    buckets=(0.1, 0.5, 1, 5, 10, 30, 60, 300),
    registry=REGISTRY,
)
DEDUP_FLAGGED = Counter(
    "docrag_dedup_flagged_total", "Children flagged as near-duplicates.", registry=REGISTRY
)
COLLECTION_POINTS = Gauge(
    "docrag_collection_points", "Points in a collection.", ["collection"], registry=REGISTRY
)
MIGRATION_PROGRESS = Gauge(
    "docrag_migration_progress_ratio", "Backfill progress of an in-flight migration.", registry=REGISTRY
)
DUAL_WRITES = Counter("docrag_dual_writes_total", "Writes mirrored to a migration target.", registry=REGISTRY)

PROVIDER_ERRORS = Counter(
    "docrag_provider_errors_total", "Failed provider calls.", ["service", "kind"], registry=REGISTRY
)
BREAKER_OPEN = Gauge("docrag_circuit_breaker_open", "1 when open.", ["service"], registry=REGISTRY)
RERANK_LATENCY = Histogram(
    "docrag_rerank_seconds",
    "Reranker latency.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2),
    registry=REGISTRY,
)
LLM_TOKENS = Counter("docrag_llm_tokens_total", "Tokens consumed.", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter("docrag_llm_cost_usd_total", "Estimated spend.", ["model"], registry=REGISTRY)
INJECTION_BLOCKED = Counter(
    "docrag_injection_blocked_total", "Inputs flagged.", ["surface"], registry=REGISTRY
)

_TRACER_CONFIGURED = False


def configure_tracing(service_name: str = "docrag", exporter: str = "none", endpoint: str = "") -> None:
    global _TRACER_CONFIGURED
    if _TRACER_CONFIGURED or exporter == "none":
        _TRACER_CONFIGURED = True
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif exporter == "otlp":
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except ImportError:  # pragma: no cover
            pass
    trace.set_tracer_provider(provider)
    _TRACER_CONFIGURED = True


def get_tracer(name: str = "docrag") -> trace.Tracer:
    return trace.get_tracer(name)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    extra: dict[str, Any] = {}
    with get_tracer().start_as_current_span(name) as span:
        for key, value in attributes.items():
            span.set_attribute(f"docrag.{key}", value)
        try:
            yield extra
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise
        finally:
            elapsed = time.perf_counter() - started
            STAGE_LATENCY.labels(stage=name).observe(elapsed)
            span.set_attribute("docrag.duration_ms", round(elapsed * 1000, 3))
            for key, value in extra.items():
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(f"docrag.{key}", value)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
