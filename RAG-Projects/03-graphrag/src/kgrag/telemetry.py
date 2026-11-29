"""Metrics and tracing.

Label discipline: ``mode``, ``stage``, ``level`` and ``reason`` are bounded and
make good labels. ``entity_id``, ``community_id`` and ``question`` are not
labels -- a graph has as many entity ids as it has entities, and using one as a
Prometheus label turns a 60k-entity graph into 60k time series. Per-query
detail belongs in traces, which are built for high cardinality.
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

# --- query path ------------------------------------------------------------ #
QUERIES = Counter("kgrag_queries_total", "Queries served.", ["mode", "outcome"], registry=REGISTRY)
QUERY_LATENCY = Histogram(
    "kgrag_query_latency_seconds",
    "End-to-end query latency, split by the mode actually used.",
    ["mode"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32),
    registry=REGISTRY,
)
STAGE_LATENCY = Histogram(
    "kgrag_stage_latency_seconds",
    "Per-stage latency.",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8),
    registry=REGISTRY,
)
ROUTED = Counter(
    "kgrag_route_decisions_total",
    "Router decisions, by chosen mode and which classifier decided.",
    ["mode", "classifier"],
    registry=REGISTRY,
)
FALLBACKS = Counter(
    "kgrag_retrieval_fallbacks_total",
    "Times a mode gave up and fell back to vector search.",
    ["from_mode", "reason"],
    registry=REGISTRY,
)
# A fallback rate above a few percent is the single most useful signal that the
# graph has drifted away from the questions being asked -- entity linking is
# missing the names people actually use. See OPERATIONS.md.

ABSTENTIONS = Counter(
    "kgrag_abstentions_total", "Answers refused for want of evidence.", ["mode"], registry=REGISTRY
)

# --- build path ------------------------------------------------------------ #
DOCS_INGESTED = Counter(
    "kgrag_documents_ingested_total", "Documents ingested.", ["outcome"], registry=REGISTRY
)
MENTIONS = Counter("kgrag_mentions_total", "Mentions extracted.", ["type"], registry=REGISTRY)
TRIPLES = Counter("kgrag_triples_total", "Raw triples extracted.", ["outcome"], registry=REGISTRY)
EXTRACTION_EMPTY = Counter(
    "kgrag_chunks_without_triples_total",
    "Chunks that yielded no triple at all.",
    ["extractor"],
    registry=REGISTRY,
)
# A chunk that yields nothing is the origin of an orphaned node and of a silent
# recall hole. Tracked separately from the triple counter because a rising
# ratio here is actionable and a falling absolute count is not.

MERGES = Counter(
    "kgrag_entity_merges_total",
    "Merge decisions, by the rule that decided them.",
    ["rule", "outcome"],
    registry=REGISTRY,
)
JUDGE_CALLS = Counter(
    "kgrag_merge_judge_calls_total", "LLM judge invocations for ambiguous pairs.", registry=REGISTRY
)

GRAPH_ENTITIES = Gauge("kgrag_graph_entities", "Canonical entities.", registry=REGISTRY)
GRAPH_RELATIONS = Gauge("kgrag_graph_relations", "Relations.", registry=REGISTRY)
GRAPH_ISOLATED = Gauge(
    "kgrag_graph_isolated_entities", "Entities with no relation.", registry=REGISTRY
)
GRAPH_DENSITY = Gauge("kgrag_graph_density", "Edge density of the entity graph.", registry=REGISTRY)
GRAPH_LARGEST_COMPONENT = Gauge(
    "kgrag_graph_largest_component_fraction",
    "Fraction of entities in the largest connected component.",
    registry=REGISTRY,
)
COMMUNITIES = Gauge(
    "kgrag_communities", "Communities per hierarchy level.", ["level"], registry=REGISTRY
)
MODULARITY = Gauge(
    "kgrag_partition_modularity", "Modularity of the partition.", ["level"], registry=REGISTRY
)
COMMUNITY_STALENESS = Gauge(
    "kgrag_community_staleness_ratio",
    "Fraction of entities added since the last community recomputation.",
    registry=REGISTRY,
)
# This is the number that decides when to recompute communities. OPERATIONS.md
# gives the threshold and the reasoning.

SUMMARY_CALLS = Counter(
    "kgrag_community_summaries_total",
    "Community summaries generated.",
    ["level", "generator"],
    registry=REGISTRY,
)

# --- providers ------------------------------------------------------------- #
PROVIDER_ERRORS = Counter(
    "kgrag_provider_errors_total", "Failed provider calls.", ["service", "kind"], registry=REGISTRY
)
BREAKER_OPEN = Gauge("kgrag_circuit_breaker_open", "1 when open.", ["service"], registry=REGISTRY)
LLM_TOKENS = Counter(
    "kgrag_llm_tokens_total", "Tokens consumed.", ["model", "direction"], registry=REGISTRY
)
LLM_COST = Counter("kgrag_llm_cost_usd_total", "Estimated spend.", ["model"], registry=REGISTRY)

INJECTION_BLOCKED = Counter(
    "kgrag_injection_blocked_total",
    "Inputs flagged by injection screening.",
    ["surface"],
    registry=REGISTRY,
)

_TRACER_CONFIGURED = False


def configure_tracing(
    service_name: str = "kgrag", exporter: str = "none", endpoint: str = ""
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
            # Lazy import: the OTLP exporter lives in the optional `otlp` extra.
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # type: ignore[import-not-found]  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except ImportError:  # pragma: no cover - optional extra
            pass
    trace.set_tracer_provider(provider)
    _TRACER_CONFIGURED = True


def get_tracer(name: str = "kgrag") -> trace.Tracer:
    return trace.get_tracer(name)


@contextmanager
def stage_span(name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
    """Time a stage, record it as a span and as a histogram observation.

    Yields a dict the caller fills with facts discovered during the stage
    (``units``, ``hops``, ``seeds``); those are attached to the span on exit.
    Attaching them afterwards rather than up front is what lets a span carry
    the *result* of the stage, which is what makes a trace worth reading.
    """
    started = time.perf_counter()
    extra: dict[str, Any] = {}
    with get_tracer().start_as_current_span(name) as span:
        for key, value in attributes.items():
            span.set_attribute(f"kgrag.{key}", value)
        try:
            yield extra
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
            raise
        finally:
            elapsed = time.perf_counter() - started
            STAGE_LATENCY.labels(stage=name).observe(elapsed)
            span.set_attribute("kgrag.duration_ms", round(elapsed * 1000, 3))
            for key, value in extra.items():
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(f"kgrag.{key}", value)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)
