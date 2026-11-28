"""Metrics and tracing.

The metric families here answer the three questions this system can silently
get wrong.

**Is the layout parser actually working?** `multirag_blocks{kind}` and
`multirag_figures_found` are the signal. A new document type whose figures all
go missing shows up as figures-per-document collapsing, days before anyone
notices the answers got worse — and `docs/OPERATIONS.md` section 3 is the
spot-check procedure that starts from this panel.

**Is the system actually using the images?** `multirag_answer_modalities{modality}`
and `multirag_visual_grounding` are the ones that matter. A multimodal system
quietly falling back to text-only retrieval looks entirely healthy on latency,
throughput and text-RAGAS scores; the only way to see it is to count how often
an answer cited a figure.

**When it degrades, does anyone know?** `multirag_degradations{stage,reason}`.
A fallback that is not counted is a fallback nobody discovers until a quarterly
review.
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

# -- ingestion ---------------------------------------------------------------- #

INGEST_SECONDS = Histogram(
    "multirag_ingest_seconds",
    "Time to parse one document",
    ["parser"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
    registry=REGISTRY,
)
BLOCKS = Counter("multirag_blocks", "Layout blocks produced", ["kind"], registry=REGISTRY)
TABLES_FOUND = Counter("multirag_tables_found", "Tables extracted", registry=REGISTRY)
FIGURES_FOUND = Counter("multirag_figures_found", "Figures extracted", registry=REGISTRY)
CAPTIONS_MISSING = Counter("multirag_captions_missing", "Figures with no associated caption", registry=REGISTRY)
CHART_READS = Counter("multirag_chart_reads", "Chart reading attempts", ["kind", "outcome"], registry=REGISTRY)

# -- retrieval ----------------------------------------------------------------- #

RETRIEVED = Counter("multirag_retrieved", "Chunks returned", ["modality"], registry=REGISTRY)
RETRIEVAL_SECONDS = Histogram(
    "multirag_retrieval_seconds",
    "Retrieval latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2),
    registry=REGISTRY,
)
# Which signal actually put a figure in the context. A figure retrieved only
# ever by its caption means the joint embedding is contributing nothing, and
# the system is text-only wearing a multimodal costume.
MATCHED_ON = Counter("multirag_matched_on", "What matched a retrieved chunk", ["modality", "signal"], registry=REGISTRY)
RERANK_MOVES = Histogram(
    "multirag_rerank_rank_delta",
    "How far cross-modal reranking moved a candidate",
    buckets=(0, 1, 2, 3, 5, 8, 13, 21),
    registry=REGISTRY,
)

# -- generation ----------------------------------------------------------------- #

ANSWERS = Counter("multirag_answers", "Answers produced", ["outcome"], registry=REGISTRY)
ANSWER_SECONDS = Histogram(
    "multirag_answer_seconds",
    "End-to-end answer latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
    registry=REGISTRY,
)
ANSWER_MODALITIES = Counter(
    "multirag_answer_modalities", "Modalities cited by answers", ["modality"], registry=REGISTRY
)
VISUAL_GROUNDING = Gauge(
    "multirag_visual_grounding",
    "Fraction of image-only eval questions answered with a figure citation",
    registry=REGISTRY,
)
IMAGES_SENT = Histogram(
    "multirag_images_per_call", "Images passed to the vision model", buckets=(0, 1, 2, 3, 4, 6, 8), registry=REGISTRY
)

# -- degradation and shared -------------------------------------------------------- #

DEGRADATIONS = Counter("multirag_degradations", "Recorded fallbacks", ["stage", "reason"], registry=REGISTRY)
PROVIDER_ERRORS = Counter("multirag_provider_errors", "Provider failures", ["service", "kind"], registry=REGISTRY)
BREAKER_OPEN = Gauge("multirag_circuit_breaker_open", "Breaker state (1 = open)", ["service"], registry=REGISTRY)
INJECTION_BLOCKED = Counter("multirag_injection_blocked", "Injection attempts blocked", ["surface"], registry=REGISTRY)
LLM_TOKENS = Counter("multirag_llm_tokens", "Tokens used", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter("multirag_llm_cost_usd", "Estimated spend", ["model"], registry=REGISTRY)

_tracer: trace.Tracer | None = None


def configure_tracing(service_name: str = "multirag", exporter: str = "none", endpoint: str = "") -> None:
    global _tracer  # noqa: PLW0603 - one process-wide tracer, set once at startup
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
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # noqa: PLC0415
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
