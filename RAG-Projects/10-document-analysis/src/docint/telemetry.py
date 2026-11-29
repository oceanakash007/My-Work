"""Metrics and tracing.

The metrics are chosen to answer the questions this system gets asked in an
audit or an incident, not to be comprehensive:

* `docint_review_queue` — how much work is waiting for a human. The number an
  operations lead checks daily.
* `docint_fields{status}` — auto-accepted versus routed to review versus
  corrected. The ratio between the last two is what tunes the confidence
  threshold, and `docs/OPERATIONS.md` gives the procedure.
* `docint_validation_issues{rule}` — which cross-field rule is firing. A rule
  that fires constantly is usually a wrong rule, not a corpus full of errors.
* `docint_anchor_drift` — anchors that could not be re-found by text after a
  re-render. The series that says the citations have gone stale.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from docint.logging_setup import get_logger

log = get_logger(__name__)

REGISTRY = CollectorRegistry()

# -- parsing ---------------------------------------------------------------------- #
PAGES = Counter("docint_pages", "Pages parsed", registry=REGISTRY)
BLOCKS = Counter("docint_blocks", "Text blocks produced", ["kind"], registry=REGISTRY)
CLAUSES = Counter("docint_clauses", "Clauses detected", registry=REGISTRY)
TABLES = Counter("docint_tables", "Tables extracted", registry=REGISTRY)
PARSE_SECONDS = Histogram("docint_parse_seconds", "Time to parse one document", registry=REGISTRY)
SCANNED = Counter("docint_scanned_documents", "Documents with no extractable text", registry=REGISTRY)
WATERMARK_GLYPHS = Counter(
    "docint_watermark_glyphs", "Decorative glyphs dropped before layout analysis", registry=REGISTRY
)

# -- extraction -------------------------------------------------------------------- #
EXTRACTIONS = Counter("docint_extractions", "Extractions run", ["schema", "status"], registry=REGISTRY)
EXTRACT_SECONDS = Histogram("docint_extract_seconds", "Time to extract one document", registry=REGISTRY)
FIELDS = Counter("docint_fields", "Extracted fields by outcome", ["schema", "status"], registry=REGISTRY)
CONFIDENCE = Histogram(
    "docint_field_confidence",
    "Confidence of extracted fields",
    buckets=(0.1, 0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0),
    registry=REGISTRY,
)
VALIDATION_ISSUES = Counter("docint_validation_issues", "Cross-field validation failures", ["rule"], registry=REGISTRY)

# -- review ------------------------------------------------------------------------ #
REVIEW_QUEUE = Gauge("docint_review_queue", "Fields awaiting human review", registry=REGISTRY)
REVIEW_DECISIONS = Counter("docint_review_decisions", "Human review outcomes", ["decision"], registry=REGISTRY)
REVIEW_SECONDS = Histogram("docint_review_seconds", "Time a field spent in the queue", registry=REGISTRY)

# -- questions ---------------------------------------------------------------------- #
ANSWERS = Counter("docint_answers", "Answers produced", ["source", "outcome"], registry=REGISTRY)
ANSWER_SECONDS = Histogram("docint_answer_seconds", "End-to-end answer latency", registry=REGISTRY)
RETRIEVALS = Counter("docint_retrievals", "Retriever invocations", registry=REGISTRY)

# -- compliance ----------------------------------------------------------------------- #
AUDIT_EVENTS = Counter("docint_audit_events", "Audit log entries written", ["event"], registry=REGISTRY)
ACCESS_EVENTS = Counter("docint_access_events", "Document content reads", ["principal_kind"], registry=REGISTRY)
REDACTIONS = Counter("docint_redactions", "Values redacted on export", ["pattern"], registry=REGISTRY)
ANCHOR_DRIFT = Counter("docint_anchor_drift", "Anchors that moved or vanished on re-verification", registry=REGISTRY)


def metrics_payload() -> bytes:
    return generate_latest(REGISTRY)


@contextmanager
def timed(histogram: Any) -> Iterator[None]:
    import time

    started = time.perf_counter()
    try:
        yield
    finally:
        histogram.observe(time.perf_counter() - started)


def configure_tracing(service_name: str, exporter: str, endpoint: str = "") -> str:
    if exporter == "none":
        return "none"
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    except ImportError:  # pragma: no cover - the sdk is a hard dependency
        log.warning("otel_unavailable")
        return "none"

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "otlp" and endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        except ImportError:  # pragma: no cover - optional extra
            log.warning("otlp_exporter_missing", hint="pip install 'docint[otlp]'")
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    log.info("tracing_enabled", exporter=exporter, endpoint=endpoint or "console")
    return exporter


def tracer() -> Any:
    from opentelemetry import trace

    return trace.get_tracer("docint")
