"""Metrics and tracing.

`prometheus_client` registers a collector by name in a process-wide registry, and a
module-level `Counter(...)` is registered once per *import* — so anything that imports this
module twice (a reloading test runner, a CLI that also builds the API, `importlib.reload`)
raises `Duplicated timeseries`. `_metric` looks the collector up first, which makes importing
this module idempotent.
"""

from __future__ import annotations

from typing import Any, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from labelq.logging_setup import get_logger
from labelq.settings import Settings

log = get_logger(__name__)

_C = TypeVar("_C", Counter, Gauge, Histogram)


def _metric(factory: type[_C], name: str, documentation: str, **kwargs: Any) -> _C:
    # `_names_to_collectors` is private and there is no public lookup; the alternative is a
    # try/except around a duplicate registration, which hides a real double-registration bug.
    existing = REGISTRY._names_to_collectors.get(name)
    if existing is not None:
        return existing  # type: ignore[return-value]
    return factory(name, documentation, **kwargs)


ANNOTATIONS = _metric(Counter, "labelq_annotations", "Annotations accepted", labelnames=["task", "guideline"])
ANNOTATIONS_REJECTED = _metric(
    Counter, "labelq_annotations_rejected", "Annotations refused at the boundary", labelnames=["reason"]
)
ITEMS_SERVED = _metric(
    Counter, "labelq_items_served", "Items handed to an annotator", labelnames=["task", "honeypot"]
)
GOLD_LABELS = _metric(Counter, "labelq_gold_labels", "Gold labels produced", labelnames=["resolution"])
BATCHES = _metric(Counter, "labelq_batches", "Batch verdicts", labelnames=["verdict", "reason"])
SUSPENSIONS = _metric(Counter, "labelq_suspensions", "Annotators suspended", labelnames=["flag"])
AGREEMENT = _metric(Gauge, "labelq_agreement_alpha", "Last computed Krippendorff alpha", labelnames=["task"])
AGREEMENT_LOWER = _metric(
    Gauge,
    "labelq_agreement_alpha_lower",
    "Lower bound of the bootstrap interval on alpha -- the number the gate uses",
    labelnames=["task"],
)
ADJUDICATION_SECONDS = _metric(
    Histogram, "labelq_adjudication_seconds", "Time to aggregate a batch", labelnames=["task"]
)

_tracing_configured = False


def configure_tracing(settings: Settings) -> None:
    global _tracing_configured  # noqa: PLW0603 - one provider per process
    if _tracing_configured or settings.observability.tracing == "none":
        return
    resource = Resource.create({"service.name": settings.observability.service_name})
    provider = TracerProvider(resource=resource)
    if settings.observability.tracing == "otlp" and settings.observability.otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.observability.otlp_endpoint))
            )
        except ImportError:
            # The OTLP exporter is an optional extra. Falling back rather than failing, and
            # saying so: a labelling pipeline that will not start because a trace exporter is
            # missing has made observability a hard dependency of doing the work.
            log.warning("otlp_exporter_missing", hint="pip install 'labelq[otlp]'")
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracing_configured = True


def tracer() -> trace.Tracer:
    return trace.get_tracer("labelq")
