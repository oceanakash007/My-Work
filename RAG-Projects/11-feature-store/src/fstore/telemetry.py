"""Prometheus metrics and OpenTelemetry tracing.

The metric names are chosen so that the two questions an on-call engineer
actually asks are one query each: "is the online store serving stale features"
and "did a training build refuse a leaking join".

The collectors go through `_metric` rather than being constructed directly.
`prometheus_client` raises `DuplicateTimeseries` when a name is registered twice,
and a module-level `Counter(...)` is registered once per *import* — so anything
that imports this module a second time in one process brings the process down.
That happens in three ordinary situations: `importlib.reload` in a test, a
plugin loader that imports by path as well as by name, and the ablation tests in
this repository, which reimport `fstore` to break one property at a time. None of
those is worth losing to a metrics registry, and a metric that silently reuses
the existing collector is exactly as useful as a fresh one.
"""

from __future__ import annotations

from typing import Any, TypeVar

from prometheus_client import REGISTRY, Counter, Gauge, Histogram

from fstore.logging_setup import get_logger

log = get_logger(__name__)

T = TypeVar("T")


def _metric(factory: type[T], name: str, documentation: str, **kwargs: Any) -> T:
    try:
        return factory(name, documentation, **kwargs)  # type: ignore[call-arg]
    except ValueError:
        # Already registered by an earlier import of this module. Reuse it: the
        # alternative is a crash on a second import, which is not a trade a
        # metrics library gets to make for its host.
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if existing is None:
            for suffix in ("_total", "_created"):
                existing = getattr(REGISTRY, "_names_to_collectors", {}).get(f"{name}{suffix}")
                if existing is not None:
                    break
        if existing is None:  # pragma: no cover - defensive
            raise
        return existing  # type: ignore[no-any-return]


SERVED = _metric(Counter, "fstore_features_served", "Feature values served", labelnames=["view", "freshness"])
SERVE_LATENCY = _metric(
    Histogram,
    "fstore_serve_seconds",
    "Online serving latency",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
DEGRADED = _metric(Counter, "fstore_serve_degraded", "Serving requests that fell back", labelnames=["reason"])
LEAKAGE_REFUSED = _metric(
    Counter, "fstore_leakage_refused", "Joins refused by the leakage audit", labelnames=["view"]
)
TRAINING_ROWS = _metric(Counter, "fstore_training_rows", "Rows produced by training builds")
MATERIALISED = _metric(
    Counter, "fstore_materialised_rows", "Rows written to the online store", labelnames=["view"]
)
ONLINE_AGE = _metric(
    Gauge, "fstore_online_oldest_seconds", "Age of the oldest materialised value", labelnames=["view"]
)
SKEW = _metric(Counter, "fstore_skew_mismatches", "Offline/online disagreements found", labelnames=["view"])
BREAKER = _metric(Gauge, "fstore_online_breaker_open", "1 when the online store breaker is open")


def configure_tracing(settings: Any) -> None:
    """Tracing is opt-in, and a missing exporter is a warning rather than a crash.

    A process that refuses to start because its telemetry backend is unreachable
    has turned an observability dependency into an availability dependency.
    """
    mode = settings.observability.tracing
    if mode == "none":
        return
    try:
        from opentelemetry import trace  # noqa: PLC0415
        from opentelemetry.sdk.resources import Resource  # noqa: PLC0415
        from opentelemetry.sdk.trace import TracerProvider  # noqa: PLC0415
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter  # noqa: PLC0415

        resource = Resource.create({"service.name": settings.observability.service_name})
        provider = TracerProvider(resource=resource)
        if mode == "otlp" and settings.observability.otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.observability.otlp_endpoint))
            )
        else:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        log.info("tracing_configured", mode=mode)
    except ImportError as exc:  # pragma: no cover - exercised by the otlp extra
        log.warning("tracing_unavailable", mode=mode, error=str(exc), detail="install the 'otlp' extra")
