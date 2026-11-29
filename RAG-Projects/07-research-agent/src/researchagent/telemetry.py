"""Metrics and tracing.

A research agent is an *unbounded* program made bounded by policy, and the
metrics are chosen to make that policy observable. Three families matter more
than latency here.

**Where the budget went.** A run that stops at `max_fetches` and a run that
stops at `complete` cost roughly the same and mean opposite things. Every stop
reason is a label, so "what fraction of runs are hitting a limit?" is one query
rather than a log trawl — and `docs/OPERATIONS.md` treats a rising limit rate as
the signal to re-tune the critic rather than to raise the budget.

**Whether the sources were read.** `DOCUMENT_WORDS` is the metric that catches
the failure that otherwise looks like success: search works, results arrive,
the report renders, and every "source" contributed two hundred characters of
search-result snippet. A histogram of document lengths collapsing toward zero
is the fetch stage silently falling back to snippets.

**What the evidence amounted to.** Claim groups by stance — consensus,
disagreement, uncorroborated — tracks the thing a literature review exists to
report, and a corpus that suddenly produces no disagreements usually means the
consensus detector broke, not that the field reached agreement.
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

# A research run is minutes, not milliseconds; a fetch is seconds. Two scales,
# two bucket sets, because one set that covers both describes neither.
RUN_BUCKETS = (1, 2, 5, 10, 30, 60, 120, 300, 600, 1800)
STAGE_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30)

# -- the run ------------------------------------------------------------------ #

RUNS = Counter("researchagent_runs", "Research runs", ["outcome", "stop_reason"], registry=REGISTRY)
RUN_SECONDS = Histogram("researchagent_run_seconds", "End-to-end research time", buckets=RUN_BUCKETS, registry=REGISTRY)
ITERATIONS = Histogram(
    "researchagent_iterations_per_sub_question",
    "Research iterations spent on one sub-question",
    buckets=(1, 2, 3, 4, 5, 6, 8, 10),
    registry=REGISTRY,
)
BUDGET_EXHAUSTED = Counter("researchagent_budget_exhausted", "Runs stopped by a budget", ["budget"], registry=REGISTRY)
PLAN_SIZE = Histogram(
    "researchagent_plan_sub_questions", "Sub-questions per plan", buckets=(1, 2, 3, 4, 5, 6, 8, 10), registry=REGISTRY
)
PLAN_APPROVALS = Counter("researchagent_plan_approvals", "Human plan decisions", ["decision"], registry=REGISTRY)

# -- retrieval and reading ----------------------------------------------------- #

SEARCHES = Counter("researchagent_searches", "Searches issued", ["connector"], registry=REGISTRY)
SEARCH_SECONDS = Histogram(
    "researchagent_search_seconds", "Search latency", ["connector"], buckets=STAGE_BUCKETS, registry=REGISTRY
)
FETCHES = Counter("researchagent_fetches", "Fetch attempts", ["connector", "outcome"], registry=REGISTRY)
FETCH_SECONDS = Histogram(
    "researchagent_fetch_seconds", "Fetch latency", ["connector"], buckets=STAGE_BUCKETS, registry=REGISTRY
)

# The panel that catches "we are citing search-result snippets": a distribution
# collapsing toward zero means the fetch stage has stopped reading sources.
DOCUMENT_WORDS = Histogram(
    "researchagent_document_words",
    "Words in documents the agent actually read",
    ["kind"],
    buckets=(50, 100, 250, 500, 1000, 2500, 5000, 10000),
    registry=REGISTRY,
)
ROBOTS_BLOCKED = Counter("researchagent_robots_blocked", "Fetches declined by robots.txt", ["host"], registry=REGISTRY)

# -- evidence ------------------------------------------------------------------ #

CLAIMS = Counter("researchagent_claims", "Claims extracted", ["kind"], registry=REGISTRY)
CLAIM_GROUPS = Counter("researchagent_claim_groups", "Claim groups by stance", ["stance"], registry=REGISTRY)
COVERAGE_VERDICTS = Counter("researchagent_coverage_verdicts", "Critic verdicts", ["verdict"], registry=REGISTRY)
SOURCE_MIX = Counter("researchagent_sources_used", "Sources contributing evidence", ["kind"], registry=REGISTRY)

# -- the report ----------------------------------------------------------------- #

REPORTS = Counter("researchagent_reports", "Reports rendered", ["outcome"], registry=REGISTRY)
CITATION_INTEGRITY = Gauge(
    "researchagent_citation_integrity", "Fraction of inline citations resolving to the bibliography", registry=REGISTRY
)
UNCITED_SENTENCES = Counter(
    "researchagent_uncited_sentences", "Substantive sentences rendered without a citation", registry=REGISTRY
)

# -- shared --------------------------------------------------------------------- #

PROVIDER_ERRORS = Counter("researchagent_provider_errors", "Provider failures", ["service", "kind"], registry=REGISTRY)
BREAKER_OPEN = Gauge("researchagent_circuit_breaker_open", "Breaker state (1 = open)", ["service"], registry=REGISTRY)
INJECTION_BLOCKED = Counter(
    "researchagent_injection_blocked", "Injection attempts blocked", ["surface"], registry=REGISTRY
)
LLM_TOKENS = Counter("researchagent_llm_tokens", "Tokens used", ["model", "direction"], registry=REGISTRY)
LLM_COST = Counter("researchagent_llm_cost_usd", "Estimated spend", ["model"], registry=REGISTRY)

_tracer: trace.Tracer | None = None


def configure_tracing(service_name: str = "researchagent", exporter: str = "none", endpoint: str = "") -> None:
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
