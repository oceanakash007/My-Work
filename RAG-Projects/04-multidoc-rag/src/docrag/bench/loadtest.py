"""In-process load test: latency percentiles under concurrency at scale.

Two numbers matter for a retrieval service and they are not the same number.
The *single-query* latency says how the pipeline behaves; the *p99 under
concurrency* says how it behaves when it is busy, which is the only time
anyone looks at a dashboard. This module measures both against a corpus of
the size asked for, and writes the result as JSON so it can be pasted into
OPERATIONS.md as the record of what was measured, when, on what.

It drives the service object directly rather than over HTTP, so the numbers
are the retrieval pipeline's own -- vector search, collapse, diversity,
rerank, extraction -- without a web server's overhead mixed in. The
``locustfile.py`` at the repository root is the HTTP version, for when the
question is "what does the deployed API do under load".

Honest limits, stated up front and repeated in the report:

- The local Qdrant backend is single-process Python. Its p99 at 50k points
  is the local backend's p99, and a Qdrant *server* with HNSW on-disk
  behaves differently (usually better for search, and it is what production
  should run). Run with ``store.backend: server`` to measure that.
- The hashing embedder costs microseconds. An API embedder adds 30–200 ms of
  round trip per query that this benchmark does not see. The latency
  breakdown in each trace separates ``embed`` so the two can be reasoned
  about apart.
- A ThreadPool in one Python process contends on the GIL. Beyond ~8 workers
  the numbers measure Python's scheduler more than the pipeline; the report
  says which worker count produced each row.
"""

from __future__ import annotations

import json
import math
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from docrag.logging_setup import get_logger
from docrag.models import DocType, SearchFilter
from docrag.service import DocRagService

log = get_logger(__name__)

# Mixed workload. Roughly what a document-analysis assistant sees: mostly
# specific single-document questions, some cross-document, a few filtered.
QUERY_MIX: list[tuple[str, SearchFilter, bool]] = [
    ("What is the monthly fee?", SearchFilter(), False),
    ("How many days' notice is required to terminate for breach?", SearchFilter(), False),
    ("Which state's law governs the agreement?", SearchFilter(), False),
    ("What availability does the vendor commit to?", SearchFilter(), False),
    ("What is the cap on liability?", SearchFilter(), False),
    ("How long must confidentiality obligations survive?", SearchFilter(), False),
    ("What happens to customer data on termination?", SearchFilter(doc_types=[DocType.CONTRACT]), False),
    ("How often is the access control policy reviewed?", SearchFilter(doc_types=[DocType.POLICY]), False),
    ("Which vendors are rated red?", SearchFilter(doc_types=[DocType.REPORT]), False),
    (
        "What is the expense threshold that requires committee escalation?",
        SearchFilter(departments=["Finance"]),
        False,
    ),
    (
        "Compare the termination notice periods across all vendor contracts",
        SearchFilter(year_from=2025),
        True,
    ),
    ("Which contracts allow termination for convenience?", SearchFilter(departments=["Security"]), True),
]


@dataclass
class Percentiles:
    n: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    mean_ms: float

    @staticmethod
    def of(samples: list[float]) -> Percentiles:
        if not samples:
            return Percentiles(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        ordered = sorted(samples)

        def pct(p: float) -> float:
            # Nearest-rank: the p-th percentile is the value at rank ceil(p*n).
            k = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
            return round(ordered[k], 2)

        return Percentiles(
            n=len(samples),
            p50_ms=pct(0.50),
            p95_ms=pct(0.95),
            p99_ms=pct(0.99),
            max_ms=round(ordered[-1], 2),
            mean_ms=round(statistics.fmean(samples), 2),
        )


@dataclass
class LoadRow:
    workers: int
    requests: int
    seconds: float
    throughput_qps: float
    latency: Percentiles
    errors: int
    decomposed_share: float


@dataclass
class LoadReport:
    generated_at: str
    platform: str
    python: str
    backend: str
    points: int
    documents: int
    embedder: str
    reranker: str
    single_query: dict[str, Percentiles]
    rows: list[LoadRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def markdown_table(self) -> str:
        lines = [
            "| workers | requests | qps | p50 ms | p95 ms | p99 ms | max ms | errors |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in self.rows:
            lines.append(
                f"| {r.workers} | {r.requests} | {r.throughput_qps:.1f} | {r.latency.p50_ms} | {r.latency.p95_ms} | "
                f"{r.latency.p99_ms} | {r.latency.max_ms} | {r.errors} |"
            )
        return "\n".join(lines)


def _one(service: DocRagService, i: int) -> tuple[float, bool, bool]:
    question, flt, decomposed = QUERY_MIX[i % len(QUERY_MIX)]
    started = time.perf_counter()
    try:
        answer = service.answer(question, flt)
        return (time.perf_counter() - started) * 1000, answer.decomposition.decomposed, False
    except Exception as exc:  # the benchmark records failures, it does not hide them
        log.warning("loadtest_query_failed", error=str(exc)[:200])
        return (time.perf_counter() - started) * 1000, decomposed, True


def run(
    service: DocRagService,
    requests_per_level: int = 200,
    worker_levels: tuple[int, ...] = (1, 4, 8, 16),
    warmup: int = 10,
) -> LoadReport:
    health = service.health()
    stats = health.stats
    report = LoadReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        platform=platform.platform(),
        python=platform.python_version(),
        backend=service.settings.store.backend,
        points=stats.points if stats else 0,
        documents=health.documents,
        embedder=health.embedder,
        reranker=health.reranker,
        single_query={},
    )

    for i in range(warmup):
        _one(service, i)

    # Single-query latency per query class, sequential.
    for kind, predicate in (("single_document", lambda d: not d), ("cross_document", lambda d: d)):
        samples: list[float] = []
        for i, (_, _, decomposed) in enumerate(QUERY_MIX):
            if predicate(decomposed):
                for _ in range(max(3, requests_per_level // 20)):
                    ms, _, _err = _one(service, i)
                    samples.append(ms)
        report.single_query[kind] = Percentiles.of(samples)

    for workers in worker_levels:
        samples = []
        decomposed_count = 0
        errors = 0
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for ms, decomposed, failed in pool.map(lambda i: _one(service, i), range(requests_per_level)):
                samples.append(ms)
                decomposed_count += int(decomposed)
                errors += int(failed)
        elapsed = time.perf_counter() - started
        row = LoadRow(
            workers=workers,
            requests=requests_per_level,
            seconds=round(elapsed, 2),
            throughput_qps=round(requests_per_level / elapsed, 2) if elapsed else 0.0,
            latency=Percentiles.of(samples),
            errors=errors,
            decomposed_share=round(decomposed_count / max(requests_per_level, 1), 3),
        )
        report.rows.append(row)
        log.info(
            "loadtest_level",
            workers=workers,
            qps=row.throughput_qps,
            p99_ms=row.latency.p99_ms,
            errors=errors,
        )

    report.notes = [
        f"Backend '{report.backend}': local mode is a single Python process; a Qdrant server will differ.",
        f"Embedder '{report.embedder}': an API embedder adds its round-trip to every query.",
        "Workers are threads in one process; above ~8 the GIL is part of what is measured.",
        f"{len(QUERY_MIX)} query templates, {sum(1 for q in QUERY_MIX if q[2])} of them cross-document fan-outs.",
    ]
    return report


def save(report: LoadReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.to_json(), encoding="utf-8")
