"""The live monitoring view.

A server-rendered page rather than a Grafana dashboard, for one reason: this
has to work the moment `docker compose up` finishes, with no datasource to
configure and no second container. A Grafana JSON model is shipped alongside it
in `deploy/grafana-dashboard.json` for deployments that already have Grafana;
the panels are the same four numbers.

Those four, and why each earns its place:

* **ingestion lag** — source event time to queryable. The direct measure of
  "how live is live".
* **queries per second and cache hit rate** — the load, and how much of it the
  cache is absorbing. A hit rate that suddenly climbs usually means
  invalidation has stopped working, not that traffic got more repetitive.
* **freshness distribution of retrieved chunks** — the panel that catches the
  failure nothing else does. Everything can be green — ingestion running, index
  growing, queries fast — while every answer is drawn from six-hour-old data
  because a connector is re-ingesting the same snapshot.
* **source health** — which live sources are currently answering.

The page reads the Prometheus registry rather than keeping its own counters, so
what it shows and what `/metrics` exports cannot drift apart.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any

from prometheus_client import CollectorRegistry

from liverag.freshness import FreshnessPolicy
from liverag.service import Health
from liverag.telemetry import REGISTRY

# Human labels for the age buckets, so the panel reads in the units an operator
# thinks in rather than in seconds.
AGE_LABELS: tuple[tuple[float, str], ...] = (
    (60, "< 1 min"),
    (300, "1–5 min"),
    (1800, "5–30 min"),
    (7200, "30 min–2 h"),
    (86400, "2–24 h"),
    (float("inf"), "> 24 h"),
)


@dataclass
class Panel:
    title: str
    value: str
    detail: str = ""
    level: str = "ok"  # ok | warn | bad


def _samples(registry: CollectorRegistry) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for metric in registry.collect():
        for sample in metric.samples:
            out.setdefault(sample.name, []).append(sample)
    return out


def _sum(samples: dict[str, list[Any]], name: str) -> float:
    return float(sum(s.value for s in samples.get(name, [])))


def histogram_quantile(samples: dict[str, list[Any]], name: str, quantile: float) -> float | None:
    """A quantile read off Prometheus bucket counts.

    Linear interpolation inside the bucket, the same approximation
    `histogram_quantile` makes in PromQL — so the number on this page and the
    number on an alert agree. It is an estimate bounded by bucket width, which
    is why the buckets in `telemetry.py` are chosen to be narrow where the
    interesting values are.
    """
    buckets: list[tuple[float, float]] = []
    for sample in samples.get(f"{name}_bucket", []):
        try:
            buckets.append((float(sample.labels["le"]), sample.value))
        except (KeyError, ValueError):
            continue
    if not buckets:
        return None
    buckets.sort()
    total = buckets[-1][1]
    if total <= 0:
        return None
    target = quantile * total
    previous_le, previous_count = 0.0, 0.0
    for le, count in buckets:
        if count >= target:
            if le == float("inf"):
                return previous_le
            span = count - previous_count
            if span <= 0:
                return le
            return previous_le + (le - previous_le) * (target - previous_count) / span
        previous_le, previous_count = le, count
    return buckets[-1][0]


def freshness_distribution(samples: dict[str, list[Any]]) -> list[tuple[str, int]]:
    """Retrieved-chunk ages as bucket counts, de-cumulated.

    Prometheus buckets are cumulative (`le`), so a panel that plots them raw
    shows a monotonically rising line that tells you nothing about the shape of
    the distribution. Differencing adjacent buckets is what turns it into the
    histogram an operator can read at a glance.
    """
    cumulative: dict[float, float] = {}
    for sample in samples.get("liverag_retrieved_age_seconds_bucket", []):
        try:
            le = float(sample.labels["le"])
        except (KeyError, ValueError):
            continue
        cumulative[le] = cumulative.get(le, 0.0) + sample.value
    if not cumulative:
        return [(label, 0) for _, label in AGE_LABELS]

    edges = sorted(cumulative)
    rows: list[tuple[str, int]] = []
    previous_edge = 0.0
    for boundary, label in AGE_LABELS:
        below = max((cumulative[e] for e in edges if e <= boundary), default=0.0)
        before = max((cumulative[e] for e in edges if e <= previous_edge), default=0.0)
        rows.append((label, max(0, int(below - before))))
        previous_edge = boundary
    return rows


def panels(health: Health, policy: FreshnessPolicy, registry: CollectorRegistry | None = None) -> list[Panel]:
    # `policy` is part of the signature for symmetry with `render`, which does
    # use it; taking it here keeps callers from having to know which of the two
    # needs what.
    del policy
    samples = _samples(registry or REGISTRY)

    p95 = histogram_quantile(samples, "liverag_ingest_lag_seconds", 0.95)
    lag_level = "ok" if p95 is None or p95 < 2 else ("warn" if p95 < 30 else "bad")

    queries = _sum(samples, "liverag_queries_total")
    hits = sum(s.value for s in samples.get("liverag_cache_events_total", []) if s.labels.get("outcome") == "hit")
    invalidations = sum(
        s.value for s in samples.get("liverag_cache_events_total", []) if s.labels.get("outcome") == "invalidated"
    )
    hit_rate = hits / queries if queries else 0.0

    ages = freshness_distribution(samples)
    total_retrieved = sum(count for _, count in ages) or 1
    old_fraction = sum(count for label, count in ages if label in {"2–24 h", "> 24 h"}) / total_retrieved
    freshness_level = "ok" if old_fraction < 0.5 else ("warn" if old_fraction < 0.8 else "bad")

    unhealthy = [s for s in health.sources if s.health.value != "healthy"]

    return [
        Panel(
            "ingestion lag (p95)",
            "—" if p95 is None else f"{p95:.2f}s",
            "source event time → queryable",
            lag_level,
        ),
        Panel(
            "queue",
            f"{health.queue_depth}",
            f"{health.pending} in flight · {health.dead_letters} dead-lettered",
            "ok" if health.dead_letters == 0 else "warn",
        ),
        Panel("queries", f"{queries:.0f}", f"cache hit rate {hit_rate:.0%} · {invalidations:.0f} invalidations", "ok"),
        Panel(
            "retrieved freshness",
            f"{(1 - old_fraction):.0%} under 2h",
            "share of answered-from chunks younger than two hours",
            freshness_level,
        ),
        Panel(
            "sources",
            f"{len(health.sources) - len(unhealthy)}/{len(health.sources)} healthy",
            ", ".join(f"{s.name}: {s.health.value}" for s in unhealthy) or "all reporting",
            "ok" if not unhealthy else "bad",
        ),
        Panel("index", f"{health.chunks} chunks", f"{health.documents} documents · {health.store}", "ok"),
    ]


def render(health: Health, policy: FreshnessPolicy, registry: CollectorRegistry | None = None) -> str:
    samples = _samples(registry or REGISTRY)
    cards = panels(health, policy, registry)
    ages = freshness_distribution(samples)
    peak = max((count for _, count in ages), default=0) or 1

    rows = "".join(
        f'<tr><td>{html.escape(label)}</td><td class="bar">'
        f'<span style="width:{count / peak * 100:.0f}%"></span></td>'
        f"<td class='num'>{count}</td></tr>"
        for label, count in ages
    )
    sources = "".join(
        f"<tr><td>{html.escape(s.name)}</td><td>{html.escape(s.kind.value)}</td>"
        f"<td class='{'ok' if s.health.value == 'healthy' else 'bad'}'>{html.escape(s.health.value)}</td>"
        f"<td class='num'>{'—' if s.age_seconds() is None else f'{s.age_seconds():.0f}s'}</td>"
        f"<td class='num'>{s.items_ingested}</td>"
        f"<td>{html.escape(s.last_error[:80])}</td></tr>"
        for s in health.sources
    )
    decay = "".join(
        f"<tr><td>{html.escape(kind)}</td><td class='num'>{half_life:.0f}h</td>"
        f"<td class='num'>{html.escape(half)}</td><td class='num'>{html.escape(tenth)}</td></tr>"
        for kind, half_life, half, tenth in policy.describe()
    )
    cardsheet = "".join(
        f'<div class="card {c.level}"><h2>{html.escape(c.title)}</h2>'
        f'<div class="value">{html.escape(c.value)}</div>'
        f'<div class="detail">{html.escape(c.detail)}</div></div>'
        for c in cards
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>liverag — live monitor</title>
<meta http-equiv="refresh" content="5">
<style>
 :root {{ color-scheme: light dark; --ok:#1a7f37; --warn:#9a6700; --bad:#b42318; --line:#8884; }}
 body {{ font: 14px/1.5 ui-sans-serif, system-ui, sans-serif; margin: 0; padding: 24px; }}
 h1 {{ font-size: 18px; margin: 0 0 4px; }}
 .sub {{ opacity: .7; margin-bottom: 20px; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
 .card {{ border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
 .card h2 {{ font-size: 12px; text-transform: uppercase; letter-spacing: .06em; opacity: .7; margin: 0 0 8px; }}
 .value {{ font-size: 26px; font-weight: 600; }}
 .detail {{ font-size: 12px; opacity: .7; margin-top: 4px; }}
 .card.warn .value {{ color: var(--warn); }} .card.bad .value {{ color: var(--bad); }}
 .card.ok .value {{ color: var(--ok); }}
 section {{ margin-top: 28px; }}
 table {{ border-collapse: collapse; width: 100%; max-width: 900px; }}
 th, td {{ text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--line); }}
 .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
 td.ok {{ color: var(--ok); }} td.bad {{ color: var(--bad); }}
 td.bar {{ width: 55%; }}
 td.bar span {{ display: block; height: 12px; background: currentColor; opacity: .55; border-radius: 3px; }}
 footer {{ margin-top: 32px; font-size: 12px; opacity: .6; }}
</style></head><body>
<h1>liverag — live monitor</h1>
<div class="sub">auto-refreshing every 5s · store {html.escape(health.store)} · bus {html.escape(health.bus)}</div>
<div class="grid">{cardsheet}</div>

<section>
<h2>Freshness of retrieved chunks</h2>
<p class="detail">Age of the chunks that actually reached an answer. A distribution that
skews right while ingestion looks healthy means answers are being drawn from
data older than the pipeline claims to be delivering — see docs/OPERATIONS.md §4.</p>
<table><thead><tr><th>age</th><th>distribution</th><th class="num">count</th></tr></thead>
<tbody>{rows}</tbody></table>
</section>

<section>
<h2>Sources</h2>
<table><thead><tr><th>source</th><th>kind</th><th>health</th><th class="num">since success</th>
<th class="num">items</th><th>last error</th></tr></thead><tbody>{sources}</tbody></table>
</section>

<section>
<h2>Decay policy</h2>
<table><thead><tr><th>kind</th><th class="num">half-life</th><th class="num">weight 0.5 after</th>
<th class="num">weight 0.1 after</th></tr></thead><tbody>{decay}</tbody></table>
</section>

<footer>Raw metrics at <a href="/metrics">/metrics</a>. Panels read the same registry, so this page
and the scrape endpoint cannot disagree.</footer>
</body></html>"""
