"""The command line: `lr`.

Built around the questions an operator of a live system actually asks:

    lr ask "..."          # what does it say right now?
    lr explain "..."      # why did it rank that way — and would it have
                          # ranked differently without freshness?
    lr freshness          # what does the decay policy actually do?
    lr publish ...        # push an event and watch it become queryable
    lr status             # sources, queue, cache, index
    lr dlq / lr replay    # what failed, and put it back after a fix
    lr demo               # the whole live-update story in one command

Everything runs offline: no key, no broker, no external service.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from liverag.ingest.seed import load_seed
from liverag.logging_setup import configure_logging
from liverag.models import SourceKind, now
from liverag.service import LiveService
from liverag.settings import Settings, build_settings
from liverag.telemetry import configure_tracing

app = typer.Typer(add_completion=False, help="Real-time RAG over continuously updating sources.")
console = Console()
error_console = Console(stderr=True)

Env = Annotated[str | None, typer.Option("--env", "-e", help="Configuration environment (dev/test/staging/prod).")]


def _settings(env: str | None, quiet: bool = False) -> Settings:
    settings = build_settings(env)
    configure_logging("ERROR" if quiet else settings.observability.log_level, json_output=False)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    return settings


def _build(settings: Settings, seed: bool = True) -> LiveService:
    """Build the service, seeding the index unless told not to.

    Seeding here rather than at construction keeps `LiveService.build` free of
    demo concerns, and means `lr` against a real Redis/Qdrant deployment with
    `--no-seed` does not push the sample corpus into production.
    """
    try:
        service = LiveService.build(settings)
        if seed and service.store.count() == 0:
            for document in load_seed(settings.resolved_path(settings.seed_dir)):
                service.publish(document)
            service.drain()
    except FileNotFoundError as exc:
        # The seeding is inside the guard, not after it. A container built from
        # a wheel finds its configs (they are copied in) and then fails on the
        # seed directory, so a guard that only wrapped `build` printed a bare
        # traceback for the one case it was written for.
        error_console.print(f"[red]{exc}[/red]")
        error_console.print(
            "[yellow]Relative paths resolve against the repository root. Set LIVE_REPO_ROOT to the directory "
            "holding configs/ and data/, or run from inside the checkout.[/yellow]"
        )
        raise typer.Exit(2) from exc
    return service


def _render_answer(answer, show_evidence: bool = True) -> None:  # type: ignore[no-untyped-def]
    console.print(Panel(answer.answer or "(no answer)", title="answer", border_style="green", expand=False))
    if show_evidence and answer.newest_evidence_at is not None:
        age = answer.evidence_age_seconds or 0.0
        console.print(
            f"[dim]evidence: newest {answer.newest_evidence_at.isoformat(timespec='seconds')} "
            f"({_humanise(age)} old) · {len(answer.claims)} claim(s) · "
            f"{'cached' if answer.from_cache else 'generated'} · {answer.latency_ms:.0f}ms[/dim]"
        )
    for contradiction in answer.contradictions:
        console.print(
            f"[yellow]changed:[/yellow] {contradiction.newer} supersedes {contradiction.older} ({contradiction.detail})"
        )
    if answer.stale_sources:
        error_console.print(f"[yellow]stale or unavailable sources: {', '.join(answer.stale_sources)}[/yellow]")


def _humanise(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    if seconds < 172800:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


# -- query ------------------------------------------------------------------------ #


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question.")],
    env: Env = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass the answer cache.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Answer a question from the live index."""
    settings = _settings(env, quiet=as_json)
    service = _build(settings)
    answer = service.ask(question, use_cache=not no_cache)
    if as_json:
        console.print_json(answer.model_dump_json())
        raise typer.Exit(0)
    _render_answer(answer)


@app.command()
def explain(
    question: Annotated[str, typer.Argument(help="The question.")],
    env: Env = None,
    limit: int = 8,
) -> None:
    """Show both rankings: similarity alone, and with freshness applied.

    The column that matters is `moved`: how many places freshness shifted a
    chunk. All zeros means the decay is not doing anything, which is either a
    corpus where everything is the same age or a half-life that needs tuning.
    """
    settings = _settings(env, quiet=True)
    service = _build(settings)
    rows = service.ranker.explain(question)[:limit]
    table = Table(title=f"ranking for {question!r}")
    table.add_column("#", justify="right")
    table.add_column("sim #", justify="right")
    table.add_column("moved", justify="right")
    table.add_column("locator")
    table.add_column("kind")
    table.add_column("age", justify="right")
    table.add_column("sim", justify="right")
    table.add_column("recency", justify="right")
    table.add_column("final", justify="right")
    for row in rows:
        moved = int(row["moved"])  # type: ignore[call-overload]
        marker = f"[green]+{moved}[/green]" if moved > 0 else (f"[red]{moved}[/red]" if moved < 0 else "0")
        table.add_row(
            str(row["rank"]),
            str(row["similarity_rank"]),
            marker,
            str(row["locator"]),
            str(row["kind"]),
            f"{float(row['age_hours']):.1f}h",  # type: ignore[arg-type]
            f"{float(row['similarity']):.3f}",  # type: ignore[arg-type]
            f"{float(row['recency_weight']):.3f}",  # type: ignore[arg-type]
            f"{float(row['final_score']):.4f}",  # type: ignore[arg-type]
        )
    console.print(table)


@app.command()
def freshness(env: Env = None) -> None:
    """Print the decay policy in the units an operator thinks in."""
    settings = _settings(env, quiet=True)
    service = _build(settings, seed=False)
    table = Table(title="time-decay policy")
    table.add_column("source kind")
    table.add_column("half-life", justify="right")
    table.add_column("weight 0.5 after", justify="right")
    table.add_column("weight 0.1 after", justify="right")
    for kind, half_life, half, tenth in service.policy.describe():
        table.add_row(kind, f"{half_life:.0f}h", half, tenth)
    console.print(table)
    console.print("[dim]Tuning these from observed change frequency: docs/OPERATIONS.md §3.[/dim]")


# -- ingest -------------------------------------------------------------------------- #


@app.command()
def publish(
    text: Annotated[str, typer.Argument(help="The event body.")],
    env: Env = None,
    title: str = "",
    source: str = "cli",
    kind: Annotated[str, typer.Option(help="news | events | wiki | reference")] = "news",
    doc_id: Annotated[str, typer.Option("--id", help="Document id; omit for a content-addressed one.")] = "",
    entities: Annotated[str, typer.Option(help="Comma-separated entity names.")] = "",
) -> None:
    """Publish an event straight onto the bus and index it."""
    from liverag.ingest.sources.webhook import to_document

    settings = _settings(env)
    service = _build(settings)
    payload = {
        "text": text,
        "title": title,
        "source": source,
        "kind": kind,
        "entities": [e.strip() for e in entities.split(",") if e.strip()],
    }
    if doc_id:
        payload["id"] = doc_id
    document = to_document(payload)
    started = time.perf_counter()
    service.publish(document)
    service.drain()
    console.print(
        f"[green]indexed[/green] {document.doc_id} in {(time.perf_counter() - started) * 1000:.0f}ms "
        f"({service.store.count()} chunks in the index)"
    )


@app.command()
def poll(env: Env = None, times: int = 1, interval: float = 0.0) -> None:
    """Run the polling connectors once (or N times) and index what changed."""
    settings = _settings(env)
    service = _build(settings)
    for attempt in range(times):
        changed = service.poll_sources()
        service.drain()
        console.print(f"poll {attempt + 1}: {changed} changed document(s), {service.store.count()} chunks")
        if interval and attempt + 1 < times:
            time.sleep(interval)


@app.command()
def ingest(
    env: Env = None,
    once: Annotated[bool, typer.Option("--once", help="Drain what is queued and exit.")] = False,
) -> None:
    """Run the ingestion worker."""
    settings = _settings(env)
    service = _build(settings, seed=False)
    if once:
        console.print(f"processed {service.drain()} event(s)")
        raise typer.Exit(0)
    console.print("[dim]consuming; ctrl-c to stop[/dim]")
    try:
        service.worker.run_forever()
    except KeyboardInterrupt:  # pragma: no cover
        console.print("stopped")


# -- operations ------------------------------------------------------------------------- #


@app.command()
def status(env: Env = None, as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Sources, queue, cache and index at a glance."""
    settings = _settings(env, quiet=True)
    service = _build(settings)
    health = service.health()
    if as_json:
        console.print_json(
            json.dumps(
                {
                    "ready": health.ready,
                    "chunks": health.chunks,
                    "documents": health.documents,
                    "queue_depth": health.queue_depth,
                    "pending": health.pending,
                    "dead_letters": health.dead_letters,
                    "cache": health.cache,
                    "sources": [s.dump() for s in health.sources],
                    "warnings": health.insecure,
                },
                default=str,
            )
        )
        raise typer.Exit(0)

    table = Table(title="sources")
    table.add_column("name")
    table.add_column("kind")
    table.add_column("health")
    table.add_column("since success", justify="right")
    table.add_column("items", justify="right")
    table.add_column("last error", overflow="fold")
    for source in health.sources:
        age = source.age_seconds()
        colour = "green" if source.health.value == "healthy" else "red"
        table.add_row(
            source.name,
            source.kind.value,
            f"[{colour}]{source.health.value}[/{colour}]",
            "—" if age is None else _humanise(age),
            str(source.items_ingested),
            source.last_error[:60],
        )
    console.print(table)
    console.print(
        f"index: {health.chunks} chunks / {health.documents} documents ({health.store}) · "
        f"queue: {health.queue_depth} waiting, {health.pending} in flight, {health.dead_letters} dead-lettered · "
        f"cache: {health.cache['entries']} entries, hit rate {float(health.cache['hit_rate']):.0%}"
    )
    for warning in health.insecure:
        error_console.print(f"[yellow]{warning}[/yellow]")


@app.command()
def dlq(env: Env = None, limit: int = 20) -> None:
    """Show what failed to ingest, and why."""
    settings = _settings(env, quiet=True)
    service = _build(settings, seed=False)
    parked = service.bus.dead_letters(limit)
    if not parked:
        console.print("[green]dead-letter queue is empty[/green]")
        raise typer.Exit(0)
    table = Table(title=f"{len(parked)} dead-lettered event(s)")
    table.add_column("id")
    table.add_column("source")
    table.add_column("document")
    table.add_column("attempts", justify="right")
    table.add_column("error", overflow="fold")
    for message_id, event in parked:
        table.add_row(
            message_id, event.document.source, event.document.doc_id, str(event.attempts), event.last_error[:90]
        )
    console.print(table)
    console.print("[dim]Fix the cause first, then `lr replay`. See docs/OPERATIONS.md §5.[/dim]")


@app.command()
def replay(env: Env = None, limit: int = 100) -> None:
    """Put dead-lettered events back on the bus after fixing the cause."""
    settings = _settings(env)
    service = _build(settings, seed=False)
    count = service.worker.replay_dead_letters(limit)
    processed = service.drain()
    console.print(f"replayed {count} event(s); {processed} processed")


@app.command()
def health(env: Env = None) -> None:
    """Exit non-zero if anything is wrong. Usable as a deploy check."""
    settings = _settings(env, quiet=True)
    service = _build(settings)
    status_ = service.health()
    console.print_json(
        json.dumps(
            {
                "ready": status_.ready,
                "chunks": status_.chunks,
                "degraded": status_.degraded,
                "dead_letters": status_.dead_letters,
                "warnings": status_.insecure,
            }
        )
    )
    if status_.insecure or not status_.ready:
        raise typer.Exit(1)


@app.command("eval")
def run_eval(
    env: Env = None,
    update_baseline: Annotated[bool, typer.Option("--update-baseline")] = False,
    report: Annotated[Path | None, typer.Option("--report")] = None,
) -> None:
    """Run the golden set and gate on the result."""
    from liverag.eval import harness

    settings = _settings(env, quiet=True)
    service = _build(settings, seed=False)
    baseline_path = settings.resolved_path(settings.eval.baseline_path)
    result = harness.run(service, settings, harness.load_baseline(baseline_path))

    table = Table(title="evaluation")
    table.add_column("metric", style="bold")
    table.add_column("value", justify="right")
    for key, value in result.metrics.items():
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    console.print(table)
    for line in result.failures:
        error_console.print(f"[red]FAIL[/red] {line}")
    for line in result.regressions:
        error_console.print(f"[red]REGRESSION[/red] {line}")
    gaps = [r.id for r in result.results if r.known_gap]
    if gaps:
        console.print(f"[yellow]known gaps (measured, not gated): {', '.join(gaps)}[/yellow]")

    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result.dump(), indent=2, default=str), encoding="utf-8")
        console.print(f"[dim]report written to {report}[/dim]")
    if update_baseline:
        harness.write_baseline(baseline_path, result)
        console.print(f"[dim]baseline written to {baseline_path}[/dim]")
    if not result.passed:
        raise typer.Exit(1)
    console.print("[green]GATE PASSED[/green]")


@app.command()
def demo(env: Env = None) -> None:
    """The live-update story end to end, in one process.

    Ask a question, publish a contradicting event, ask again, and show the
    answer change — with the timings, so "how long from publish to queryable"
    is a number on the screen rather than a claim in a README.
    """
    settings = _settings(env, quiet=True)
    service = _build(settings)
    question = "What is the status of the Helios rollout?"

    console.rule("[bold]1. Ask, before anything changes")
    _render_answer(service.ask(question))

    console.rule("[bold]2. Ask again — served from cache")
    second = service.ask(question)
    console.print(f"[dim]from_cache={second.from_cache} · {second.latency_ms:.1f}ms[/dim]")

    console.rule("[bold]3. Publish breaking news that reverses it")
    from liverag.ingest.sources.webhook import to_document

    document = to_document(
        {
            "id": "news-helios-resume",
            "source": "newsfeed",
            "kind": "news",
            "title": "Helios rollout resumes",
            "entities": ["Helios"],
            "text": (
                "The Helios billing migration has resumed after the reconciliation review completed. "
                "The Platform team confirmed cohorts two and three will be enabled this week."
            ),
        }
    )
    published_at = time.perf_counter()
    service.publish(document)
    service.drain()
    console.print(
        f"[green]queryable[/green] {(time.perf_counter() - published_at) * 1000:.0f}ms after publish "
        f"(event timestamp {document.published_at.isoformat(timespec='seconds')})"
    )

    console.rule("[bold]4. Ask again — the cache is gone and the answer changed")
    third = service.ask(question)
    _render_answer(third)
    console.print(f"[dim]from_cache={third.from_cache} (the cached entry cited a chunk that has since changed)[/dim]")

    console.rule("[bold]5. Why it ranked that way")
    for row in service.ranker.explain(question)[:5]:
        console.print(
            f"  #{row['rank']} (similarity #{row['similarity_rank']}) {row['locator']} "
            f"age={float(row['age_hours']):.1f}h sim={float(row['similarity']):.3f} "  # type: ignore[arg-type]
            f"recency={float(row['recency_weight']):.3f} final={float(row['final_score']):.4f}"  # type: ignore[arg-type]
        )

    console.rule("[bold]6. A source goes down")
    service.worker.record_failure("internal-wiki", SourceKind.WIKI, "ConnectError: connection refused")
    service.worker.record_failure("internal-wiki", SourceKind.WIKI, "ConnectError: connection refused")
    service.worker.record_failure("internal-wiki", SourceKind.WIKI, "ConnectError: connection refused")
    service.cache.clear()
    degraded = service.ask("What is the support email?")
    _render_answer(degraded)
    console.print("[dim]Still answering from last-known-good data, with the unavailable source named.[/dim]")
    console.print(f"\n[dim]as of {now().isoformat(timespec='seconds')}[/dim]")


@app.command()
def serve(env: Env = None, host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the HTTP API (including /dashboard and /ask/stream)."""
    import os

    import uvicorn

    settings = _settings(env)
    os.environ.setdefault("LIVE_ENV", settings.env)
    uvicorn.run("liverag.api.app:create_app", host=host, port=port, reload=reload, factory=True)


if __name__ == "__main__":  # pragma: no cover
    app()
