"""The `dr` command line.

Every subcommand is something an operator does during the life of a corpus:
ingest it, ask it questions, delete from it and confirm the deletion, re-embed
it without downtime, generate a bigger one to see where it breaks, and measure
how it behaves when it is busy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from docrag.eval.harness import check_thresholds, compare_to_baseline, load_baseline, run_eval, write_baseline
from docrag.logging_setup import configure_logging
from docrag.models import DocType, SearchFilter
from docrag.service import DocRagService
from docrag.settings import Settings, build_settings
from docrag.telemetry import configure_tracing

app = typer.Typer(
    help="Multi-document RAG over a Qdrant collection.", no_args_is_help=True, add_completion=False
)
console = Console()


def _settings(quiet: bool = False) -> Settings:
    settings = build_settings()
    # Configured HERE, once, at the entry point -- never at import time. A
    # module-level configure-on-import locks in the level before `--quiet`
    # has been read, and the flag silently does nothing.
    configure_logging(
        "WARNING" if quiet else settings.observability.log_level, settings.observability.log_json
    )
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    return settings


def _filter(
    doc_type: list[str],
    doc_id: list[str],
    department: list[str],
    counterparty: list[str],
    year_from: int | None,
    year_to: int | None,
    tag: list[str],
    include_duplicates: bool,
) -> SearchFilter:
    return SearchFilter(
        doc_types=[DocType(t) for t in doc_type],
        doc_ids=doc_id,
        departments=department,
        counterparties=counterparty,
        year_from=year_from,
        year_to=year_to,
        tags=tag,
        include_duplicates=include_duplicates,
    )


# --------------------------------------------------------------------------- #
# ingest / delete
# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus directory (default: settings.corpus_dir).")
    ] = None,
    rebuild: Annotated[bool, typer.Option(help="Forget the manifest and re-ingest everything.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Ingest a directory of documents. Idempotent: unchanged documents are skipped."""
    settings = _settings(quiet)
    if rebuild:
        manifest_path = settings.resolved_path(settings.manifest_path)
        if manifest_path.exists():
            manifest_path.unlink()
            console.print(f"manifest removed: {manifest_path}")
    service = DocRagService.open(settings)
    if rebuild and service.store.live_collection():
        # A rebuild replaces the live collection's contents document by
        # document; the manifest is gone so every document is "new", and
        # the delete-before-insert path removes the previous points.
        for doc_id in sorted({str(p["doc_id"]) for p in service.store.scroll() if p.get("doc_id")}):
            service.store.delete_document(doc_id)
    report = service.ingest_directory(corpus)
    table = Table(title="ingest", box=None)
    table.add_column("document")
    table.add_column("outcome")
    table.add_column("parents", justify="right")
    table.add_column("children", justify="right")
    table.add_column("duplicates", justify="right")
    for r in report.records:
        table.add_row(r.doc_id, r.outcome.value, str(r.parents), str(r.children), str(r.duplicates))
    console.print(table)
    console.print(report.summary)
    stats = service.pipeline.dedup.stats
    console.print(
        f"dedup: {stats.considered} considered, {stats.flagged} flagged, {stats.vetoed_by_digits} vetoed by digits, "
        f"{stats.families} families, largest {stats.largest_family}"
    )


@app.command()
def delete(
    doc_ids: Annotated[list[str], typer.Argument(help="Document ids to delete.")],
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Delete documents and confirm nothing of them remains."""
    settings = _settings(quiet)
    service = DocRagService.open(settings)
    report = service.delete(doc_ids)
    failed = False
    for r in report.records:
        if r.outcome.value != "deleted":
            console.print(f"{r.doc_id}: {r.outcome.value} -- {r.error}")
            continue
        purged = service.pipeline.confirm_purged(r.doc_id)
        failed = failed or not purged
        mark = "[green]purged[/green]" if purged else "[red]NOT PURGED[/red]"
        console.print(f"{r.doc_id}: deleted ({r.children} points) {mark}")
    if failed:
        raise typer.Exit(1)


# --------------------------------------------------------------------------- #
# query
# --------------------------------------------------------------------------- #


@app.command()
def query(
    question: Annotated[str, typer.Argument()],
    doc_type: Annotated[list[str], typer.Option("--doc-type", help="contract|policy|report|memo|other")] = [],  # noqa: B006
    doc_id: Annotated[list[str], typer.Option("--doc-id")] = [],  # noqa: B006
    department: Annotated[list[str], typer.Option("--department")] = [],  # noqa: B006
    counterparty: Annotated[list[str], typer.Option("--counterparty")] = [],  # noqa: B006
    year_from: Annotated[int | None, typer.Option("--year-from")] = None,
    year_to: Annotated[int | None, typer.Option("--year-to")] = None,
    tag: Annotated[list[str], typer.Option("--tag")] = [],  # noqa: B006
    include_duplicates: Annotated[
        bool, typer.Option(help="Do not collapse near-duplicate families.")
    ] = False,
    decompose: Annotated[
        bool | None, typer.Option("--decompose/--no-decompose", help="Force decomposition on or off.")
    ] = None,
    max_per_document: Annotated[int | None, typer.Option(help="Override the diversity cap.")] = None,
    sources: Annotated[bool, typer.Option(help="Show retrieved sources.")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Ask a question, optionally scoped by metadata filters."""
    settings = _settings(quiet)
    service = DocRagService.open(settings)
    flt = _filter(doc_type, doc_id, department, counterparty, year_from, year_to, tag, include_duplicates)
    answer = service.answer(question, flt, decompose=decompose, max_per_document=max_per_document)
    if as_json:
        console.print_json(
            json.dumps(answer.model_dump(mode="json", exclude={"groups", "sub_answers"}), default=str)
        )
        return
    # Locators are "[doc § heading]" and Rich would read them as markup.
    console.print(escape(answer.answer) + "\n")
    console.print(
        f"strategy={answer.decomposition.strategy} sub_questions={len(answer.decomposition.sub_questions)} "
        f"cited={answer.cited_documents} abstained={answer.abstained} degraded={answer.degraded} "
        f"latency={answer.latency_ms}ms"
    )
    t = answer.trace
    console.print(
        f"retrieval: candidates={t.candidates} after_collapse={t.after_dedup_collapse} after_diversity={t.after_diversity} "
        f"reranked={t.reranked} duplicates_suppressed={t.duplicates_suppressed} cap_hits={t.per_document_cap_hits}"
    )
    if sources:
        table = Table(title="sources", box=None)
        table.add_column("locator")
        table.add_column("score", justify="right")
        table.add_column("dup")
        table.add_column("excerpt")
        for group in answer.groups:
            for hit in group.hits:
                table.add_row(
                    escape(hit.locator),
                    f"{hit.score:.3f}",
                    "yes" if hit.child.is_duplicate else "",
                    escape(hit.child.text[:90].replace("\n", " ")),
                )
        console.print(table)


# --------------------------------------------------------------------------- #
# migration
# --------------------------------------------------------------------------- #


@app.command()
def migrate(
    dim: Annotated[int | None, typer.Option(help="New embedding dimension (hashing embedder).")] = None,
    provider: Annotated[str | None, typer.Option(help="New embedding provider: hashing|openai.")] = None,
    model: Annotated[str | None, typer.Option(help="New embedding model name (API providers).")] = None,
    retire: Annotated[bool, typer.Option(help="Delete the old collection after the swap.")] = False,
    min_overlap: Annotated[
        float, typer.Option(help="Verification: minimum mean top-10 document overlap.")
    ] = 0.3,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Re-embed the live collection into a new one and swap the alias with zero downtime.

    Runs the whole runbook in one process: create target, dual-write, backfill,
    verify, swap. Between backfill and swap the alias still serves the old
    collection; after the swap, the old one is retained for rollback unless
    --retire is given. The configured embedder must then be updated to match,
    or the next `dr` command will refuse to serve a collection built with a
    different embedder -- which is the check working.
    """
    from docrag.embeddings import build_embedder  # noqa: PLC0415
    from docrag.eval.harness import load_golden  # noqa: PLC0415
    from docrag.store.migration import Migration  # noqa: PLC0415

    settings = _settings(quiet)
    service = DocRagService.open(settings)
    overrides: dict[str, object] = {}
    if dim is not None:
        overrides["embedding_dim"] = dim
    if provider is not None:
        overrides["embedding_provider"] = provider
    if model is not None:
        overrides["embedding_model"] = model
    if not overrides:
        console.print("[red]nothing to migrate to: give --dim, --provider or --model[/red]")
        raise typer.Exit(2)
    new_settings = settings.model_copy(update=overrides)
    new_embedder = build_embedder(new_settings)
    if new_embedder.fingerprint == service.embedder.fingerprint:
        console.print("[red]the new embedder is the same as the current one[/red]")
        raise typer.Exit(2)

    migration = Migration(service.store, new_embedder, batch=settings.store.upload_batch)
    service.dual_writer = migration.begin()
    console.print(
        f"target created: {migration.status.target} (source {migration.status.source}, {migration.status.source_points} points)"
    )
    done = migration.backfill()
    console.print(f"backfilled {done} points")
    texts = [
        e.question
        for e in load_golden(settings.resolved_path(settings.eval.golden_path))
        if not e.must_abstain
    ][:20]
    ok = migration.verify_texts(service.embedder, texts, min_overlap=min_overlap)
    console.print(f"verification: {migration.status.verification}")
    if not ok:
        console.print(
            "[bold red]verification failed; alias unchanged, target retained for inspection[/bold red]"
        )
        raise typer.Exit(1)
    migration.swap()
    service.dual_writer = None
    service.manifest.embedder = new_embedder.fingerprint
    service.manifest.collection = migration.status.target
    service.save()
    console.print(
        f"[green]alias now points at {migration.status.target}[/green] ({migration.status.seconds}s)"
    )
    if retire:
        migration.retire_source()
        console.print(f"source {migration.status.source} deleted")
    console.print(
        "[yellow]update the configured embedder to match "
        f"({', '.join(f'{k}={v}' for k, v in overrides.items())}) before the next command[/yellow]"
    )


# --------------------------------------------------------------------------- #
# scale
# --------------------------------------------------------------------------- #


@app.command()
def synth(
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data/synthetic"),
    chunks: Annotated[int | None, typer.Option(help="Target number of child chunks.")] = None,
    contracts: Annotated[int, typer.Option()] = 100,
    policies: Annotated[int, typer.Option()] = 10,
    reports: Annotated[int, typer.Option()] = 10,
    seed: Annotated[int, typer.Option()] = 7,
) -> None:
    """Generate a synthetic corpus with repeated boilerplate and distinct material terms."""
    from docrag.corpus.generator import SynthPlan, generate, plan_for_chunks  # noqa: PLC0415

    plan = plan_for_chunks(chunks) if chunks else SynthPlan(contracts, policies, reports)
    written = generate(out, plan, seed)
    console.print(f"wrote {written} documents to {out} (estimated {plan.estimated_children} children)")


@app.command()
def loadtest(
    requests: Annotated[int, typer.Option(help="Requests per concurrency level.")] = 200,
    workers: Annotated[str, typer.Option(help="Comma-separated concurrency levels.")] = "1,4,8,16",
    out: Annotated[Path | None, typer.Option(help="Write the JSON report here.")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Latency percentiles under concurrency against whatever is currently ingested."""
    from docrag.bench.loadtest import run, save  # noqa: PLC0415

    settings = _settings(quiet)
    service = DocRagService.open(settings)
    levels = tuple(int(x) for x in workers.split(",") if x.strip())
    report = run(service, requests_per_level=requests, worker_levels=levels)
    console.print(
        f"corpus: {report.documents} documents, {report.points} points, backend={report.backend}, embedder={report.embedder}"
    )
    for kind, p in report.single_query.items():
        console.print(f"single-query {kind}: p50={p.p50_ms}ms p95={p.p95_ms}ms p99={p.p99_ms}ms (n={p.n})")
    console.print(report.markdown_table())
    for note in report.notes:
        console.print(f"  note: {note}")
    if out:
        save(report, out)
        console.print(f"report written: {out}")


# --------------------------------------------------------------------------- #
# quality / health
# --------------------------------------------------------------------------- #


@app.command("eval")
def run_evaluation(
    update_baseline: Annotated[bool, typer.Option(help="Overwrite the committed baseline.")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Run the golden set and the promotion gate."""
    settings = _settings(quiet)
    service = DocRagService.open(settings)
    # Idempotent: unchanged documents are skipped, so this is free on a
    # populated store and it is what makes `dr eval` self-contained on an
    # empty one (CI, the test environment's in-memory store).
    service.ingest_directory()
    report = run_eval(service, settings)
    if as_json:
        console.print_json(json.dumps(report.to_dict()))
    else:
        console.print(report.format_table())
    failures = check_thresholds(report, settings)
    baseline_path = settings.resolved_path(settings.eval.baseline_path)
    regressions = compare_to_baseline(
        report, load_baseline(baseline_path), settings.eval.regression_tolerance
    )
    for failure in (*failures, *regressions, *report.failures):
        console.print(f"  [red]{failure}[/red]")
    if update_baseline:
        write_baseline(report, baseline_path)
        console.print(f"baseline updated: {baseline_path}")
        return
    if failures or regressions:
        console.print("\n[bold red]GATE FAILED[/bold red]")
        raise typer.Exit(1)
    console.print("\n[bold green]GATE PASSED[/bold green]")


@app.command("dedup-report")
def dedup_report(
    top: Annotated[int, typer.Option(help="Families to show.")] = 15,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Near-duplicate families in the live collection, largest first."""
    settings = _settings(quiet)
    service = DocRagService.open(settings)
    families: dict[str, list[dict[str, object]]] = {}
    canonical_text: dict[str, str] = {}
    for payload in service.store.scroll():
        if payload.get("duplicate_of"):
            families.setdefault(str(payload["duplicate_of"]), []).append(payload)
        else:
            canonical_text[str(payload["child_id"])] = str(payload.get("text", ""))
    stale = [cid for cid in families if cid not in canonical_text]
    table = Table(title=f"duplicate families ({len(families)})", box=None)
    table.add_column("size", justify="right")
    table.add_column("canonical")
    table.add_column("documents")
    table.add_column("text")
    for cid, members in sorted(families.items(), key=lambda kv: -len(kv[1]))[:top]:
        docs = sorted({str(m["doc_id"]) for m in members})
        table.add_row(
            str(len(members) + 1),
            cid,
            ", ".join(docs[:4]) + (" …" if len(docs) > 4 else ""),
            canonical_text.get(cid, "<missing>")[:70].replace("\n", " "),
        )
    console.print(table)
    if stale:
        console.print(
            f"[red]{len(stale)} families point at a canonical that no longer exists (stale duplicate pointers): {stale[:5]}[/red]"
        )
        console.print("run `dr ingest --rebuild` to re-elect canonicals")
        raise typer.Exit(1)


@app.command()
def stats(quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True) -> None:
    """Collection health at a glance."""
    settings = _settings(quiet)
    service = DocRagService.open(settings)
    health = service.health()
    table = Table(show_header=False, box=None)
    rows: list[tuple[str, object]] = [
        ("ready", health.ready),
        ("live collection", health.live),
        ("collections", ", ".join(health.collections)),
        ("documents", health.documents),
        ("points", health.stats.points if health.stats else 0),
        ("duplicates flagged", health.stats.duplicates if health.stats else 0),
        ("embedder", health.embedder),
        ("generator", health.generator),
        ("reranker", health.reranker),
    ]
    for label, value in rows:
        table.add_row(label, str(value))
    console.print(table)
    for problem in health.insecure:
        console.print(f"[yellow]INSECURE: {problem}[/yellow]")


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Run the HTTP service."""
    import uvicorn  # noqa: PLC0415 - server-only dependency

    settings = _settings()
    uvicorn.run(
        "docrag.api.app:create_app",
        host=host,
        port=port,
        factory=True,
        log_level=settings.observability.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    app()
