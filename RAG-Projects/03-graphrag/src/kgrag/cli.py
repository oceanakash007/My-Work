"""The `kg` command line.

Every subcommand here exists because an operator needs it during an incident,
not because it was easy to expose. In particular ``explain``, ``entity`` and
``merges`` are the tools for the question OPERATIONS.md says is asked most
often: "why did the graph say that?"
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from kgrag.eval import (
    check_thresholds,
    compare_to_baseline,
    load_baseline,
    run_eval,
    write_baseline,
)
from kgrag.ingest.incremental import IncrementalIngestor
from kgrag.logging_setup import configure_logging
from kgrag.models import RetrievalMode
from kgrag.resolve import EntityResolver, evaluate_resolver, load_labels
from kgrag.service import GraphRagService
from kgrag.settings import Settings, build_settings
from kgrag.telemetry import configure_tracing

app = typer.Typer(
    help="Build and query a GraphRAG knowledge graph.", no_args_is_help=True, add_completion=False
)
console = Console()


def _settings(quiet: bool = False) -> Settings:
    settings = build_settings()
    # Configuration happens HERE, once, at the entry point -- never at import
    # time in a module. A module-level `get_logger()` that configures on first
    # import locks in the level before this function has read `--quiet`, and
    # the flag then silently does nothing.
    configure_logging(
        "WARNING" if quiet else settings.observability.log_level,
        json_output=settings.observability.log_json,
    )
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    return settings


@app.command()
def build(
    corpus: Annotated[Path | None, typer.Option(help="Corpus directory.")] = None,
    save: Annotated[bool, typer.Option(help="Persist the graph and index.")] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Build the knowledge graph from a document corpus."""
    settings = _settings(quiet)
    service, result = GraphRagService.build(settings, corpus)

    table = Table(title="build", show_header=False, box=None)
    for label, value in (
        ("documents", result.stats and len(result.documents)),
        ("chunks", len(result.chunks)),
        ("entities", result.stats.entities),
        ("relations", result.stats.relations),
        ("isolated entities", result.stats.isolated_entities),
        ("mean degree", result.stats.mean_degree),
        ("density", result.stats.density),
        ("largest component", result.stats.largest_component),
        ("levels", result.stats.levels),
        ("communities", result.stats.communities),
        ("modularity", round(result.modularities[-1], 4) if result.modularities else 0.0),
        ("seconds", result.elapsed_seconds),
    ):
        table.add_row(str(label), str(value))
    console.print(table)

    if save:
        path = service.save()
        console.print(f"saved to [bold]{path}[/bold]")


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    mode: Annotated[str, typer.Option(help="auto | local | global | vector")] = "auto",
    show_context: Annotated[bool, typer.Option(help="Print the retrieved context.")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Ask a question."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    answer = service.answer(question, RetrievalMode(mode))

    if as_json:
        console.print_json(answer.model_dump_json())
        return

    console.print(
        f"[dim]mode={answer.mode.value} classifier={answer.decision.classifier} "
        f"confidence={answer.decision.confidence} units={len(answer.context_units)} "
        f"latency={answer.latency_ms}ms"
        + (f" [yellow]fell back: {answer.degraded_reason}[/yellow]" if answer.degraded else "")
        + "[/dim]\n"
    )
    console.print(answer.answer)
    if answer.decision.linked_entities:
        console.print(f"\n[dim]linked: {', '.join(answer.decision.linked_entities)}[/dim]")
    if show_context:
        console.print("\n[bold]context[/bold]")
        for index, unit in enumerate(answer.context_units, start=1):
            console.print(
                f"  [{index}] [cyan]{unit.kind}[/cyan] "
                f"({', '.join(unit.doc_ids) or '-'}) {unit.text[:200]}"
            )


@app.command()
def compare(
    question: Annotated[str, typer.Argument()],
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Answer the SAME question in local and global mode, side by side.

    The fastest way to develop an intuition for what the two modes are for,
    and the demonstration the README is built around.
    """
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    for mode in (RetrievalMode.LOCAL, RetrievalMode.GLOBAL):
        answer = service.answer(question, mode)
        console.rule(f"[bold]{mode.value.upper()}[/bold]")
        console.print(
            f"[dim]units={len(answer.context_units)} "
            f"kinds={sorted({u.kind for u in answer.context_units})} "
            f"documents={len(sorted({d for u in answer.context_units for d in u.doc_ids}))} "
            f"latency={answer.latency_ms}ms[/dim]\n"
        )
        console.print(answer.answer)
        console.print()


@app.command()
def ingest(
    paths: Annotated[list[Path], typer.Argument(help="Documents to ingest.")],
    recompute_at: Annotated[
        float, typer.Option(help="Recompute communities when staleness reaches this ratio.")
    ] = 0.10,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Incrementally add or update documents."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    ingestor = IncrementalIngestor(
        settings, service.store, service.index, service.embedder, service.model
    )
    report = ingestor.ingest_paths(list(paths), recompute_at)
    service.save()
    console.print(report.summary)
    if not report.communities_recomputed and report.staleness_after > 0:
        console.print(
            f"[yellow]community summaries are {report.staleness_after:.1%} stale; "
            "global search will not know about the newest entities until "
            "`kg recompute` runs[/yellow]"
        )


@app.command()
def recompute(quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False) -> None:
    """Recompute communities and regenerate summaries."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    ingestor = IncrementalIngestor(
        settings, service.store, service.index, service.embedder, service.model
    )
    written = ingestor.recompute_communities()
    service.save()
    console.print(f"recomputed; {written} summaries written")


@app.command()
def entity(
    name: Annotated[str, typer.Argument(help="Entity name or alias.")],
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Inspect one entity: provenance, aliases, neighbours, community.

    The first tool to reach for when a merge looks wrong. ``aliases`` shows
    what was merged in; ``documents`` shows where the evidence came from.
    """
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    from kgrag.retrieval.link import EntityLinker  # noqa: PLC0415 - CLI-only path

    links = EntityLinker(service.store, service.embedder).link(name, top_k=3, min_score=0.3)
    if not links:
        console.print(f"[red]no entity matching {name!r}[/red]")
        raise typer.Exit(1)

    found = links[0].entity
    console.print(f"[bold]{found.name}[/bold]  ({found.type.value})  id={found.entity_id}")
    console.print(f"  description : {found.description or '-'}")
    console.print(f"  aliases     : {', '.join(found.aliases) or '-'}")
    console.print(f"  support     : {found.support} mentions in {len(found.doc_ids)} documents")
    console.print(f"  documents   : {', '.join(sorted(found.doc_ids))}")
    console.print(f"  degree      : {service.store.degree(found.entity_id)}")
    for level in sorted({c.level for c in service.store.communities()}):
        community = service.store.community_of(found.entity_id, level)
        if community:
            console.print(
                f"  community L{level}: {community.title} "
                f"({community.size} entities, rank {community.rank})"
            )
    console.print("\n[bold]neighbours[/bold]")
    for relation, other in service.store.neighbours(found.entity_id)[:20]:
        neighbour = service.store.get_entity(other)
        direction = "->" if relation.subject_id == found.entity_id else "<-"
        console.print(
            f"  {direction} {relation.predicate:<28} {neighbour.name if neighbour else other} "
            f"[dim](support {relation.support}, docs {', '.join(sorted(relation.doc_ids))})[/dim]"
        )


@app.command()
def communities(
    level: Annotated[int, typer.Option(help="Hierarchy level.")] = 1,
    limit: Annotated[int, typer.Option()] = 20,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """List communities at one level of the hierarchy."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    found = sorted(service.store.communities(level), key=lambda c: -c.rank)[:limit]
    if not found:
        console.print(f"[yellow]no communities at level {level}[/yellow]")
        return
    table = Table(title=f"communities at level {level}")
    table.add_column("rank", justify="right")
    table.add_column("size", justify="right")
    table.add_column("title")
    table.add_column("summary")
    for community in found:
        table.add_row(
            f"{community.rank:.2f}",
            str(community.size),
            community.title[:40],
            (community.summary[:90] + "...")
            if community.summary
            else "[dim](not summarised)[/dim]",
        )
    console.print(table)


@app.command()
def merges(
    limit: Annotated[int, typer.Option()] = 40,
    rejected: Annotated[bool, typer.Option(help="Show rejected pairs instead.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = False,
) -> None:
    """Re-run entity resolution and show every merge decision with its reason.

    Rebuilds from the corpus rather than reading a stored log, because the
    question it answers -- "would this pair still merge with the current
    thresholds?" -- is about the settings in force now, not about the ones in
    force when the graph was built.
    """
    settings = _settings(quiet)
    _, result = GraphRagService.build(settings)
    report = result.resolution
    assert report is not None
    records = report.rejected if rejected else report.merges

    table = Table(title="rejected pairs" if rejected else "merge decisions")
    table.add_column("rule")
    table.add_column("score", justify="right")
    table.add_column("left")
    table.add_column("right")
    table.add_column("reason")
    for record in records[:limit]:
        table.add_row(
            record.rule, f"{record.score:.1f}", record.left, record.right, record.reason[:60]
        )
    console.print(table)
    console.print(
        f"[dim]{len(report.merges)} merges, {len(report.rejected)} rejections, "
        f"{report.candidate_pairs} candidate pairs considered[/dim]"
    )


@app.command("eval")
def run_evaluation(
    update_baseline: Annotated[
        bool, typer.Option(help="Overwrite the committed baseline.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True,
) -> None:
    """Run the golden set and the promotion gate."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    report = run_eval(service, settings, baseline_service=service)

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


@app.command("eval-resolution")
def eval_resolution(quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True) -> None:
    """Measure entity resolution against the labelled merge-decision set."""
    settings = _settings(quiet)
    from kgrag.embeddings import build_embedder  # noqa: PLC0415 - CLI-only path

    pairs = load_labels(settings.resolved_path(settings.eval.merge_labels_path))
    resolver = EntityResolver(settings.resolution, embedder=build_embedder(settings))
    evaluation = evaluate_resolver(resolver, pairs)
    console.print(evaluation.format_table())
    if evaluation.mistakes:
        console.print("\n[bold]mistakes[/bold]")
        for pair, rule, score in evaluation.mistakes:
            kind = "FALSE MERGE" if not pair.decision.should_merge else "MISSED MERGE"
            console.print(
                f"  [yellow]{kind}[/yellow] {pair.decision.left!r} / {pair.decision.right!r} "
                f"rule={rule} score={score:.1f} [{pair.decision.difficulty}] {pair.decision.note}"
            )
    if evaluation.overall.f1 < settings.eval.min_resolution_f1:
        console.print(
            f"\n[bold red]resolution F1 {evaluation.overall.f1:.3f} is below the threshold "
            f"{settings.eval.min_resolution_f1:.3f}[/bold red]"
        )
        raise typer.Exit(1)


@app.command()
def stats(quiet: Annotated[bool, typer.Option("--quiet", "-q")] = True) -> None:
    """Graph health at a glance."""
    settings = _settings(quiet)
    service = GraphRagService.load(settings)
    health = service.health()
    table = Table(show_header=False, box=None)
    for label, value in (
        ("ready", health.ready),
        ("entities", health.stats.entities),
        ("relations", health.stats.relations),
        ("isolated entities", health.stats.isolated_entities),
        ("mean degree", health.stats.mean_degree),
        ("density", health.stats.density),
        ("largest component", health.stats.largest_component),
        ("communities", health.stats.communities),
        ("levels", health.stats.levels),
        ("chunks indexed", health.chunk_index),
        ("embedder", health.embedder),
        ("generator", health.generator),
        ("extractor", health.extractor),
    ):
        table.add_row(str(label), str(value))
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
        "kgrag.api.app:create_app",
        host=host,
        port=port,
        factory=True,
        log_level=settings.observability.log_level.lower(),
    )


if __name__ == "__main__":  # pragma: no cover
    app()
