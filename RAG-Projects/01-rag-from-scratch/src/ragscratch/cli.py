"""Typer CLI. Same code path as the API — one service, two front doors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from ragscratch.eval.harness import evaluate, load_golden_set, write_report
from ragscratch.eval.ragas_bridge import compare, run_ragas
from ragscratch.index.store import IndexFingerprintMismatch
from ragscratch.logging_setup import configure_logging, set_request_id
from ragscratch.models import RetrievalMode
from ragscratch.service import RagService
from ragscratch.settings import build_settings
from ragscratch.telemetry import configure_tracing

app = typer.Typer(
    name="rag",
    help="A from-scratch, production-grade RAG system. No orchestration frameworks.",
    no_args_is_help=True,
    add_completion=False,
)


def _boot(env: str | None, quiet: bool = False) -> RagService:
    settings = build_settings(env)
    configure_logging(
        "ERROR" if quiet else settings.observability.log_level, settings.observability.log_json
    )
    configure_tracing(
        settings.observability.service_name,
        settings.observability.otel_exporter,
        settings.observability.otel_endpoint,
    )
    set_request_id()
    try:
        return RagService(settings)
    except IndexFingerprintMismatch as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc


# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    path: str = typer.Argument("data", help="File or directory to ingest."),
    force: bool = typer.Option(False, "--force", help="Re-embed even if unchanged."),
    env: str | None = typer.Option(None, "--env", help="dev | staging | prod | test"),
) -> None:
    """Index documents."""
    service = _boot(env)
    try:
        result = service.ingest_path(path, force=force)
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        service.close()

    typer.secho(
        f"indexed {result.documents_indexed}/{result.documents_seen} documents "
        f"({result.documents_skipped_unchanged} unchanged), "
        f"{result.chunks_added} chunks in {result.duration_ms:.0f} ms",
        fg=typer.colors.GREEN,
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="The question to answer."),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    mode: RetrievalMode = typer.Option(RetrievalMode.HYBRID, "--mode", "-m"),
    stream: bool = typer.Option(True, "--stream/--no-stream"),
    show_json: bool = typer.Option(False, "--json", help="Emit the full Answer object as JSON."),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Ask a question."""
    service = _boot(env, quiet=True)
    try:
        if stream and not show_json:
            streamed = service.generator.answer_stream(question, top_k=top_k, mode=mode)
            for delta in streamed.deltas:
                sys.stdout.write(delta)
                sys.stdout.flush()
            sys.stdout.write("\n")
            answer = streamed.final()
        else:
            answer = service.generator.answer(question, top_k=top_k, mode=mode)
            if show_json:
                typer.echo(answer.model_dump_json(indent=2))
                return
            typer.echo(answer.text)

        if answer.citations:
            typer.secho("\nSources:", fg=typer.colors.CYAN, bold=True)
            for citation in answer.citations:
                pages = (
                    f"p.{citation.page_start}"
                    if citation.page_start == citation.page_end
                    else f"pp.{citation.page_start}-{citation.page_end}"
                )
                name = Path(citation.source_path).name
                typer.echo(
                    f"  [{citation.marker}] {name} ({pages}, lines "
                    f"{citation.line_start}-{citation.line_end})  score={citation.score:.4f}"
                )

        diagnostics = answer.diagnostics
        typer.secho(
            f"\n{diagnostics.dense_candidates} dense + {diagnostics.lexical_candidates} lexical "
            f"-> {diagnostics.fused_candidates} fused -> {len(answer.citations)} cited"
            f"{'  [reranked]' if diagnostics.reranker_used else ''}"
            f"{'  [LOW CONFIDENCE]' if diagnostics.low_confidence else ''}"
            f"  {diagnostics.latency_ms.get('total_ms', 0):.0f} ms",
            fg=typer.colors.BRIGHT_BLACK,
        )
    finally:
        service.close()


@app.command()
def explain(
    question: str = typer.Argument(...),
    chunk_id: str = typer.Argument(...),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Show why a specific chunk scored the way it did."""
    service = _boot(env, quiet=True)
    try:
        typer.echo(json.dumps(service.retriever.explain(question, chunk_id), indent=2))
    finally:
        service.close()


@app.command("eval")
def run_eval(
    golden: Path | None = typer.Option(None, "--golden", help="Path to the golden set YAML."),
    report: Path | None = typer.Option(None, "--report", help="Where to write the report."),
    judge: str | None = typer.Option(None, "--judge", help="builtin | llm"),
    with_ragas: bool = typer.Option(False, "--with-ragas", help="Also run RAGAS as a cross-check."),
    fail_under: bool = typer.Option(
        True, "--fail-under/--no-fail-under", help="Exit 1 on threshold breach."
    ),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Run the golden-set evaluation and gate on the configured thresholds."""
    service = _boot(env, quiet=True)
    try:
        settings = service.settings
        if judge:
            settings.eval.judge = judge  # type: ignore[assignment]

        golden_path = settings.resolved_path(golden or settings.eval.golden_path)
        report_path = settings.resolved_path(report or settings.eval.report_path)

        examples = load_golden_set(golden_path)
        result = evaluate(service, examples)
        write_report(result, report_path)

        typer.secho(f"\nGolden set: {result.n_examples} examples, judge={result.judge}", bold=True)
        for metric, threshold in result.thresholds.items():
            value = getattr(result, metric)
            ok = value >= threshold
            typer.secho(
                f"  {metric:<20} {value:.3f}  (threshold {threshold:.2f})  {'PASS' if ok else 'FAIL'}",
                fg=typer.colors.GREEN if ok else typer.colors.RED,
            )
        typer.echo(f"  {'source_hit_rate':<20} {result.source_hit_rate:.3f}")
        typer.echo(f"\nreport: {report_path}  |  {report_path.with_suffix('.md')}")

        if with_ragas:
            ragas_scores = run_ragas(service, examples)
            if ragas_scores is None:
                typer.secho("RAGAS unavailable — skipped.", fg=typer.colors.YELLOW)
            else:
                typer.secho("\nRAGAS cross-check:", bold=True)
                for key, value in ragas_scores.items():
                    typer.echo(f"  {key:<20} {value:.3f}")
                for warning in compare(
                    {
                        "faithfulness": result.faithfulness,
                        "answer_relevancy": result.answer_relevancy,
                        "context_precision": result.context_precision,
                        "context_recall": result.context_recall,
                    },
                    ragas_scores,
                ):
                    typer.secho(f"  judge disagreement: {warning}", fg=typer.colors.YELLOW)

        if fail_under and not result.passed:
            typer.secho("\nEval gate FAILED:", fg=typer.colors.RED, bold=True)
            for failure in result.failures:
                typer.secho(f"  - {failure}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
    finally:
        service.close()


@app.command()
def stats(env: str | None = typer.Option(None, "--env")) -> None:
    """Index statistics and health."""
    service = _boot(env, quiet=True)
    try:
        ok, detail = service.health()
        typer.secho(
            f"status: {'ok' if ok else 'DEGRADED'}",
            fg=typer.colors.GREEN if ok else typer.colors.YELLOW,
            bold=True,
        )
        typer.echo(f"env:              {service.settings.env}")
        typer.echo(f"documents:        {service.store.document_count()}")
        typer.echo(f"chunks:           {service.store.count()}")
        typer.echo(
            f"vectors:          {service.vector_index.size} ({service.vector_index.backend})"
        )
        typer.echo(f"bm25 docs:        {service.bm25_index.size}")
        typer.echo(f"bm25 vocabulary:  {len(service.bm25_index.postings)}")
        typer.echo(f"avg doc length:   {service.bm25_index.avgdl:.1f} tokens")
        typer.echo(f"embedding:        {service.embedder.fingerprint}")
        typer.echo(f"llm:              {service.llm.name}:{service.llm.model}")
        typer.echo(
            f"reranker:         {service.reranker.name} (available={service.reranker.available})"
        )
        typer.echo(
            f"chunking:         {service.settings.chunking.strategy.value} "
            f"size={service.settings.chunking.chunk_size} overlap={service.settings.chunking.chunk_overlap}"
        )
        typer.echo(f"manifest:         {service.manifest.manifest_id}")
        for line in detail:
            typer.secho(f"  - {line}", fg=typer.colors.YELLOW)
    finally:
        service.close()


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the HTTP service."""
    import uvicorn  # noqa: PLC0415

    uvicorn.run("ragscratch.api.app:app", host=host, port=port, reload=reload, log_config=None)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
