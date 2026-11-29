"""The command line.

Every command runs the same pipeline the HTTP API runs. `mr parse` is the
exception in spirit: it exists to *show* the difference between layout-aware and
naive extraction on a real page, because that difference is the argument for
half this repository and an argument nobody can see is a claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table as RichTable

from multirag.models import Modality
from multirag.service import MultimodalService

app = typer.Typer(add_completion=False, help="Multimodal RAG over text, tables and images.")
console = Console()

EnvOption = Annotated[str, typer.Option("--env", help="configuration environment: dev, test, staging, prod")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]


def _service(env: str, ingest: bool = True) -> MultimodalService:
    try:
        return MultimodalService.build(env, ingest=ingest)
    except (RuntimeError, FileNotFoundError) as exc:
        # Without this the wheel-in-a-container case prints a traceback whose
        # top frame is a glob returning nothing.
        console.print(f"[red]cannot start:[/red] {exc}")
        raise typer.Exit(code=1) from exc


# --------------------------------------------------------------------------- #
# asking
# --------------------------------------------------------------------------- #


@app.command()
def ask(
    question: str,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
    show_images: Annotated[bool, typer.Option("--images", help="print the paths of retrieved figures")] = True,
) -> None:
    """Answer a question over the indexed documents."""
    service = _service(env)
    answer = service.answer(question)
    if as_json:
        console.print_json(json.dumps(answer.dump()))
        return

    console.print(f"[bold]{answer.text}[/bold]\n")
    table = RichTable(title="evidence")
    table.add_column("rank")
    table.add_column("modality")
    table.add_column("source")
    table.add_column("matched on")
    table.add_column("scores")
    for item in answer.retrieved[:8]:
        scores = f"text {item.text_score:.2f} / image {item.image_score:.2f}"
        if item.rerank_score is not None:
            scores += f" / rerank {item.rerank_score:.2f}"
        table.add_row(
            str(item.rank),
            item.chunk.modality.value,
            f"{item.chunk.label or item.chunk.citation} p{item.chunk.page} ({item.chunk.doc_id})",
            item.matched_on,
            scores,
        )
    console.print(table)
    console.print(
        f"visual grounding: {'yes' if answer.visual else 'no'} — cited {', '.join(answer.modalities) or 'nothing'}"
    )
    if show_images:
        for citation in answer.citations:
            if citation.image_path:
                console.print(f"  image: {citation.image_path}")
    for degradation in answer.degradations:
        console.print(
            f"[yellow]degraded[/yellow] at {degradation.stage}: {degradation.reason} -> {degradation.fell_back_to}"
        )


@app.command()
def search(question: str, env: EnvOption = "dev", top_k: int = 8, as_json: JsonOption = False) -> None:
    """Retrieval without generation — the cheap way to debug a bad answer."""
    service = _service(env)
    results = service.search(question, top_k)
    if as_json:
        console.print_json(json.dumps([item.dump() for item in results]))
        return
    for item in results:
        console.print(
            f"  [{item.rank}] {item.chunk.modality.value:<7} {item.chunk.label or item.chunk.citation:<28} "
            f"matched={item.matched_on:<8} text={item.text_score:.3f} image={item.image_score:.3f} "
            f"{item.chunk.text[:70]!r}"
        )


@app.command()
def explain(question: str, env: EnvOption = "dev", figure_id: str = "") -> None:
    """Why a figure matched: the joint-space dimensions that contributed."""
    service = _service(env)
    payload = service.explain(question, figure_id)
    for row in cast("list[dict[str, Any]]", payload["results"]):
        console.print(
            f"  [{row['rank']}] {row['modality']:<7} {row['label']:<28} matched={row['matched_on']:<8} "
            f"text={row['text_score']:.3f} image={row['image_score']:.3f}"
        )
    dimensions = cast("list[tuple[str, float]]", payload.get("joint_dimensions") or [])
    if dimensions:
        console.print("\njoint-space dimensions that matched:")
        for name, value in dimensions:
            console.print(f"  {name:<18} {value:.4f}")


# --------------------------------------------------------------------------- #
# inspecting the parse
# --------------------------------------------------------------------------- #


@app.command()
def parse(
    pdf: Annotated[Path, typer.Argument(help="a PDF to parse")],
    env: EnvOption = "dev",
    page: int = 1,
    compare: Annotated[bool, typer.Option("--compare", help="show naive linear extraction beside it")] = True,
) -> None:
    """Show how a page parses — and what naive extraction does to it."""
    from multirag.ingest.pipeline import parse_layout, parse_linear  # noqa: PLC0415

    service = _service(env, ingest=False)
    document = parse_layout(pdf, service.settings)
    console.rule(f"layout-aware — {pdf.name} page {page}")
    for block in document.page_blocks(page):
        console.print(f"  [{block.kind.value:<7}] col={block.column} {block.text[:100]!r}")
    console.print(
        f"\n  {len(document.tables)} table(s), {len(document.figures)} figure(s); "
        f"captions: {[figure.label for figure in document.figures]}"
    )
    if compare:
        console.rule("naive linear extraction")
        naive = parse_linear(pdf, service.settings)
        console.print(naive.reading_order_text(page)[:700])


@app.command()
def figures(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Every extracted figure, its caption, and what was read from its pixels."""
    service = _service(env)
    rows = [
        {
            "label": figure.label,
            "doc": figure.doc_id,
            "page": figure.page,
            "caption": figure.caption,
            "chart": figure.series.kind.value if figure.series else "unread",
            "confidence": figure.series.confidence if figure.series else 0.0,
            "description": figure.description,
            "image": figure.image_path,
        }
        for figure in service.index.figures.values()
    ]
    if as_json:
        console.print_json(json.dumps(rows))
        return
    table = RichTable(title="figures")
    for column in ("label", "document", "page", "chart", "conf", "caption"):
        table.add_column(column)
    for row in rows:
        table.add_row(
            str(row["label"]),
            str(row["doc"]),
            str(row["page"]),
            str(row["chart"]),
            f"{float(row['confidence']):.2f}",
            str(row["caption"])[:46],
        )
    console.print(table)


@app.command()
def tables(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Every extracted table, as structured rows — not flattened text."""
    service = _service(env)
    if as_json:
        console.print_json(json.dumps([table.dump() for table in service.index.tables.values()]))
        return
    for table in service.index.tables.values():
        console.print(
            f"\n[bold]{table.doc_id} p{table.page}[/bold] — {table.shape[0]}x{table.shape[1]}, "
            f"extracted by {table.extraction}"
            + (f", {len(table.merged_cells)} merged cell(s)" if table.merged_cells else "")
        )
        rich = RichTable(show_header=bool(table.header))
        for name in table.header or [f"col {index + 1}" for index in range(table.shape[1])]:
            rich.add_column(name)
        for row in table.rows:
            rich.add_row(*row)
        console.print(rich)


# --------------------------------------------------------------------------- #
# operations
# --------------------------------------------------------------------------- #


@app.command()
def ingest(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Parse the corpus and report what came out of it."""
    service = _service(env)
    payload = service.report.dump()
    if as_json:
        console.print_json(json.dumps(payload))
        return
    for key, value in payload.items():
        if key != "notes":
            console.print(f"{key}: {value}")
    for note in service.report.notes:
        console.print(f"[yellow]note[/yellow]: {note}")


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration and index state."""
    service = _service(env)
    payload = service.status()
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return
    for key, value in payload.items():
        console.print(f"{key}: {value}")


@app.command()
def health(env: EnvOption = "dev") -> None:
    """Exit non-zero if this configuration must not be deployed."""
    service = _service(env)
    problems = service.health()
    if not problems:
        console.print(f"[green]healthy[/green] ({service.settings.env})")
        return
    console.print(f"[red]unhealthy[/red] ({service.settings.env})")
    for problem in problems:
        console.print(f"  - {problem}")
    raise typer.Exit(code=1)


@app.command(name="eval")
def eval_command(
    env: EnvOption = "test",
    as_json: JsonOption = False,
    baseline: Annotated[bool, typer.Option("--write-baseline", help="record these scores as the new baseline")] = False,
) -> None:
    """Run the golden set and apply the quality gate."""
    service = _service(env)
    from multirag.eval.harness import run_eval, write_baseline  # noqa: PLC0415

    result = run_eval(service)
    if as_json:
        console.print_json(json.dumps(result.dump()))
    else:
        console.print(result.render())
    if baseline:
        console.print(f"baseline written to {write_baseline(service.settings, result)}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def demo(env: EnvOption = "test") -> None:
    """The story the README tells, executed.

    Parse, show what naive extraction would have done instead, read a chart
    from its pixels, answer a question that only the chart can answer, and show
    the same system degrading to text when the vision model is taken away.
    """
    service = _service(env)
    console.rule("1. what was parsed")
    report = service.report.dump()
    console.print(
        f"  {report['documents']} documents, {report['pages']} pages, {report['blocks']} blocks, "
        f"{report['tables']} tables, {report['figures']} figures ({report['charts_read']} charts read from pixels)"
    )

    console.rule("2. layout-aware vs naive extraction")
    from multirag.ingest.pipeline import parse_linear  # noqa: PLC0415

    path = service.settings.resolved_path(service.settings.ingest.corpus_dir) / "annual-load-report.pdf"
    naive = parse_linear(path, service.settings).reading_order_text(1)
    scrambled = "single figure around Data quality" in naive
    console.print(f"  naive extraction interleaves the two columns: {scrambled}")
    console.print(f"  [dim]{naive[150:260]}…[/dim]")
    layout = service.index.documents["annual-load-report"].reading_order_text(1)
    console.print(f"  layout-aware extraction interleaves them: {'single figure around Data quality' in layout}")

    console.rule("3. a question only the chart can answer")
    question = "Which storage technology has the lowest levelised cost?"
    answer = service.answer(question)
    console.print(f"  Q: {question}")
    console.print(f"  A: {answer.text[:200]}")
    console.print(f"  cited: {[citation.marker for citation in answer.citations]} — visual: {answer.visual}")
    from multirag.models import BlockKind  # noqa: PLC0415

    in_prose = any(
        "Pumped" in block.text
        for document in service.index.documents.values()
        for block in document.blocks
        if block.kind is BlockKind.BODY
    )
    console.print(f"  the answer appears in the body prose: {in_prose}")
    # One print, not two: rich parses markup per call, so a tag opened in one
    # console.print() and closed in the next raises MarkupError at runtime --
    # a crash that no unit test sees, because unit tests call the function that
    # builds the string rather than the command that prints it.
    console.print(
        "  [dim](the name appears in a round-trip-efficiency table; nothing in any text block says which is\n"
        "   cheapest -- that ranking exists only in the heights of the bars in Figure 2)[/dim]"
    )

    console.rule("4. how the figure was retrieved")
    figure_hits = [item for item in answer.retrieved if item.chunk.modality is Modality.FIGURE]
    for item in figure_hits[:2]:
        console.print(
            f"  {item.chunk.label}: matched on {item.matched_on} "
            f"(text {item.text_score:.3f}, image {item.image_score:.3f})"
        )

    console.rule("5. the same question with the vision model unavailable")
    from multirag.vision.vlm import FallbackVision, OfflineVision, VisionUnavailable  # noqa: PLC0415

    class Broken:
        name = "broken-vlm"

        def describe(self, figure: object) -> tuple[str, None]:
            raise VisionUnavailable("simulated outage")

        def score(self, question: str, text: str, image_path: str = "") -> float:
            raise VisionUnavailable("simulated outage")

        def answer(self, question: str, context: str, image_paths: list[str]) -> str:
            raise VisionUnavailable("simulated outage")

    original = service.vision
    service.vision = FallbackVision(
        primary=Broken(),
        fallback=OfflineVision(service.settings),
        record=service._record_degradation,  # noqa: SLF001
    )
    degraded = service.answer(question)
    service.vision = original
    console.print(f"  A: {degraded.text[:140]}")
    console.print(f"  degradations recorded: {[(d.stage, d.fell_back_to) for d in degraded.degradations]}")
    if not degraded.degradations:
        console.print(
            "[red]  the fallback was not recorded — a silent degradation is the failure this guards against[/red]"
        )
        raise typer.Exit(code=1)

    console.rule("6. the quality gate")
    from multirag.eval.harness import run_eval  # noqa: PLC0415

    result = run_eval(service)
    console.print(
        f"  visual grounding {result.metrics.get('visual_grounding', 0):.3f}, "
        f"answer accuracy {result.metrics.get('answer_accuracy', 0):.3f}, "
        f"citation integrity {result.metrics.get('citation_integrity', 0):.3f}"
    )
    # The verdict gets a line to itself. Appended to the metrics above it, rich
    # wrapped it at the terminal width and split "GATE PASSED" across two lines
    # -- fine to read, invisible to anything grepping the output, which is how
    # a green CI step can be reporting on a string that is no longer there.
    console.print(f"  {'GATE PASSED' if result.passed else 'GATE FAILED'}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def serve(env: EnvOption = "dev", host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from multirag.api.app import create_app  # noqa: PLC0415

    uvicorn.run(create_app(_service(env)), host=host, port=port, log_config=None)


def main() -> None:  # pragma: no cover - console-script entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
