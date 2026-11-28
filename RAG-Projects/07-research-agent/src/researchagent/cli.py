"""The command line.

Every command runs the same pipeline the HTTP API runs. That is worth a line of
explanation because the alternative is so common: a CLI that reimplements the
orchestration "for convenience" and then quietly diverges, so the thing you
demo is not the thing you ship.

`ra demo` is the exception in spirit rather than in code — it scripts the
sequence the README describes, using the ordinary commands, so that a README
which has drifted from the system fails a test rather than misleading a reader.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from researchagent.library.loader import LibraryError
from researchagent.models import ResearchPlan
from researchagent.planner import approve as approve_plan
from researchagent.report.render import render_plan
from researchagent.service import ApprovalRequired, ResearchService

app = typer.Typer(add_completion=False, help="An autonomous research agent that cites what it read.")
console = Console()

EnvOption = Annotated[str, typer.Option("--env", help="configuration environment: dev, test, staging, prod")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]


def _service(env: str) -> ResearchService:
    try:
        return ResearchService.build(env)
    except (LibraryError, RuntimeError) as exc:
        # Without this the wheel-in-a-container case prints a traceback whose
        # top frame is a glob returning nothing.
        console.print(f"[red]cannot start:[/red] {exc}")
        raise typer.Exit(code=1) from exc


def _plan_path(path: Path) -> ResearchPlan:
    try:
        return ResearchPlan.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except Exception as exc:
        console.print(f"[red]not a plan file:[/red] {path} ({exc})")
        raise typer.Exit(code=1) from exc


# --------------------------------------------------------------------------- #
# research
# --------------------------------------------------------------------------- #


@app.command()
def plan(
    question: str,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
    out: Annotated[Path | None, typer.Option("--out", help="write the plan to a file for later approval")] = None,
) -> None:
    """Decompose a question into a research plan, without researching it."""
    service = _service(env)
    research_plan = service.plan(question)
    if out is not None:
        out.write_text(json.dumps(research_plan.dump(), indent=2), encoding="utf-8")
    if as_json:
        console.print_json(json.dumps(research_plan.dump()))
        return
    from researchagent.api.app import render_plan_only  # noqa: PLC0415 - avoids importing fastapi for other commands

    console.print(render_plan_only(research_plan))
    if service.settings.plan.require_approval:
        console.print("[yellow]approval required[/yellow]: run `ra approve` before researching this plan.")
    if out is not None:
        console.print(f"plan written to {out}")


@app.command()
def research(
    question: str,
    env: EnvOption = "dev",
    approver: Annotated[str, typer.Option("--approver", help="name recorded as approving the plan")] = "",
    as_json: JsonOption = False,
    out: Annotated[Path | None, typer.Option("--out", help="write the rendered report to a file")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="print the summary only, not the report")] = False,
) -> None:
    """Plan, research and report on a question."""
    service = _service(env)
    try:
        outcome = service.research(question, approver=approver)
    except ApprovalRequired as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        console.print(render_plan_summary(exc.plan))
        raise typer.Exit(code=2) from exc

    if out is not None:
        out.write_text(outcome.markdown, encoding="utf-8")
    if as_json:
        console.print_json(json.dumps({"report": outcome.report.dump(), "markdown": outcome.markdown}))
    elif not quiet:
        console.print(outcome.markdown)

    passed = outcome.ok(service.settings)
    console.print(
        f"\n[bold]{'PASSED' if passed else 'FAILED'}[/bold] quality gate — "
        f"citation integrity {outcome.verdict.citation_integrity:.3f}, "
        f"claim grounding {outcome.verdict.claim_grounding:.3f}, "
        f"{len(outcome.verdict.uncited)} uncited sentence(s); "
        f"{len(outcome.report.bibliography)} sources, {outcome.report.claim_count} claims, "
        f"{outcome.report.disagreement_count} disagreement(s); stopped: {outcome.report.stop_reason.value}"
    )
    for problem in outcome.verdict.problems:
        console.print(f"  [red]-[/red] {problem}")
    if out is not None:
        console.print(f"report written to {out}")
    if not passed:
        raise typer.Exit(code=1)


@app.command()
def approve(
    plan_file: Annotated[Path, typer.Argument(help="a plan written by `ra plan --out`")],
    approver: Annotated[str, typer.Option("--approver", help="who is approving")],
    env: EnvOption = "dev",
    out: Annotated[Path | None, typer.Option("--out", help="write the rendered report to a file")] = None,
) -> None:
    """Sign a saved plan and run it."""
    service = _service(env)
    research_plan = approve_plan(_plan_path(plan_file), approver)
    outcome = service.research(research_plan)
    if out is not None:
        out.write_text(outcome.markdown, encoding="utf-8")
    console.print(outcome.markdown)
    console.print(f"\napproved by {approver}; gate {'passed' if outcome.ok(service.settings) else 'FAILED'}")
    if not outcome.ok(service.settings):
        raise typer.Exit(code=1)


@app.command()
def fetch(
    url: str,
    env: EnvOption = "dev",
    chars: Annotated[int, typer.Option("--chars", help="how much of the extracted text to print")] = 1200,
) -> None:
    """Fetch and read one URL — the reading stage on its own.

    Useful when a source produces nothing: it separates "the search never
    found it" from "the extractor produced a cookie banner".
    """
    service = _service(env)
    from researchagent.sources.fetch import Fetcher, FetchError  # noqa: PLC0415

    fetcher = Fetcher(service.settings)
    try:
        extracted = fetcher.fetch(url)
    except FetchError as exc:
        console.print(f"[red]could not read[/red] {url}: {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        fetcher.close()
    console.print(f"[bold]{extracted.title or url}[/bold]")
    console.print(f"{len(extracted.text)} characters, {len(extracted.sections)} section heading(s)")
    if extracted.note:
        console.print(f"[yellow]note[/yellow]: {extracted.note}")
    console.print(extracted.text[:chars])


# --------------------------------------------------------------------------- #
# operations
# --------------------------------------------------------------------------- #


@app.command()
def sources(env: EnvOption = "dev") -> None:
    """List the configured connectors and what they can see."""
    service = _service(env)
    table = Table(title="source connectors")
    table.add_column("kind")
    table.add_column("connector")
    table.add_column("notes")
    for kind, connector in service.connectors.items():
        hits = connector.search("evaluation", 3)
        table.add_row(kind.value, connector.name, f"{len(hits)} hit(s) for a probe query")
    console.print(table)
    library = service.settings.resolved_path(service.settings.search.library_dir)
    console.print(f"library: {library} ({len(list(library.glob('*.md'))) if library.is_dir() else 0} sources)")


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration and run state."""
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
    from researchagent.eval.harness import run_eval, write_baseline  # noqa: PLC0415

    result = run_eval(service)
    if as_json:
        console.print_json(json.dumps(result.dump()))
    else:
        console.print(result.render())
    if baseline:
        path = write_baseline(service.settings, result)
        console.print(f"baseline written to {path}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def demo(env: EnvOption = "test") -> None:
    """The story the README tells, executed.

    Plan, refuse to research without approval, approve, research, show the
    disagreement the sources actually have, and show the gate passing.
    """
    service = _service(env)
    question = "How should a team evaluate a production RAG system, and what does it cost?"
    console.rule("1. plan")
    research_plan = service.plan(question)
    for sub in research_plan.sub_questions:
        console.print(f"  {sub.id}: {sub.question}  [dim](needs {sub.target_mix})[/dim]")

    console.rule("2. the human checkpoint")
    strict = ResearchService(
        service.settings.model_copy(
            update={"plan": service.settings.plan.model_copy(update={"require_approval": True})}
        )
    )
    try:
        strict.research(research_plan.model_copy(deep=True))
        console.print("[red]approval was not required — the checkpoint is not working[/red]")
    except ApprovalRequired as exc:
        console.print(f"  refused without approval: {exc}")
    console.print("  approving as demo@example.org")

    console.rule("3. research")
    outcome = service.research(approve_plan(research_plan, "demo@example.org"))
    console.print(
        f"  read {outcome.run.usage.documents} sources in {outcome.run.usage.seconds}s, "
        f"extracted {outcome.run.usage.claims} claims, stopped: {outcome.run.stop_reason.value}"
    )

    console.rule("4. what the sources disagree about")
    disagreements = [group for finding in outcome.report.findings for group in finding.groups if group.conflict]
    if disagreements:
        for group in disagreements[:2]:
            console.print(f"  {group.topic}: {group.conflict}")
    else:
        console.print("  [yellow]no disagreement found in this corpus[/yellow]")

    console.rule("5. what nobody answered")
    for question_text in outcome.report.open_questions[:3]:
        console.print(f"  - {question_text}")

    console.rule("6. the quality gate")
    console.print(
        f"  citation integrity {outcome.verdict.citation_integrity:.3f}, "
        f"claim grounding {outcome.verdict.claim_grounding:.3f}, "
        f"{len(outcome.verdict.uncited)} uncited sentence(s) — "
        f"{'PASSED' if outcome.ok(service.settings) else 'FAILED'}"
    )
    for problem in outcome.verdict.problems:
        console.print(f"    [red]-[/red] {problem}")
    if not outcome.ok(service.settings):
        raise typer.Exit(code=1)


@app.command()
def serve(
    env: EnvOption = "dev",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from researchagent.api.app import create_app  # noqa: PLC0415

    service = _service(env)
    uvicorn.run(create_app(service), host=host, port=port, log_config=None)


def render_plan_summary(research_plan: ResearchPlan) -> str:
    from researchagent.models import Report  # noqa: PLC0415

    return render_plan(Report(question=research_plan.question, plan=research_plan))


def main() -> None:  # pragma: no cover - console-script entry point
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
