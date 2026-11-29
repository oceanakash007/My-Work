"""The command line: `ar`.

The commands are chosen around one workflow — an answer came back wrong and
someone has to find out why:

    ar ask "..." --trace     # see the reasoning as it happens
    ar trace <id>            # replay a run that already happened
    ar tools                 # what the agent is allowed to do
    ar stats                 # what the agent has been doing lately
    ar eval                  # is it still as good as the last commit said

`docs/OPERATIONS.md` walks that sequence end to end. Everything here runs
offline: no key, no network, no external service.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentrag.logging_setup import configure_logging
from agentrag.models import Trace
from agentrag.service import AgentService
from agentrag.settings import Settings, build_settings
from agentrag.telemetry import configure_tracing

app = typer.Typer(add_completion=False, help="Agentic RAG: Self-RAG reflection and Corrective RAG, bounded.")
console = Console()
error_console = Console(stderr=True)


def _build(settings: Settings) -> AgentService:
    """Build the agent, turning a missing corpus into an actionable message.

    Relative paths resolve against the detected repository root, which a
    non-editable install outside a checkout cannot find. The bare traceback
    reads as a bug in the corpus loader; what it actually means is "tell me
    where the repository is".
    """
    try:
        return AgentService.build(settings)
    except FileNotFoundError as exc:
        error_console.print(f"[red]{exc}[/red]")
        error_console.print(
            "[yellow]Relative paths resolve against the repository root. Set RAG_REPO_ROOT to the "
            "directory holding configs/ and data/, or run from inside the checkout.[/yellow]"
        )
        raise typer.Exit(2) from exc


def _settings(env: str | None, quiet: bool = False) -> Settings:
    settings = build_settings(env)
    configure_logging("ERROR" if quiet else settings.observability.log_level, json_output=False)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )
    return settings


Env = Annotated[str | None, typer.Option("--env", "-e", help="Configuration environment (dev/test/staging/prod).")]


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    env: Env = None,
    trace: Annotated[bool, typer.Option("--trace", "-t", help="Print the full reasoning trace.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    max_steps: Annotated[
        int | None, typer.Option(help="Cap this run's steps (never above the configured limit).")
    ] = None,
) -> None:
    """Answer a question."""
    settings = _settings(env, quiet=as_json)
    if max_steps is not None:
        capped = min(max_steps, settings.budget.max_steps)
        settings = settings.model_copy(update={"budget": settings.budget.model_copy(update={"max_steps": capped})})
    service = _build(settings)
    answer, run_trace = service.ask(question)

    if as_json:
        console.print_json(json.dumps({"answer": answer.dump(), "trace": run_trace.dump()}, default=str))
        raise typer.Exit(0)

    if trace:
        console.print(Panel(run_trace.render(), title="reasoning trace", border_style="blue", expand=False))
    console.print(Panel(answer.answer or "(no answer)", title="answer", border_style="green", expand=False))

    summary = (
        f"{answer.usage.steps} steps · {answer.usage.retrievals} retrieval(s) · "
        f"{answer.usage.tool_calls} tool call(s) · {answer.usage.tokens} tokens · "
        f"${answer.usage.cost_usd:.4f} · {answer.latency_ms:.0f}ms · stop={answer.stop_reason.value}"
    )
    console.print(f"[dim]{summary}[/dim]")
    if answer.hit_a_limit:
        error_console.print(f"[yellow]stopped by a hard limit: {answer.stop_reason.value}[/yellow]")
    if answer.degraded:
        error_console.print(f"[yellow]degraded: {answer.degraded_reason}[/yellow]")
    if not trace:
        console.print(f"[dim]trace {run_trace.trace_id} — replay it with: ar trace {run_trace.trace_id}[/dim]")


@app.command("trace")
def show_trace(
    trace_id: Annotated[str, typer.Argument(help="A trace id, or a path to a trace JSON file.")],
    env: Env = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the raw trace document.")] = False,
) -> None:
    """Replay a saved reasoning trace."""
    settings = _settings(env, quiet=True)
    path = Path(trace_id)
    if not path.is_file():
        path = settings.resolved_path(settings.observability.trace_dir) / f"{trace_id}.json"
    if not path.is_file():
        error_console.print(f"[red]no trace {trace_id!r}[/red] (looked in {path.parent})")
        raise typer.Exit(1)
    document = json.loads(path.read_text(encoding="utf-8"))
    if as_json:
        console.print_json(json.dumps(document))
        raise typer.Exit(0)
    console.print(Trace.model_validate(document).render())


@app.command()
def tools(env: Env = None) -> None:
    """List the tools the agent may call."""
    settings = _settings(env, quiet=True)
    service = _build(settings)
    table = Table(title="registered tools", show_lines=False)
    table.add_column("tool", style="bold")
    table.add_column("external")
    table.add_column("arguments")
    table.add_column("description", overflow="fold")
    for spec in service.tools.specs():
        arguments = ", ".join(f"{k}{'*' if k in spec.required else ''}" for k in spec.arguments)
        table.add_row(spec.name, "yes" if spec.external else "no", arguments, spec.description.split("\n")[0])
    console.print(table)
    console.print("[dim]* required. Adding a tool: see docs/OPERATIONS.md.[/dim]")


@app.command()
def stats(env: Env = None) -> None:
    """Summarise the traces on disk: routes, limits, corrections."""
    settings = _settings(env, quiet=True)
    directory = settings.resolved_path(settings.observability.trace_dir)
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not files:
        console.print(f"[yellow]no traces in {directory}[/yellow]")
        raise typer.Exit(0)

    totals: dict[str, Any] = {
        "runs": 0,
        "steps": 0,
        "retrievals": 0,
        "tool_calls": 0,
        "rewrites": 0,
        "fallbacks": 0,
        "limits": 0,
    }
    stops: dict[str, int] = {}
    for file in files:
        try:
            trace = Trace.model_validate(json.loads(file.read_text(encoding="utf-8")))
        except (ValueError, OSError):
            continue
        totals["runs"] += 1
        totals["steps"] += trace.usage.steps
        totals["retrievals"] += trace.usage.retrievals
        totals["tool_calls"] += trace.usage.tool_calls
        totals["rewrites"] += sum(1 for s in trace.steps if s.state.value == "rewrite")
        totals["fallbacks"] += sum(1 for s in trace.steps if s.state.value == "fallback")
        totals["limits"] += 1 if trace.stop_reason.is_limit else 0
        stops[trace.stop_reason.value] = stops.get(trace.stop_reason.value, 0) + 1

    runs = max(totals["runs"], 1)
    table = Table(title=f"{totals['runs']} trace(s) in {directory}")
    table.add_column("metric", style="bold")
    table.add_column("value", justify="right")
    table.add_row("mean steps", f"{totals['steps'] / runs:.2f}")
    table.add_row("mean retrievals", f"{totals['retrievals'] / runs:.2f}")
    table.add_row("mean tool calls", f"{totals['tool_calls'] / runs:.2f}")
    table.add_row("rewrite rate", f"{totals['rewrites'] / runs:.2f}")
    table.add_row("fallback rate", f"{totals['fallbacks'] / runs:.2f}")
    table.add_row("limit-hit rate", f"{totals['limits'] / runs:.1%}")
    console.print(table)
    console.print("stop reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(stops.items())))
    if totals["limits"] / runs > settings.eval.max_limit_hit_rate:
        error_console.print(
            f"[yellow]limit-hit rate is above {settings.eval.max_limit_hit_rate:.0%}; "
            "see docs/OPERATIONS.md, 'The agent looks like it is looping'[/yellow]"
        )


@app.command("eval")
def run_eval(
    env: Env = None,
    update_baseline: Annotated[bool, typer.Option("--update-baseline", help="Rewrite the committed baseline.")] = False,
    report: Annotated[Path | None, typer.Option("--report", help="Write the full report as JSON.")] = None,
    show_failures: Annotated[bool, typer.Option("--show-failures/--no-show-failures")] = True,
) -> None:
    """Run the golden set and gate on the result."""
    from agentrag.eval import harness

    settings = _settings(env, quiet=True)
    service = _build(settings)
    baseline_path = settings.resolved_path(settings.eval.baseline_path)
    result = harness.run(service, settings, harness.load_baseline(baseline_path))

    table = Table(title="evaluation")
    table.add_column("metric", style="bold")
    table.add_column("value", justify="right")
    for key, value in result.metrics.items():
        table.add_row(key, f"{value:.4f}" if isinstance(value, float) else str(value))
    console.print(table)

    if show_failures:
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
        # Deliberately unconditional: a baseline is a record of where the system
        # is, not a certificate that it is good. Refusing to record a worse
        # number is how a repository ends up with a baseline nobody believes.
        harness.write_baseline(baseline_path, result)
        console.print(f"[dim]baseline written to {baseline_path}[/dim]")

    if not result.passed:
        raise typer.Exit(1)
    console.print("[green]GATE PASSED[/green]")


@app.command()
def health(env: Env = None) -> None:
    """Report readiness and configuration warnings."""
    settings = _settings(env, quiet=True)
    status = _build(settings).health()
    console.print_json(
        json.dumps(
            {
                "ready": status.ready,
                "chunks": status.chunks,
                "documents": status.documents,
                "tools": status.tools,
                "reflector": status.reflector,
                "generator": status.generator,
                "warnings": status.insecure,
            }
        )
    )
    if status.insecure:
        raise typer.Exit(1)


@app.command()
def serve(
    env: Env = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = False,
) -> None:
    """Run the HTTP API."""
    import os

    import uvicorn

    settings = _settings(env)
    os.environ.setdefault("RAG_ENV", settings.env)
    uvicorn.run("agentrag.api.app:create_app", host=host, port=port, reload=reload, factory=True)


if __name__ == "__main__":  # pragma: no cover
    app()
