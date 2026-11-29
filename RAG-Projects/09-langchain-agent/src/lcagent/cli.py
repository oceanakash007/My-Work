"""The command line. Everything the service can do, without an HTTP client.

`lca demo` is the one to run first: it walks the whole story — a direct answer,
a tool call, a corrected retrieval, a corpus miss that goes to the web, a
refusal, and a two-turn conversation proving memory — and it is what
`tests/integration` asserts on, so it cannot quietly stop being true.
"""

from __future__ import annotations

import json
import sys
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table as RichTable

from lcagent.service import AgentService

app = typer.Typer(add_completion=False, help="A LangGraph RAG agent over the Meridian documentation.")
console = Console()

EnvOption = Annotated[str, typer.Option("--env", help="dev | staging | prod | test")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]
ThreadOption = Annotated[str, typer.Option("--thread", help="conversation id; the same id resumes a conversation")]

_SERVICE: AgentService | None = None


def _service(env: str) -> AgentService:
    global _SERVICE  # noqa: PLW0603
    if _SERVICE is None:
        _SERVICE = AgentService.build(env)
    return _SERVICE


# --------------------------------------------------------------------------- #
# asking
# --------------------------------------------------------------------------- #


@app.command()
def ask(
    question: str,
    env: EnvOption = "dev",
    thread: ThreadOption = "",
    as_json: JsonOption = False,
) -> None:
    """Ask a question. Pass --thread to continue a conversation."""
    turn = _service(env).ask(question, thread or None)
    if as_json:
        console.print_json(json.dumps(turn.model_dump()))
        return

    # Escaped, not printed raw. Citation markers look exactly like rich markup
    # tags: `[pricing > Retention pricing]` is parsed as a style and silently
    # removed, so every answer printed by the CLI lost the very citations the
    # system exists to produce.
    console.print(f"[bold]{escape(turn.answer)}[/bold]\n")
    table = RichTable(title="how the graph got there")
    table.add_column("field")
    table.add_column("value")
    table.add_row("outcome", turn.outcome)
    table.add_row("path", " → ".join(turn.trail))
    table.add_row("groundedness", f"{turn.groundedness:.2f}")
    table.add_row("relevant documents", f"{turn.relevant_fraction:.0%} of those retrieved")
    table.add_row("rewrites", str(turn.rewrites))
    table.add_row("generations", str(turn.generations))
    table.add_row("tools", ", ".join(turn.tools_used) or "none")
    # Escaped for the same reason as the answer: a citation marker is
    # indistinguishable from a rich style tag, and an unescaped one renders
    # as an empty cell.
    table.add_row("citations", escape("\n".join(turn.citations)) or "none")
    table.add_row("thread", turn.thread_id)
    console.print(table)


@app.command()
def chat(env: EnvOption = "dev", thread: ThreadOption = "cli") -> None:  # pragma: no cover - interactive
    """A multi-turn session on one thread. Ctrl-D to leave."""
    service = _service(env)
    console.print(f"[dim]thread {thread}; the conversation is checkpointed and survives this process[/dim]")
    while True:
        try:
            question = console.input("[bold cyan]you[/bold cyan] ")
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if not question.strip():
            continue
        turn = service.ask(question, thread)
        console.print(f"[bold]agent[/bold] {escape(turn.answer)}")
        console.print(f"[dim]{turn.outcome} · {' → '.join(turn.trail)}[/dim]\n")


@app.command()
def search(question: str, env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Retrieval only — the cheap way to debug a bad answer."""
    documents = _service(env).search(question)
    if as_json:
        console.print_json(
            json.dumps([{"content": document.page_content, "metadata": document.metadata} for document in documents])
        )
        return
    table = RichTable(title="retrieved")
    for column in ("citation", "matched on", "rerank", "preview"):
        table.add_column(column)
    for document in documents:
        table.add_row(
            escape(str(document.metadata.get("citation", ""))),
            str(document.metadata.get("matched_on", "")),
            f"{float(document.metadata.get('rerank_score', 0.0)):.3f}",
            escape(" ".join(document.page_content.split())[:60]),
        )
    console.print(table)


@app.command()
def history(thread: ThreadOption = "cli", env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """What a thread remembers, read back out of the checkpointer."""
    messages = _service(env).history(thread)
    if as_json:
        console.print_json(json.dumps(messages))
        return
    for message in messages:
        console.print(f"[bold]{message['role']}[/bold]: {escape(message['content'][:200])}")


# --------------------------------------------------------------------------- #
# inspecting
# --------------------------------------------------------------------------- #


@app.command()
def graph(env: EnvOption = "dev") -> None:
    """Print the compiled graph as Mermaid — what is actually running."""
    print(_service(env).mermaid())


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration, index, memory and the pinned package versions."""
    payload = _service(env).status()
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return
    for key, value in payload.items():
        console.print(f"{key}: {value}")


@app.command()
def health(env: EnvOption = "dev") -> None:
    """Exit non-zero if this configuration must not be deployed."""
    problems = _service(env).health()
    if not problems:
        console.print("[green]healthy[/green]")
        return
    console.print("[red]unhealthy[/red]")
    for problem in problems:
        console.print(f"  - {problem}")
    raise typer.Exit(code=1)


@app.command()
def versions() -> None:
    """The installed LangChain/LangGraph versions, without building anything.

    Deliberately does not construct the service: after a version bump that
    breaks an import, this is the command that still runs and tells you what
    you have.
    """
    from lcagent.service import versions as installed  # noqa: PLC0415

    for package, value in installed().items():
        console.print(f"{package:<28}{value}")


# --------------------------------------------------------------------------- #
# operations
# --------------------------------------------------------------------------- #


@app.command()
def prune(
    env: EnvOption = "dev",
    ttl_hours: Annotated[int, typer.Option("--ttl-hours", help="override memory.ttl_hours")] = 0,
    apply: Annotated[bool, typer.Option("--apply", help="actually delete; the default is a dry run")] = False,
) -> None:
    """Delete conversation threads older than the TTL."""
    from lcagent.memory import prune as run_prune  # noqa: PLC0415
    from lcagent.settings import build_settings  # noqa: PLC0415

    report = run_prune(build_settings(env), dry_run=not apply, ttl_hours=ttl_hours or None)
    console.print_json(json.dumps(report.dump()))


@app.command()
def reindex(env: EnvOption = "dev") -> None:
    """Rebuild the vector store from the corpus on disk."""
    from lcagent.retrieval.store import build_vector_store  # noqa: PLC0415
    from lcagent.settings import build_settings  # noqa: PLC0415

    _, chunks = build_vector_store(build_settings(env), force=True)
    console.print(f"reindexed {len(chunks)} chunks")


@app.command(name="eval")
def eval_command(
    env: EnvOption = "test",
    as_json: JsonOption = False,
    baseline: Annotated[bool, typer.Option("--write-baseline", help="record these scores as the new baseline")] = False,
    push: Annotated[bool, typer.Option("--push-dataset", help="also push the golden set to LangSmith")] = False,
) -> None:
    """Run the golden set through the whole graph and apply the gate."""
    from lcagent.eval.harness import run_eval, to_langsmith_dataset, write_baseline  # noqa: PLC0415

    service = _service(env)
    if push:
        dataset = to_langsmith_dataset(service.settings)
        console.print(f"dataset: {dataset or 'skipped (no LangSmith key)'}")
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
    """The whole story, executed: every path through the graph, then the gate."""
    service = _service(env)

    console.rule("1. what was indexed")
    console.print(f"  {service.report.documents} documents, {service.report.chunks} chunks")
    console.print(f"  retriever: hybrid (dense + BM25) → rerank, top {service.settings.retrieval.top_k}")

    console.rule("2. a direct answer")
    _show(service, "What does retention cost per GB per month beyond the included days?")

    console.rule("3. a tool call, skipping retrieval entirely")
    _show(service, "What is 4500 * 0.18?")

    console.rule("4. a question the documentation does not answer → the corrective branch")
    _show(service, "How do I deploy collectors on Kubernetes with a DaemonSet?")

    console.rule("5. a question nothing answers → refusal, not invention")
    _show(service, "What is the current market price of Bitcoin in US dollars?")

    console.rule("6. memory across turns on one thread")
    thread = "demo-thread"
    first = service.ask("What is the maximum query scan size?", thread)
    console.print(f"  Q1: {escape(first.question)}")
    console.print(f"  A1: {escape(first.answer[:140])}")
    second = service.ask("What is the time limit for the same thing?", thread)
    console.print(f"  Q2: {escape(second.question)}   [dim](names neither queries nor limits)[/dim]")
    console.print(f"  A2: {escape(second.answer[:140])}")
    console.print(f"  the thread now holds {len(service.history(thread))} messages")

    console.rule("7. the graph that produced all of that")
    print(service.mermaid())

    console.rule("8. the quality gate")
    from lcagent.eval.harness import run_eval  # noqa: PLC0415

    result = run_eval(service)
    console.print(
        f"  faithfulness {result.metrics.get('faithfulness', 0):.3f}, "
        f"routing {result.metrics.get('routing_accuracy', 0):.3f}, "
        f"answer accuracy {result.metrics.get('answer_accuracy', 0):.3f}"
    )
    # Its own line: appended to the metrics above, rich wraps it at the
    # terminal width and splits the verdict in half, which is invisible to a
    # human and fatal to anything grepping the output.
    console.print(f"  {'GATE PASSED' if result.passed else 'GATE FAILED'}")
    if not result.passed:
        raise typer.Exit(code=1)


def _show(service: AgentService, question: str) -> None:
    turn = service.ask(question)
    console.print(f"  Q: {escape(question)}")
    console.print(f"  A: {escape(turn.answer[:200])}")
    console.print(f"  path: {' → '.join(turn.trail)}")
    console.print(f"  outcome: {turn.outcome}, tools: {turn.tools_used or 'none'}\n")


@app.command()
def serve(env: EnvOption = "dev", host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from lcagent.api.app import create_app  # noqa: PLC0415

    uvicorn.run(create_app(_service(env)), host=host, port=port, log_config=None)


def main() -> None:
    try:
        app()
    except RuntimeError as exc:
        # The prod guard and the missing-corpus error both raise RuntimeError
        # with a message written for a human. A stack trace would bury it.
        console.print(f"[red]{exc}[/red]")
        sys.exit(2)


def _json(value: Any) -> str:  # pragma: no cover - convenience for debugging
    return json.dumps(value, indent=2, default=str)


if __name__ == "__main__":
    main()
