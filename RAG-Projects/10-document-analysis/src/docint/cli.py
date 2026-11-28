"""The command line. Everything the service does, without an HTTP client.

`di demo` is the one to run first: it walks the whole story — anchored
extraction, a field correctly flagged for review, the highlighted source image,
a structured query answered from the store, a natural-language question answered
with a page citation, an audit export, and the chain verification — and it is
what the integration tests assert on, so it cannot quietly stop being true.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table as RichTable

from docint.service import DocumentService, schema_for

app = typer.Typer(add_completion=False, help="Document intelligence for legal, financial and compliance documents.")
console = Console()

EnvOption = Annotated[str, typer.Option("--env", help="dev | staging | prod | test")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]

_SERVICE: DocumentService | None = None


def _service(env: str, ingest: bool = True) -> DocumentService:
    global _SERVICE  # noqa: PLW0603
    if _SERVICE is None:
        _SERVICE = DocumentService.build(env, ingest=ingest)
    return _SERVICE


# --------------------------------------------------------------------------- #
# ingestion and extraction
# --------------------------------------------------------------------------- #


@app.command()
def ingest(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Parse every document, extract, validate, route and store."""
    report = _service(env).report
    if as_json:
        console.print_json(json.dumps(report.dump()))
        return
    for key, value in report.dump().items():
        console.print(f"{key}: {value}")


@app.command()
def extract(doc_id: str, env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Show the latest extraction for one document, field by field."""
    service = _service(env)
    extraction_id = service.store.latest_extraction_id(doc_id, schema_for(doc_id))
    if not extraction_id:
        console.print(f"[red]no extraction for {doc_id}[/red]")
        raise typer.Exit(code=1)
    rows = service.store.fields(extraction_id)
    if as_json:
        console.print_json(json.dumps(rows, default=str))
        return

    table = RichTable(title=f"{doc_id} — {schema_for(doc_id)}")
    for column in ("field", "value", "conf", "status", "page", "clause"):
        table.add_column(column)
    for row in rows:
        value = str(row.get("value_text") or row.get("value_json") or "—")
        # Escaped: a citation marker or a clause label is indistinguishable from
        # rich markup, and an unescaped one renders as an empty cell.
        table.add_row(
            escape(str(row["name"])),
            escape(value[:46]),
            f"{float(row['confidence']):.2f}",
            escape(str(row["status"])),
            str(row.get("page") or "—"),
            escape(str(row.get("clause_label") or "—")),
        )
    console.print(table)
    for issue in service.store.issues(extraction_id):
        colour = "red" if issue["severity"] == "error" else "yellow"
        console.print(f"[{colour}]{issue['severity']}[/{colour}] {issue['rule']}: {escape(str(issue['detail']))}")


@app.command()
def explain(doc_id: str, field_name: str, env: EnvOption = "dev") -> None:
    """Why a field has the confidence it has, and where it came from."""
    service = _service(env)
    extraction_id = service.store.latest_extraction_id(doc_id, schema_for(doc_id))
    row = next((item for item in service.store.fields(extraction_id or "") if item["name"] == field_name), None)
    if row is None:
        console.print(f"[red]{doc_id} has no field named {field_name}[/red]")
        raise typer.Exit(code=1)
    console.print(f"[bold]{escape(field_name)}[/bold] = {escape(str(row.get('value_text') or row.get('value_json')))}")
    console.print(f"confidence {float(row['confidence']):.2f} · status {row['status']} · method {row['method']}")
    console.print(f"page {row.get('page')} · clause {escape(str(row.get('clause_label') or '—'))}")
    console.print(f"\n[dim]source text:[/dim]\n  {escape(str(row.get('quote') or '—'))}")
    console.print("\n[dim]why:[/dim]")
    for reason in json.loads(str(row.get("reasons") or "[]")):
        console.print(f"  - {escape(reason)}")


@app.command()
def signals() -> None:
    """Every confidence signal and its weight.

    A threshold nobody can inspect is a threshold nobody can defend, and this is
    the first question in any model-risk review.
    """
    from docint.extract.confidence import describe_signals  # noqa: PLC0415

    table = RichTable(title="confidence signals")
    for column in ("signal", "delta", "meaning"):
        table.add_column(column)
    for item in describe_signals():
        table.add_row(str(item["signal"]), f"{float(str(item['delta'])):+.2f}", str(item["why"]))
    console.print(table)


# --------------------------------------------------------------------------- #
# review
# --------------------------------------------------------------------------- #


@app.command()
def queue(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Fields awaiting a human, lowest confidence first."""
    service = _service(env)
    items = service.review_queue()
    if as_json:
        console.print_json(json.dumps(items, default=str))
        return
    if not items:
        console.print("nothing is awaiting review")
        return
    table = RichTable(title=f"{len(items)} field(s) awaiting review")
    for column in ("document", "field", "value", "conf", "why"):
        table.add_column(column)
    for row in items:
        reasons = json.loads(str(row.get("reasons") or "[]"))
        table.add_row(
            escape(str(row["doc_id"])),
            escape(str(row["name"])),
            escape(str(row.get("value_text") or row.get("value_json") or "—")[:28]),
            f"{float(row['confidence']):.2f}",
            escape(reasons[0] if reasons else ""),
        )
    console.print(table)


@app.command()
def review(
    doc_id: str,
    field_name: str,
    reviewer: Annotated[str, typer.Option("--reviewer", help="who is making this decision")],
    approve: Annotated[bool, typer.Option("--approve", help="accept the extracted value")] = False,
    value: Annotated[str, typer.Option("--value", help="the corrected value")] = "",
    note: Annotated[str, typer.Option("--note", help="why, in a few words")] = "",
    env: EnvOption = "dev",
) -> None:
    """Approve or correct a flagged field. Always attributed."""
    if not approve and not value:
        console.print("[red]pass --approve or --value[/red]")
        raise typer.Exit(code=2)
    service = _service(env)
    try:
        entry = service.decide(
            doc_id=doc_id,
            field_name=field_name,
            decision="approved" if approve else "corrected",
            reviewer=reviewer,
            new_value=value,
            note=note,
        )
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print_json(json.dumps(entry, default=str))


@app.command()
def render(doc_id: str, field_name: str, env: EnvOption = "dev") -> None:
    """Write a PNG of the page with the field's source rectangle highlighted."""
    from docint.parsing.render import render_anchor  # noqa: PLC0415
    from docint.store import Store  # noqa: PLC0415

    service = _service(env)
    extraction_id = service.store.latest_extraction_id(doc_id, schema_for(doc_id))
    row = next((item for item in service.store.fields(extraction_id or "") if item["name"] == field_name), None)
    anchor = Store.anchor_from_row(row) if row else None
    if anchor is None:
        console.print(f"[red]{doc_id}.{field_name} has no anchor to render[/red]")
        raise typer.Exit(code=1)
    document = service.documents[doc_id]
    console.print(str(render_anchor(anchor, document.path, service.settings)))


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #


@app.command()
def ask(question: str, env: EnvOption = "dev", as_json: JsonOption = False, who: str = "cli") -> None:
    """Ask a question. Structured questions are answered from the store."""
    answer = _service(env).ask(question, principal=who)
    if as_json:
        console.print_json(answer.model_dump_json())
        return
    console.print(f"[dim]answered from:[/dim] {answer.source}")
    console.print(escape(answer.text))
    if answer.citations:
        console.print("\n[dim]citations:[/dim]")
        for citation in answer.citations:
            console.print(
                f"  {escape(citation.marker)} — {escape(citation.quote[:90])}"
                if citation.quote
                else f"  {escape(citation.marker)}"
            )


@app.command()
def shapes() -> None:
    """The question shapes answered from the structured store rather than by retrieval."""
    from docint.qa.structured import describe_shapes  # noqa: PLC0415

    table = RichTable(title="structured question shapes")
    for column in ("shape", "what it matches", "example"):
        table.add_column(column)
    for item in describe_shapes():
        table.add_row(str(item["shape"]), str(item["description"]), str(item["example"]))
    console.print(table)


# --------------------------------------------------------------------------- #
# compliance
# --------------------------------------------------------------------------- #


@app.command()
def audit(
    env: EnvOption = "dev",
    verify: Annotated[bool, typer.Option("--verify", help="walk the hash chain")] = False,
    export: Annotated[str, typer.Option("--export", help="write a filtered copy to this path")] = "",
    since: Annotated[str, typer.Option("--since", help="ISO timestamp lower bound")] = "",
    doc_id: Annotated[str, typer.Option("--doc", help="limit to one document")] = "",
    redact: Annotated[bool, typer.Option("--redact/--no-redact")] = True,
) -> None:
    """Verify or export the audit trail."""
    service = _service(env, ingest=False)
    if verify:
        problems = service.audit.verify()
        if not problems:
            entries = sum(1 for _ in service.audit.entries())
            console.print(f"[green]chain intact[/green] across {entries} entr(ies)")
            return
        for problem in problems:
            console.print(f"[red]{escape(problem)}[/red]")
        raise typer.Exit(code=1)
    if export:
        written = service.audit.export(Path(export), since=since or None, doc_id=doc_id or None, redact=redact)
        console.print(f"wrote {written} entr(ies) to {export}{' (redacted)' if redact else ' (NOT redacted)'}")
        return
    for entry in service.audit.entries(since=since or None, doc_id=doc_id or None):
        console.print_json(json.dumps(entry, default=str))


@app.command()
def redaction() -> None:
    """What redaction detects, and — as importantly — what it does not."""
    from docint.redact import NOT_DETECTED, describe_patterns  # noqa: PLC0415

    table = RichTable(title="detected")
    for column in ("name", "kind"):
        table.add_column(column)
    for entry in describe_patterns():
        table.add_row(str(entry["name"]), str(entry["kind"]))
    console.print(table)
    console.print("\n[yellow]not detected[/yellow] — an export containing any of these needs a human:")
    for blind_spot in NOT_DETECTED:
        console.print(f"  - {blind_spot}")


@app.command()
def verify(env: EnvOption = "dev") -> None:
    """Re-check every stored anchor against the document it points at."""
    problems = _service(env).verify_anchors()
    if not problems:
        console.print("[green]every anchor still resolves to its quoted text[/green]")
        return
    for problem in problems:
        console.print(f"[red]{problem['doc_id']}.{problem['field']}[/red] p{problem['page']}: {problem['detail']}")
    raise typer.Exit(code=1)


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration, store contents and the audit chain."""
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
        console.print(f"  - {escape(problem)}")
    raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# evaluation and the demo
# --------------------------------------------------------------------------- #


@app.command(name="eval")
def eval_command(
    env: EnvOption = "test",
    as_json: JsonOption = False,
    baseline: Annotated[bool, typer.Option("--write-baseline")] = False,
) -> None:
    """Run the golden set and apply the quality gate."""
    from docint.eval.harness import ReviewedStoreError, run_eval, write_baseline  # noqa: PLC0415

    service = _service(env)
    try:
        result = run_eval(service)
    except ReviewedStoreError as exc:
        console.print(f"[red]cannot evaluate this store[/red]: {exc}")
        raise typer.Exit(code=2) from None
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
    """The whole story, executed."""
    service = _service(env)

    console.rule("1. what was ingested")
    report = service.report.dump()
    console.print(
        f"  {report['documents']} documents, {report['pages']} pages, {report['clauses']} clauses, "
        f"{report['tables']} tables"
    )
    console.print(f"  {report['fields']} fields extracted, {report['flagged']} flagged, {report['issues']} issue(s)")

    console.rule("2. every field carries a page and a rectangle")
    extraction_id = service.store.latest_extraction_id("msa-northwind", "contract")
    for row in service.store.fields(extraction_id or ""):
        if row["name"] in {"liability_cap", "termination_notice_days", "governing_law"}:
            bbox = json.loads(str(row["bbox_json"]))
            console.print(
                f"  {row['name']:24} = {escape(str(row.get('value_text'))):20} "
                f"p{row['page']} {escape(str(row['clause_label'])):8} "
                f"bbox ({bbox['x0']:.0f}, {bbox['top']:.0f}, {bbox['x1']:.0f}, {bbox['bottom']:.0f})"
            )

    console.rule("3. a field correctly routed to human review")
    flagged = [row for row in service.review_queue() if row["doc_id"] == "sow-harbourgate"]
    # Validation failures first. The queue is ordered by confidence, so the two
    # low-confidence absence fields would otherwise lead -- and the case worth
    # seeing is the one a confidence threshold could never have caught.
    flagged.sort(key=lambda row: "validation" not in "".join(json.loads(str(row.get("reasons") or "[]"))))
    for row in flagged[:2]:
        reasons = json.loads(str(row.get("reasons") or "[]"))
        console.print(f"  {row['doc_id']}.{row['name']} = {escape(str(row.get('value_text')))}")
        console.print(f"    {escape(reasons[0] if reasons else '')}")
    issues = service.store.issues(str(flagged[0]["extraction_id"])) if flagged else []
    for issue in issues:
        console.print(f"  [red]{issue['severity']}[/red] {issue['rule']}: {escape(str(issue['message']))}")

    console.rule("4. a financial statement that does not reconcile")
    fs_id = service.store.latest_extraction_id("fs-brightline-2025", "financial_statement")
    for issue in service.store.issues(fs_id or ""):
        console.print(f"  [red]{issue['severity']}[/red] {issue['rule']}")
        console.print(f"    {escape(str(issue['detail'])[:190])}")

    console.rule("5. a structured question, answered from the store")
    answer = service.ask("which contracts have a termination notice shorter than 30 days", principal="demo")
    console.print(f"  source: {answer.source}")
    console.print("  " + escape(answer.text).replace("\n", "\n  "))

    console.rule("6. an open question, answered with a page citation")
    answer = service.ask("What happens to confidential information on termination?", principal="demo")
    console.print(f"  source: {answer.source}")
    console.print("  " + escape(answer.text[:280]))

    console.rule("7. the audit trail")
    problems = service.audit.verify()
    entries = sum(1 for _ in service.audit.entries())
    console.print(f"  {entries} entries; chain {'intact' if not problems else 'BROKEN'}")

    console.rule("8. the quality gate")
    from docint.eval.harness import run_eval  # noqa: PLC0415

    result = run_eval(service)
    console.print(
        f"  field accuracy {result.metrics.get('field_accuracy', 0):.3f}, "
        f"anchor accuracy {result.metrics.get('anchor_accuracy', 0):.3f}, "
        f"routing {result.metrics.get('routing_accuracy', 0):.3f}"
    )
    # Its own line: appended to the metrics above, rich wraps it at the terminal
    # width and splits the verdict in half, which is invisible to a human and
    # fatal to anything grepping the output.
    console.print(f"  {'GATE PASSED' if result.passed else 'GATE FAILED'}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def serve(env: EnvOption = "dev", host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover
    """Run the API and the review UI."""
    import uvicorn  # noqa: PLC0415

    from docint.api.app import create_app  # noqa: PLC0415

    uvicorn.run(create_app(_service(env)), host=host, port=port, log_config=None)


def main() -> None:
    try:
        app()
    except RuntimeError as exc:
        # The prod guard, the missing-corpus error and the scanned-document error
        # all raise RuntimeError with a message written for a human. A stack
        # trace would bury it.
        console.print(f"[red]{escape(str(exc))}[/red]")
        sys.exit(2)


def _json(value: Any) -> str:  # pragma: no cover - convenience for debugging
    return json.dumps(value, indent=2, default=str)


if __name__ == "__main__":
    main()
