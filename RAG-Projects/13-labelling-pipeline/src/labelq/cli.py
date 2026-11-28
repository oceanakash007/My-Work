"""`lq` — the command line. Every number this repository argues about, printable.

The commands are ordered as an argument rather than alphabetically: `lq agreement` shows the gap
between raw and corrected agreement, `lq batch` applies the quality bar, `lq annotators` shows
who is doing the work, `lq queue` shows what to fix, and `lq demo` runs the whole story.
"""

from __future__ import annotations

import json
import sys
from contextlib import suppress
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from labelq.adjudicate import AdjudicationError, assert_one_guideline
from labelq.agreement import AgreementError, Metric, krippendorff_alpha, raw_agreement
from labelq.eval.harness import run_eval, write_baseline
from labelq.models import Annotation, Verdict
from labelq.pipeline import to_units
from labelq.service import LabelService
from labelq.settings import ENVS, build_settings
from labelq.store import StoreError

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)

EnvOption = Annotated[str, typer.Option("--env", help="dev | test | staging | prod")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]
TaskOption = Annotated[str, typer.Option("--task", help="which labelling task")]
GuidelineOption = Annotated[
    str,
    typer.Option(
        "--guideline",
        help="which guideline version to score; omitted means 'whatever is in the log', which is "
        "refused when that is more than one version",
    ),
]
"""Empty by default rather than `v1`.

A default of `v1` would silently score one version of a log that holds two, which is the quiet
version of the mistake this repository is about. Empty means "whatever is in the log": one version
is used, several are refused with both named."""


def _service(env: str) -> LabelService:
    if env not in ENVS:
        err_console.print(f"[red]unknown env {env!r}; expected one of {ENVS}[/red]")
        raise typer.Exit(code=2)
    try:
        return LabelService(build_settings(env))
    except (StoreError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None


VERDICT_COLOUR = {"ship": "green", "hold": "yellow", "reject": "red"}


def _annotations_for(service: LabelService, task: str, guideline: str) -> list[Annotation]:
    """Annotations for a task at one guideline version, or a refusal naming the versions.

    An empty `guideline` means "whatever the log holds". One version is used; several are refused,
    because a coefficient computed across a guideline edit measures the edit and there is no way to
    tell that from the number afterwards.
    """
    annotations = service.log.for_task(task, service.corpus)
    if not annotations:
        err_console.print(f"[yellow]no annotations for task {task!r}[/yellow]")
        raise typer.Exit(code=2)
    if guideline:
        selected = [a for a in annotations if a.guideline == guideline]
        if not selected:
            versions = sorted({a.guideline for a in annotations})
            err_console.print(
                f"[yellow]no annotations for task {task!r} at guideline {guideline!r}; the log has "
                f"{versions}[/yellow]"
            )
            raise typer.Exit(code=2)
        return selected
    try:
        assert_one_guideline(annotations)
    except AdjudicationError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None
    return annotations


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration, corpus and the quality bar's actual numbers."""
    service = _service(env)
    report = service.status()
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    console.print(f"env: {report['env']}")
    console.print(f"tasks:        {', '.join(report['tasks'])}")
    console.print(
        f"corpus:       {report['items']} items ({report['honeypot_items']} seeded), "
        f"{report['annotations']} annotations"
    )
    console.print(f"guidelines:   in use {report['guidelines_in_use']}, known {report['guidelines_known']}")
    quality = report["quality"]
    console.print(
        f"quality bar:  alpha >= {quality['min_alpha']}"
        + (
            f" on the lower bound of a {quality['interval_confidence']:.0%} interval "
            f"({quality['bootstrap_resamples']} resamples)"
            if quality["require_interval"]
            else " on the point estimate only [yellow](no interval: a small batch can clear this "
            "on noise)[/yellow]"
        )
    )
    console.print(
        f"              {quality['min_annotations_per_item']} annotations per item, coverage >= "
        f"{quality['min_coverage']:.0%}, majority >= {quality['min_majority_support']:.0%}, "
        f"unresolved <= {quality['max_unresolved_share']:.0%}"
    )
    for name, schema in report["schemas"].items():
        kind = "ordinal" if schema["ordinal"] else "nominal"
        console.print(f"  {name:10} {kind:8} {schema['labels']}")


@app.command()
def agreement(
    task: TaskOption = "triage",
    guideline: GuidelineOption = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Raw agreement and the chance-corrected coefficient, side by side.

    Side by side because the comparison is the argument. A report that quotes only the corrected
    figure is asking to be believed; one that quotes only the raw figure is what this repository
    exists to argue against.
    """
    service = _service(env)
    schema = service.corpus.schema_for(task)
    annotations = _annotations_for(service, task, guideline)
    guideline = annotations[0].guideline
    try:
        result, interval = service.pipeline.agreement(annotations, schema)
    except (AgreementError, AdjudicationError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None
    units = to_units(annotations)
    raw = raw_agreement(units)
    payload = {
        "task": task,
        "guideline": guideline,
        "raw_agreement": round(raw, 6),
        "interval": None if interval is None else [round(value, 6) for value in interval],
        **result.dump(),
    }
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return
    console.print(
        f"[bold]{task}[/bold] at guideline {guideline}, {result.units} items, "
        f"{result.annotators} annotators, {result.pairings} pairings"
    )
    console.print(
        "[dim]Everybody's annotations, including annotators `lq batch` would suspend: this command "
        "answers 'what does the raw log say', and the batch applies the quality bar.[/dim]"
    )
    console.print(f"  raw agreement:          {raw:.1%}   [dim]what an annotation tool reports[/dim]")
    console.print(
        f"  Krippendorff's alpha:   {result.coefficient:.3f}"
        + ("" if interval is None else f"   {interval[0]:.3f} to {interval[1]:.3f}")
        + f"   [dim]{result.metric.value}[/dim]"
    )
    console.print(
        f"  prevalence index:       {result.prevalence_index:.3f}   [dim]how lopsided the labels are[/dim]"
    )
    console.print(
        f"  bias index:             {result.bias_index:.3f}   "
        "[dim]how differently the most divergent annotator uses them[/dim]"
    )
    console.print()
    gap = raw - result.coefficient
    console.print(
        f"  the gap is {gap:.1%}: that much of the raw figure is what these label frequencies "
        "would produce by chance."
    )
    if schema.ordinal:
        nominal = krippendorff_alpha(units, Metric.NOMINAL).coefficient
        console.print(
            f"  scored as nominal instead: {nominal:.3f}. This scale is declared ordinal, so "
            "`none vs severe` costs more than `mild vs severe` -- a different question, and the "
            "reason the schema has to say which one is being asked."
        )


@app.command()
def batch(
    task: TaskOption = "triage",
    guideline: GuidelineOption = "",
    exclude: Annotated[
        str, typer.Option("--exclude", help="comma-separated annotators to drop (a what-if)")
    ] = "",
    write: Annotated[bool, typer.Option("--write-gold", help="write the gold labels")] = False,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Apply the quality bar to a batch: ship, hold or reject."""
    service = _service(env)
    dropped = [name.strip() for name in exclude.split(",") if name.strip()]
    try:
        report, gold = service.batch(task, guideline or None, dropped)
    except (AdjudicationError, StoreError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    if as_json:
        console.print_json(json.dumps(report.dump(), default=str))
    else:
        colour = VERDICT_COLOUR[report.verdict.value]
        console.print(f"[{colour}]{report.verdict.value.upper()}[/{colour}] — {report.reason.value}")
        console.print(f"  {report.detail}")
        console.print()
        console.print(
            f"  {report.items} items, {report.annotations} annotations, coverage {report.coverage:.1%}, "
            f"{report.resolved} resolved / {report.unresolved} unresolved"
        )
        if report.agreement:
            interval = (
                "" if report.interval is None else f" [{report.interval[0]:.3f}, {report.interval[1]:.3f}]"
            )
            console.print(
                f"  alpha {float(report.agreement['coefficient']):.3f}{interval}   "
                f"raw {report.raw_agreement:.1%}   "
                f"prevalence {float(report.agreement['prevalence_index']):.2f}   "
                f"bias {float(report.agreement['bias_index']):.2f}"
            )
        if report.suspended:
            console.print(f"  [red]suspended:[/red] {', '.join(report.suspended)}")
        if report.excluded_by_hand:
            console.print(
                f"  [yellow]excluded by hand:[/yellow] {', '.join(report.excluded_by_hand)} — "
                "a what-if, recorded on the report so a batch cannot be quietly passed this way"
            )
    if write:
        path, count = service.write_gold(gold)
        console.print(f"wrote {count} gold labels (including unresolved) to {path}")
    if report.verdict is Verdict.REJECT:
        raise typer.Exit(code=1)


@app.command()
def annotators(
    task: TaskOption = "triage",
    guideline: GuidelineOption = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Who is doing the work, measured without circularity."""
    service = _service(env)
    rows = service.annotators(task, guideline or None)
    if as_json:
        console.print_json(json.dumps(rows, default=str))
        return
    table = Table(title=f"annotators on {task} (guideline {guideline})")
    for column in ("annotator", "items", "loo acc", "loo kappa", "honeypots", "sec", "entropy", "flags"):
        table.add_column(column)
    for row in rows:
        honeypot = (
            "—"
            if row["honeypot_accuracy"] is None
            else f"{float(row['honeypot_accuracy']):.0%} of {row['honeypot_items']}"
        )
        name = f"[red]{row['annotator']}[/red]" if row["suspended"] else str(row["annotator"])
        table.add_row(
            name,
            str(row["items"]),
            f"{float(row['leave_one_out_accuracy']):.3f}",
            f"{float(row['leave_one_out_kappa']):+.3f}",
            honeypot,
            f"{float(row['mean_seconds']):.1f}",
            f"{float(row['label_entropy']):.2f}",
            ", ".join(row["flags"]) or "—",
        )
    console.print(table)
    console.print(
        "[dim]`loo acc` is agreement with the gold label computed from everybody else; "
        "`loo kappa` is the same comparison corrected for that annotator's own label habits. "
        "Read the second one: on a lopsided corpus the first flatters anybody who picks the "
        "majority class.[/dim]"
    )


@app.command()
def queue(
    task: TaskOption = "triage",
    guideline: GuidelineOption = "",
    limit: Annotated[int, typer.Option("--limit")] = 15,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """What a reviewer should look at, worst first."""
    service = _service(env)
    rows = service.queue(task, guideline or None, limit)
    if as_json:
        console.print_json(json.dumps(rows, default=str))
        return
    table = Table(title=f"review queue for {task} — unresolved first, then weakest majorities")
    for column in ("item", "resolution", "label", "support", "distribution", "text"):
        table.add_column(column, overflow="fold")
    for row in rows:
        table.add_row(
            str(row["item_id"]),
            str(row["resolution"]),
            str(row["label"] or "—"),
            f"{float(row['support']):.2f}",
            ", ".join(f"{label} {share:.2f}" for label, share in dict(row["distribution"]).items()),
            str(row["text"])[:70],
        )
    console.print(table)
    console.print(
        "[dim]Work this in order. A cluster of unresolved items is usually one ambiguous rule "
        "rather than many hard items, and fixing the rule is cheaper than relabelling.[/dim]"
    )


@app.command()
def honeypots(task: TaskOption = "triage", env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Honeypot outcomes, per annotator and per item."""
    service = _service(env)
    report = service.honeypots(task)
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    console.print(
        f"{report['honeypot_items']} seeded items, {report['annotations']} annotations, "
        f"accuracy {float(report['accuracy']):.1%}"
    )
    suspects = report["suspect_honeypots"]
    if suspects:
        console.print(f"[yellow]suspect honeypots:[/yellow] {suspects}")
        console.print(f"[dim]{report['note']}[/dim]")


@app.command()
def guidelines(task: TaskOption = "triage", env: EnvOption = "dev") -> None:
    """Which guideline versions the annotations cite, and why they cannot be pooled."""
    service = _service(env)
    annotations = service.log.for_task(task, service.corpus)
    counts: dict[str, int] = {}
    for annotation in annotations:
        counts[annotation.guideline] = counts.get(annotation.guideline, 0) + 1
    table = Table(title=f"guideline versions cited by {task} annotations")
    for column in ("version", "annotations", "summary"):
        table.add_column(column, overflow="fold")
    for version, count in sorted(counts.items()):
        guideline = service.corpus.guideline(task, version)
        table.add_row(version, str(count), "" if guideline is None else guideline.summary.strip())
    console.print(table)
    if len(counts) > 1:
        console.print(
            "[yellow]More than one version is in use.[/yellow] These are answers to different "
            "questions: agreement computed across the edit measures the edit, so `lq batch` "
            "requires --guideline and refuses to pool them."
        )


@app.command(name="eval")
def eval_command(
    env: EnvOption = "test",
    as_json: JsonOption = False,
    baseline_flag: Annotated[bool, typer.Option("--write-baseline")] = False,
) -> None:
    """Run the golden set and apply the quality gate."""
    service = _service(env)
    result = run_eval(service)
    if as_json:
        console.print_json(json.dumps(result.dump(), default=str))
    else:
        console.print(result.render())
    if baseline_flag:
        console.print(f"baseline written to {write_baseline(service.settings, result)}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def demo(env: EnvOption = "dev") -> None:
    """The whole story, executed."""
    _service(env)  # fail fast and with a readable message if the corpus cannot be loaded

    console.rule("1. what is in the corpus")
    status(env=env)

    console.rule("2. raw agreement, and what is left after chance")
    agreement(task="triage", guideline="v1", env=env)

    console.rule("3. the quality bar, with everybody in the batch")
    # A rejected or held batch is the expected outcome here and the point of the step. The exit
    # code is how `lq batch` reports it; the demo carries on to the diagnosis.
    with suppress(typer.Exit):
        batch(task="triage", guideline="v1", env=env)

    console.rule("4. who is doing the work")
    annotators(task="triage", guideline="v1", env=env)

    console.rule("5. the bias index says the disagreement is systematic, so test that")
    console.print(
        "`dev` passes every honeypot, is not fast, and reads 'question about a problem' as "
        "'complaint'. Excluding them is a what-if, not a fix — and it is recorded on the report:"
    )
    with suppress(typer.Exit):
        batch(task="triage", guideline="v1", exclude="dev", env=env)
    console.print(
        "The batch clears the bar without them, which identifies the guideline as the problem. "
        "The fix is the v2 edit (see `lq guidelines`), not removing an annotator."
    )

    console.rule("6. the items a reviewer should see")
    queue(task="triage", guideline="v1", limit=8, env=env)

    console.rule("7. an ordinal scale, scored both ways")
    agreement(task="severity", guideline="v1", env=env)

    console.rule("8. the gate")
    eval_command(env="test")


@app.command()
def serve(
    env: EnvOption = "dev",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:  # pragma: no cover - a server
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from labelq.api.app import create_app  # noqa: PLC0415

    service = _service(env)
    uvicorn.run(create_app(service), host=host, port=port, log_level="warning")


@app.command()
def gold(
    task: TaskOption = "triage",
    guideline: GuidelineOption = "",
    out: Annotated[str, typer.Option("--out", help="where to write the JSONL")] = "",
    env: EnvOption = "dev",
) -> None:
    """Write the gold labels for a batch, including the unresolved ones.

    Including, because a consumer needs to know an item was seen and could not be decided.
    Dropping those rows produces a dataset that looks complete and is missing exactly its hardest
    examples.
    """
    service = _service(env)
    report, labels = service.batch(task, guideline or None)
    if report.verdict is Verdict.REJECT:
        err_console.print(f"[red]this batch was rejected ({report.reason.value})[/red]: {report.detail}")
        err_console.print(
            "Gold labels from a rejected batch are the thing this pipeline exists to stop "
            "shipping, so they are not written. Fix the batch, or pass --env with a "
            "configuration whose bar you can defend."
        )
        raise typer.Exit(code=1)
    path, count = service.write_gold(labels, Path(out) if out else None)
    resolved = sum(1 for label in labels.values() if label.resolved)
    console.print(f"wrote {count} rows to {path} ({resolved} resolved, {count - resolved} unresolved)")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover
        err_console.print("interrupted")
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
