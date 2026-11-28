"""`fsctl` — the command line. Results to stdout, diagnostics to stderr.

Every command here is one somebody needs during an incident, and the two that
matter most are `explain` (why is this feature that value) and `skew` (do the two
paths still agree). `describe` and `lineage` are the ones needed *before* an
incident, when deciding whether a feature can be deleted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from fstore.eval.harness import DatasetMismatchError, run_eval, write_baseline
from fstore.models import LeakageError
from fstore.registry import RegistryError
from fstore.service import FeatureStore
from fstore.settings import build_settings

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)
# Results go to stdout; `err_console` is for anything a pipe should not see.
console = Console(soft_wrap=False)
err_console = Console(stderr=True)

EnvOption = Annotated[str, typer.Option("--env", help="dev | test | staging | prod")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]


def _store(env: str) -> FeatureStore:
    try:
        return FeatureStore(build_settings(env))
    except (RegistryError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None


def _duration(value: Any) -> str:
    """`8d`, `30h`, `90m` — the way the registry declares them.

    `str(timedelta)` renders eight days as "8 days, 0:00:00", which wraps in a
    table and reads nothing like the `8d` in `features.yaml`. A value that is
    written one way and displayed another is a value people mistype.
    """
    if value is None:
        return "—"
    seconds = int(value.total_seconds())
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds % size == 0 and seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def _instant(value: str | None) -> Any:
    if not value:
        return None
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.to_pydatetime()


@app.command()
def describe(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Entities, views, versions, TTLs and freshness SLAs."""
    store = _store(env)
    if as_json:
        console.print_json(json.dumps({"views": store.registry.versions(), **store.status()}, default=str))
        return
    table = Table(title="feature views")
    for column in ("view", "entity", "features", "ttl", "freshness sla", "online", "version", "owner"):
        table.add_column(column)
    for name, view in sorted(store.registry.views.items()):
        table.add_row(
            name,
            view.entity,
            str(len(view.features)),
            _duration(view.ttl),
            _duration(view.freshness_sla),
            "yes" if view.online else "no",
            view.definition_hash(),
            view.owner or "—",
        )
    console.print(table)


@app.command()
def lineage(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Every feature, its source, its owner and whether it is PII-derived."""
    store = _store(env)
    rows = [item.model_dump() for item in store.registry.lineage()]
    if as_json:
        console.print_json(json.dumps(rows, default=str))
        return
    table = Table(title="lineage")
    for column in ("reference", "source", "dtype", "pii", "ttl", "owner"):
        table.add_column(column)
    for item in rows:
        table.add_row(
            str(item["reference"]),
            str(item["source"]),
            str(item["dtype"]),
            "yes" if item["pii_derived"] else "—",
            "—" if item["ttl_seconds"] is None else f"{int(item['ttl_seconds']) // 86400}d",
            str(item["owner"]) or "—",
        )
    console.print(table)


@app.command()
def build(
    references: Annotated[list[str], typer.Argument(help="view:feature, or view:*")],
    spine: Annotated[str, typer.Option("--spine", help="parquet/csv with the join keys and as_of")],
    out: Annotated[str, typer.Option("--out", help="write the training set here")] = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
    naive: Annotated[bool, typer.Option("--naive", help="the WRONG join, for comparison only")] = False,
) -> None:
    """Build a point-in-time correct training set from a spine."""
    store = _store(env)
    try:
        frame, metadata = store.training_set(store.load_spine(spine), references, naive=naive)
    except LeakageError as exc:
        err_console.print(f"[red]refused:[/red] {exc}")
        raise typer.Exit(code=1) from None
    except (RegistryError, ValueError, FileNotFoundError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False) if path.suffix == ".parquet" else frame.to_csv(path, index=False)

    if as_json:
        console.print_json(json.dumps(metadata.summary(), default=str))
        return
    if naive:
        err_console.print(
            "[yellow]this training set is NOT point-in-time correct; --naive exists for the "
            "comparison in scripts/leakage_demo.py[/yellow]"
        )
    table = Table(title=f"{metadata.rows} rows — {metadata.entity}")
    for column in ("feature", "null", "expired", "unknowable", "version"):
        table.add_column(column)
    for reference in sorted(metadata.null_rate):
        view = reference.split(":")[0]
        table.add_row(
            reference,
            f"{metadata.null_rate[reference]:.3f}",
            f"{metadata.expired_rate.get(reference, 0.0):.3f}",
            f"{metadata.unknowable_rate.get(reference, 0.0):.3f}",
            metadata.feature_versions.get(view, "—"),
        )
    console.print(table)
    console.print(f"window {metadata.as_of_min.isoformat()} → {metadata.as_of_max.isoformat()}")
    console.print(f"spine  {metadata.spine_hash}")
    if out:
        console.print(f"wrote  {out}")


@app.command()
def explain(
    reference: str,
    key: str,
    at: Annotated[str, typer.Option("--at", help="the as-of instant, ISO-8601")],
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Why a feature has the value it has at an instant — including what was rejected."""
    store = _store(env)
    try:
        result = store.explain(reference, key, at)
    except (RegistryError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    if as_json:
        console.print_json(json.dumps(result, default=str))
        return
    console.print(f"{reference} for {key} as of {result['as_of']}")
    console.print(f"  value: {result['value']!r}")
    console.print(f"  ttl:   {result['ttl'] or '—'}")  # already a string from `explain`
    if result["rejected_as_unknowable"]:
        console.print(
            f"  [yellow]{result['rejected_as_unknowable']} row(s) rejected as not yet arrived[/yellow]"
        )
    table = Table(title="candidates (most recent last)")
    for column in ("event_time", "created_time", "value", "verdict"):
        table.add_column(column)
    for candidate in result["candidates"]:
        style = "green" if candidate["verdict"] == "eligible" else ""
        table.add_row(
            str(candidate["event_time"]),
            str(candidate["created_time"]),
            str(candidate["value"]),
            candidate["verdict"],
            style=style,
        )
    console.print(table)


@app.command()
def materialise(
    view: Annotated[str, typer.Option("--view", help="one view, or all when omitted")] = "",
    at: Annotated[str, typer.Option("--at", help="the as-of instant; now when omitted")] = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Publish the latest knowable values to the online store."""
    store = _store(env)
    try:
        reports = store.materialise(view or None, _instant(at))
    except (RegistryError, ValueError, LeakageError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    if as_json:
        console.print_json(json.dumps(reports, default=str))
        return
    table = Table(title="materialised")
    for column in ("view", "keys", "values", "written", "skipped older", "no knowable value"):
        table.add_column(column)
    for report in reports:
        table.add_row(
            str(report["view"]),
            str(report["keys"]),
            str(report["values"]),
            str(report["written"]),
            str(report["skipped_older"]),
            str(report["no_knowable_value"]),
        )
    console.print(table)


@app.command("get")
def get_features(
    entity: str,
    keys: Annotated[list[str], typer.Argument(help="entity keys")],
    refs: Annotated[list[str], typer.Option("--ref", help="view:feature, repeatable")],
    at: Annotated[str, typer.Option("--at")] = "",
    pii: Annotated[bool, typer.Option("--pii", help="include PII-derived features")] = False,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Read features the way serving reads them, with freshness."""
    store = _store(env)
    scopes = frozenset({store.settings.redaction.pii_scope}) if pii else frozenset()
    try:
        vectors = store.serve(entity, list(keys), list(refs), as_of=_instant(at), scopes=scopes)
    except (RegistryError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    if as_json:
        console.print_json(json.dumps([vector.model_dump() for vector in vectors], default=str))
        return
    table = Table(title=f"{entity} features")
    for column in ("key", "feature", "value", "freshness", "age", "event_time"):
        table.add_column(column)
    for vector in vectors:
        for reference, served in sorted(vector.values.items()):
            table.add_row(
                vector.entity_key,
                reference,
                "—" if served.value is None else str(served.value),
                served.freshness.value,
                "—" if served.age_seconds is None else f"{served.age_seconds / 3600:.1f}h",
                "—" if served.event_time is None else served.event_time.isoformat(),
            )
    console.print(table)
    for vector in vectors:
        if vector.degraded_reason:
            console.print(f"[yellow]{vector.entity_key}: {vector.degraded_reason}[/yellow]")


@app.command()
def skew(
    view: str,
    at: Annotated[str, typer.Option("--at")] = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Compare the offline and online values for one view at one instant."""
    store = _store(env)
    try:
        report = store.skew(view, as_of=_instant(at))
    except (RegistryError, ValueError, LeakageError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None
    if as_json:
        console.print_json(json.dumps(report.model_dump(), default=str))
    else:
        console.print(
            f"{view}: checked {report.checked}, {len(report.mismatches)} mismatch(es), "
            f"{len(report.missing_online)} missing online"
        )
        for item in report.mismatches[:10]:
            console.print(
                f"  [red]{item['key']} {item['reference']}: "
                f"offline {item['offline']!r} vs online {item['online']!r}[/red]"
            )
        for item in report.missing_online[:10]:
            console.print(f"  [yellow]{item['key']} {item['reference']}: {item['detail']}[/yellow]")
        if report.ok:
            console.print("[green]no skew[/green]")
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def health(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Is serving trustworthy right now, per view, against each view's SLA."""
    store = _store(env)
    report = store.health()
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    console.print(
        f"env {report['env']} · online reachable: {report['online_reachable']} · "
        f"breaker open: {report['breaker_open']}"
    )
    table = Table(title="freshness against sla")
    for column in ("view", "newest event", "age", "sla", "within sla"):
        table.add_column(column)
    for name, entry in sorted(report["views"].items()):
        table.add_row(
            name,
            str(entry["newest_event_time"] or "—"),
            "—" if entry["age_seconds"] is None else f"{entry['age_seconds'] / 3600:.1f}h",
            f"{entry['sla_seconds'] / 3600:.0f}h",
            {True: "yes", False: "NO", None: "—"}[entry["within_sla"]],
        )
    console.print(table)
    if any(entry["within_sla"] is False for entry in report["views"].values()):
        raise typer.Exit(code=1)


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration and store contents, for a bug report."""
    store = _store(env)
    report = store.status()
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    for key, value in report.items():
        console.print(f"{key}: {value}")


@app.command(name="eval")
def eval_command(
    env: EnvOption = "test",
    as_json: JsonOption = False,
    baseline: Annotated[bool, typer.Option("--write-baseline")] = False,
) -> None:
    """Run the golden set and apply the quality gate."""
    store = _store(env)
    try:
        result = run_eval(store)
    except DatasetMismatchError as exc:
        err_console.print(f"[red]cannot evaluate:[/red] {exc}")
        raise typer.Exit(code=2) from None
    if as_json:
        console.print_json(json.dumps(result.dump(), default=str))
    else:
        console.print(result.render())
    if baseline:
        console.print(f"baseline written to {write_baseline(store.settings, result)}")
    if not result.passed:
        raise typer.Exit(code=1)


@app.command()
def demo(env: EnvOption = "test") -> None:
    """The whole story, executed: the join, the leak, serving, skew, the gate."""
    store = _store(env)
    store.store.clear()

    console.rule("1. what is defined")
    describe(env=env)

    console.rule("2. a feature at an instant, and what was rejected")
    explain("merchant_risk:risk_score", "m01", at="2026-03-17T03:00:00Z", env=env)
    console.print("\n[bold]The same feature nine hours later — the restatement has arrived:[/bold]\n")
    explain("merchant_risk:risk_score", "m01", at="2026-03-17T12:00:00Z", env=env)

    console.rule("3. a training set, with its nulls accounted for")
    build(["merchant_risk:risk_score", "customer_txn_7d:*"], spine="labels.parquet", env=env)

    console.rule("4. serving, with freshness")
    materialise(at="2026-03-15T12:00:00Z", env=env)
    get_features(
        "merchant",
        ["m01", "m02", "m03"],
        refs=["merchant_risk:risk_score"],
        at="2026-03-15T12:00:00Z",
        env=env,
    )

    console.rule("5. do the two paths agree")
    for view in ("customer_profile", "customer_txn_7d"):
        store.store.clear_view(view)
        store.materialise(view, _instant("2026-03-15T12:00:00Z"))
        skew(view, at="2026-03-15T12:00:00Z", env=env)

    console.rule("6. the gate")
    try:
        eval_command(env=env)
    except SystemExit as exc:  # typer.Exit
        if getattr(exc, "code", 0):
            raise


@app.command()
def serve(
    env: EnvOption = "dev",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:  # pragma: no cover - a server
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from fstore.api.app import create_app  # noqa: PLC0415

    store = _store(env)
    uvicorn.run(create_app(store), host=host, port=port, log_level="warning")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover
        err_console.print("interrupted")
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
