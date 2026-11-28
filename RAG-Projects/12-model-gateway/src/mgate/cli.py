"""`mg` — the command line. Results to stdout, diagnostics to stderr.

The commands that matter during an incident are `mg status` (what is serving, and on
what evidence) and `mg rollback`. The one that matters *before* an incident is
`mg replay`, which is the only way to find out that a candidate is wrong rather than
broken before it touches traffic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mgate.eval.harness import run_eval, write_baseline
from mgate.models import Reason, Verdict
from mgate.registry import RegistryError, allowed_implementations
from mgate.service import GatewayService
from mgate.settings import build_settings

app = typer.Typer(add_completion=False, help=__doc__, no_args_is_help=True)
console = Console(soft_wrap=False)
err_console = Console(stderr=True)

EnvOption = Annotated[str, typer.Option("--env", help="dev | test | staging | prod")]
JsonOption = Annotated[bool, typer.Option("--json", help="machine-readable output")]


def _service(env: str) -> GatewayService:
    try:
        return GatewayService(build_settings(env))
    except (RegistryError, ValueError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None


@app.command()
def models(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Every registered version, its implementation and its behavioural fingerprint."""
    service = _service(env)
    if as_json:
        console.print_json(
            json.dumps(
                {
                    "versions": {
                        reference: version.model_dump()
                        for reference, version in service.registry.versions.items()
                    },
                    "fingerprints": service.registry.fingerprints(),
                    "allowed_implementations": allowed_implementations(),
                },
                default=str,
            )
        )
        return
    table = Table(title="registered model versions")
    for column in ("reference", "implementation", "fingerprint", "identical to", "tags"):
        table.add_column(column)
    for reference, version in sorted(service.registry.versions.items()):
        identical = service.registry.identical_to(reference)
        table.add_row(
            reference,
            version.implementation,
            version.fingerprint(),
            ", ".join(identical) or "—",
            ", ".join(version.tags) or "—",
        )
    console.print(table)
    console.print(f"allow-listed implementations: {', '.join(allowed_implementations())}")


@app.command()
def deployment(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """What is serving, what is under judgement, and what is shadowed."""
    service = _service(env)
    if as_json:
        console.print_json(
            json.dumps(
                {
                    "deployment": service.gateway.deployment.describe(),
                    "variants": [item.model_dump() for item in service.gateway.deployment.variants],
                },
                default=str,
            )
        )
        return
    table = Table(title="deployment")
    for column in ("reference", "role", "weight"):
        table.add_column(column)
    for variant in service.gateway.deployment.variants:
        table.add_row(
            variant.reference,
            variant.role.value,
            "—" if variant.role.value == "shadow" else f"{variant.weight:.0%}",
        )
    console.print(table)
    console.print(f"last known good: {service.gateway.last_known_good.describe()}")


@app.command()
def routing(
    request_id: str,
    entity: Annotated[str, typer.Option("--entity", help="for a sticky deployment")] = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Which variant a given request goes to, and why — computed, not looked up."""
    service = _service(env)
    result = service.explain_routing(request_id, {"entity_id": entity} if entity else {})
    if as_json:
        console.print_json(json.dumps(result, default=str))
        return
    console.print(f"request {request_id} → [bold]{result['chosen']}[/bold]")
    console.print(f"  assignment: {result['assignment']} on key {result['key']!r} (salt {result['salt']!r})")
    console.print(f"  position:   {result['position']:.6f}")
    table = Table(title="buckets")
    for column in ("reference", "role", "range"):
        table.add_column(column)
    for item in result["buckets"]:
        start, end = item["range"]
        table.add_row(item["reference"], item["role"], f"[{start:.4f}, {end:.4f})")
    console.print(table)
    if result["shadows"]:
        console.print(f"  shadows (copies, never returned): {', '.join(result['shadows'])}")


@app.command()
def simulate(
    requests: Annotated[int, typer.Option("--requests", "-n")] = 300,
    canary: Annotated[str, typer.Option("--canary", help="deploy this as a canary first")] = "",
    weight: Annotated[float, typer.Option("--weight")] = 0.5,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Send synthetic traffic through the gateway and report what it decided.

    Synthetic and deterministic: the features are a function of the request index, so
    two runs of this command produce the same decision. A simulator whose output
    changes every run cannot be used to demonstrate anything.
    """
    service = _service(env)
    if canary:
        try:
            service.deploy_canary(canary, weight)
        except (RegistryError, ValueError) as exc:
            err_console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=2) from None

    served: dict[str, int] = {}
    failures = 0
    for index in range(requests):
        features = {
            "amount": 50.0 + (index * 37) % 900,
            "velocity_24h": index % 7,
            "is_new_device": index % 3 == 0,
        }
        try:
            result = service.predict(features, f"sim-{index}")
            served[result.reference] = served.get(result.reference, 0) + 1
        except Exception:
            failures += 1

    decision = service.gateway.decisions[-1] if service.gateway.decisions else None
    payload = {
        "requests": requests,
        "served": served,
        "failed": failures,
        "deployment": service.gateway.deployment.describe(),
        "decision": None if decision is None else decision.dump(),
        "rollbacks": [record.model_dump() for record in service.gateway.rollbacks],
    }
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return

    table = Table(title=f"{requests} synthetic requests")
    for column in ("variant", "served"):
        table.add_column(column)
    for reference, count in sorted(served.items()):
        table.add_row(reference, str(count))
    if failures:
        table.add_row("[red]failed[/red]", str(failures))
    console.print(table)
    console.print(f"deployment now: {service.gateway.deployment.describe()}")
    if decision is None:
        console.print("[yellow]no evaluation ran: not enough traffic between looks[/yellow]")
    else:
        colour = {"promote": "green", "rollback": "red", "hold": "yellow"}[decision.verdict.value]
        console.print(f"[{colour}]{decision.verdict.value}[/{colour}] — {decision.reason.value}")
        console.print(f"  {decision.detail}")
    for record in service.gateway.rollbacks:
        console.print(
            f"[red]rolled back[/red] {record.from_deployment} → {record.to_deployment} "
            f"(registry read: {record.used_registry})"
        )


@app.command()
def replay(
    reference: str,
    log: Annotated[
        str, typer.Option("--log", help="JSONL of logged requests; the in-memory log otherwise")
    ] = "",
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """Score logged traffic with a version and compare against what was served.

    The only check that finds a model which is *wrong* rather than broken: a drifted
    model never errors, is never slow, and passes every guardrail.
    """
    service = _service(env)
    if not service.gateway.request_log and not log:
        err_console.print(
            "[yellow]nothing to replay: this process has served no traffic. Run `mg simulate` "
            "first, or pass --log with a JSONL file.[/yellow]"
        )
        raise typer.Exit(code=2)
    try:
        result = service.replay(reference, Path(log) if log else None)
    except (RegistryError, ValueError, OSError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from None

    if as_json:
        console.print_json(json.dumps(result.model_dump() | {"agreement": result.agreement}, default=str))
        return
    console.print(f"replayed {result.requests} requests through {reference}")
    console.print(f"  agreement:                {result.agreement:.1%}")
    console.print(f"  mean absolute difference: {result.mean_absolute_difference}")
    if result.errors:
        console.print(f"  [red]{len(result.errors)} request(s) raised[/red]")
    for item in result.differed[:5]:
        console.print(
            f"  {item['request_id']}: served {item['logged']} → replayed {item['replayed']} "
            f"(Δ {item['difference']})"
        )


@app.command()
def status(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Configuration, deployment and the decision rule's actual parameters."""
    service = _service(env)
    report = service.status()
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    console.print(f"env: {report['env']}")
    console.print(f"deployment:      {report['deployment']}")
    console.print(f"last known good: {report['last_known_good']}")
    decision = report["decision"]
    console.print(
        f"decision rule:   alpha {decision['alpha']} over {decision['max_looks']} looks → "
        f"per-look boundary {decision['per_look_boundary']}, margin {decision['margin']:.1%}, "
        f"evaluating every {decision['evaluate_every']} requests"
    )
    routing = report["routing"]
    console.print(f"routing:         {routing['assignment']} (sticky key {routing['sticky_key']})")
    console.print(
        f"shadow:          enabled={report['shadow']['enabled']} "
        f"sample_rate={report['shadow']['sample_rate']} max_concurrency={report['shadow']['max_concurrency']}"
    )
    console.print(
        f"observations:    {report['observations']}  decisions: {report['decisions']}  "
        f"rollbacks: {report['rollbacks']}"
    )


@app.command()
def balance(
    samples: Annotated[int, typer.Option("--samples")] = 20000,
    env: EnvOption = "dev",
    as_json: JsonOption = False,
) -> None:
    """The realised traffic share per variant, over synthetic keys."""
    service = _service(env)
    realised = service.balance(samples)
    if as_json:
        console.print_json(json.dumps(realised))
        return
    table = Table(title=f"realised shares over {samples:,} keys")
    for column in ("variant", "configured", "realised", "error"):
        table.add_column(column)
    for variant in service.gateway.deployment.live():
        got = realised.get(variant.reference, 0.0)
        table.add_row(
            variant.reference,
            f"{variant.weight:.2%}",
            f"{got:.2%}",
            f"{got - variant.weight:+.2%}",
        )
    console.print(table)


@app.command()
def boundary(env: EnvOption = "dev") -> None:
    """What the sequential correction actually costs, at this configuration.

    Printed as a command because the number nobody believes until they see it is the
    difference between the nominal alpha and the per-look boundary.
    """
    service = _service(env)
    settings = service.settings.decision
    from mgate.decide import pocock_boundary, required_sample_size  # noqa: PLC0415

    console.print(f"alpha {settings.alpha} spread over {settings.max_looks} planned looks")
    console.print(f"  per-look boundary: {pocock_boundary(settings.alpha, settings.max_looks):.6f}")
    console.print(f"  naive alternative: {settings.alpha} at every look, which is not an alpha at all")
    console.print()
    table = Table(title="requests needed per arm, by baseline error rate")
    for column in ("baseline rate", "required sample"):
        table.add_column(column)
    for rate in (0.001, 0.01, 0.05, 0.10, 0.20):
        table.add_row(
            f"{rate:.1%}",
            f"{required_sample_size(rate, settings.margin, settings.alpha, settings.power):,}",
        )
    console.print(table)
    console.print(
        f"at a {settings.margin:.1%} non-inferiority margin. A rarer failure needs more traffic to "
        "measure, which is why this is derived rather than a constant."
    )


@app.command()
def health(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Is anything under judgement, and has anything rolled back."""
    service = _service(env)
    report = service.health()
    if as_json:
        console.print_json(json.dumps(report, default=str))
        return
    for key, value in report.items():
        console.print(f"{key}: {value}")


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
def demo(env: EnvOption = "test") -> None:
    """The whole story, executed."""
    service = _service(env)

    console.rule("1. what is registered")
    models(env=env)

    console.rule("2. what the sequential correction costs")
    boundary(env=env)

    console.rule("3. a shadow sees the traffic and never answers a caller")
    deployment(env=env)
    for index in range(30):
        service.predict(
            {"amount": 100.0 + index * 11, "velocity_24h": index % 5, "is_new_device": index % 2},
            f"d-{index}",
        )
    served = {reference: stats["requests"] for reference, stats in service.status()["variants"].items()}
    console.print(f"after 30 requests, observations per variant: {served}")
    console.print("the shadow has as many observations as the baseline, and answered nothing")

    console.rule("4. a broken canary is stopped by the guardrail")
    simulate(requests=200, canary="fraud:v3-flaky", weight=0.5, env=env)

    console.rule("5. a drifted candidate passes every guardrail and fails replay")
    fresh = _service(env)
    # fraud:v2 serves first, because fraud:v4-drifted *is* fraud:v2 shifted by 0.25.
    # Replaying it against traffic logged by the rules baseline would also disagree -- and
    # it would disagree because a threshold rule and a logistic model are different models,
    # which is not drift. The comparison has to hold the architecture still.
    fresh.deploy_canary("fraud:v2", 0.5)
    fresh.promote("fraud:v2")
    for index in range(60):
        fresh.predict(
            {"amount": 90.0 + index * 7, "velocity_24h": index % 6, "is_new_device": index % 2},
            f"r-{index}",
        )
    control = fresh.replay("fraud:v2")
    result = fresh.replay("fraud:v4-drifted")
    console.print(
        f"replaying 60 logged requests through the serving version: agreement "
        f"{control.agreement:.0%} — the log is reproducible, so a difference means something"
    )
    console.print(
        f"replaying the same 60 through fraud:v4-drifted: agreement "
        f"{result.agreement:.0%}, mean absolute difference {result.mean_absolute_difference}"
    )
    console.print("no errors, no latency, every guardrail green — and every answer different")

    console.rule("6. the gate")
    eval_command(env=env)


@app.command()
def rollback(env: EnvOption = "dev", as_json: JsonOption = False) -> None:
    """Return to the last known good deployment, now, using nothing but memory."""
    service = _service(env)
    record = service.gateway.rollback(Reason.GUARDRAIL_ERRORS, "manual rollback via the CLI")
    if as_json:
        console.print_json(json.dumps(record.model_dump(), default=str))
        return
    console.print(f"{record.from_deployment} → {record.to_deployment}")
    console.print(f"registry read: {record.used_registry}")


@app.command()
def serve(
    env: EnvOption = "dev",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:  # pragma: no cover - a server
    """Run the HTTP API."""
    import uvicorn  # noqa: PLC0415

    from mgate.api.app import create_app  # noqa: PLC0415

    service = _service(env)
    uvicorn.run(create_app(service), host=host, port=port, log_level="warning")


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover
        err_console.print("interrupted")
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()


_ = Verdict  # re-exported for `mg` scripting; kept so the import is not "unused"
