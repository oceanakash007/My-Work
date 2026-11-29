"""ragctl — platform operator CLI.

Every command that touches tenant data takes a scope, because there is no
unscoped code path in this platform. The CLI mints a local token for itself in
dev/test; in staging and prod it refuses to mint and expects a real one, so the
convenience path cannot quietly become the production path.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import typer

from ragplatform.api.auth import mint_token
from ragplatform.eval.harness import (
    compare_to_baseline,
    evaluate,
    load_golden,
    write_baseline,
    write_report,
)
from ragplatform.logging_setup import configure_logging, set_request_id
from ragplatform.models import AccessScope, Role, TenantPolicy
from ragplatform.service import PlatformService, QueryBlockedError
from ragplatform.settings import build_settings
from ragplatform.store.conformance import run_conformance
from ragplatform.telemetry import configure_tracing

app = typer.Typer(
    name="ragctl",
    help="Operate the enterprise RAG platform: tenants, ingestion, queries, audit, eval.",
    no_args_is_help=True,
    add_completion=False,
)
tenant_app = typer.Typer(help="Tenant lifecycle.")
audit_app = typer.Typer(help="Audit log inspection and export.")
app.add_typer(tenant_app, name="tenant")
app.add_typer(audit_app, name="audit")


def _boot(env: str | None, quiet: bool = False) -> PlatformService:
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
    return PlatformService(settings)


def _scope(tenant: str, roles: str, principal: str) -> AccessScope:
    parsed: set[Role] = set()
    for raw in roles.split(","):
        name = raw.strip()
        if not name:
            continue
        try:
            parsed.add(Role(name))
        except ValueError as exc:
            valid = ", ".join(r.value for r in Role)
            raise typer.BadParameter(f"unknown role {name!r}; valid roles: {valid}") from exc
    return AccessScope(tenant_id=tenant, principal=principal, roles=frozenset(parsed))


# --------------------------------------------------------------------------- #
# Tenants
# --------------------------------------------------------------------------- #


@tenant_app.command("create")
def tenant_create(
    tenant_id: str,
    name: str = typer.Option(..., "--name"),
    budget: float = typer.Option(0.0, "--monthly-budget-usd"),
    no_routing: bool = typer.Option(False, "--no-routing", help="Pin to the capable model."),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Onboard a tenant."""
    service = _boot(env, quiet=True)
    try:
        actor = _scope(tenant_id, "platform_admin", "ragctl")
        policy = TenantPolicy(monthly_budget_usd=budget, allow_model_routing=not no_routing)
        tenant = service.tenants.create(tenant_id, name, policy=policy, scope=actor)
        typer.secho(f"created tenant {tenant.tenant_id} ({tenant.name})", fg=typer.colors.GREEN)
    finally:
        service.close()


@tenant_app.command("list")
def tenant_list(env: str | None = typer.Option(None, "--env")) -> None:
    service = _boot(env, quiet=True)
    try:
        for tenant in service.tenants.list(include_inactive=True):
            status = "active" if tenant.active else "OFFBOARDED"
            typer.echo(
                f"{tenant.tenant_id:14} {status:11} chunks={service.store.count(tenant.tenant_id):<6} {tenant.name}"
            )
    finally:
        service.close()


@tenant_app.command("policy")
def tenant_policy(
    tenant_id: str,
    set_pii: str | None = typer.Option(None, "--set-pii", help="e.g. ssn=tokenize,email=allow"),
    cache_ttl: int | None = typer.Option(None, "--cache-ttl"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Show or change a tenant's governance policy. Every change is audited."""
    service = _boot(env, quiet=True)
    try:
        if set_pii is None and cache_ttl is None:
            typer.echo(service.tenants.policy(tenant_id).model_dump_json(indent=2))
            return

        changes: dict[str, object] = {}
        if set_pii:
            actions = {}
            for pair in set_pii.split(","):
                kind, _, action = pair.partition("=")
                actions[kind.strip()] = action.strip()
            changes["pii_actions"] = actions
        if cache_ttl is not None:
            changes["cache_ttl_seconds"] = cache_ttl

        actor = _scope(tenant_id, "platform_admin", "ragctl")
        service.tenants.update_policy(tenant_id, changes, scope=actor)
        # Policy affects indexed text and answers, so cached answers made under
        # the old policy are now wrong.
        dropped = service.cache.invalidate_tenant(tenant_id)
        typer.secho(f"policy updated; {dropped} cached answers invalidated", fg=typer.colors.GREEN)
    finally:
        service.close()


@tenant_app.command("offboard")
def tenant_offboard(
    tenant_id: str,
    yes: bool = typer.Option(False, "--yes", help="Confirm data deletion."),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Delete a tenant's data. The audit trail is retained deliberately."""
    service = _boot(env, quiet=True)
    try:
        if not yes:
            typer.secho(
                f"This deletes every chunk for {tenant_id}. Re-run with --yes.",
                fg=typer.colors.YELLOW,
            )
            raise typer.Exit(code=1)
        actor = _scope(tenant_id, "platform_admin", "ragctl")
        result = service.offboard_tenant(actor, tenant_id)
        typer.secho(
            f"offboarded {tenant_id}: {result['chunks_removed']} chunks removed, "
            f"{result['cache_entries_invalidated']} cache entries dropped. "
            "Audit records retained.",
            fg=typer.colors.GREEN,
        )
    finally:
        service.close()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


@app.command()
def ingest(
    path: str,
    tenant: str = typer.Option(..., "--tenant"),
    acl: str = typer.Option("reader", "--acl", help="Comma-separated roles that may read it."),
    classification: str = typer.Option("internal", "--classification"),
    force: bool = typer.Option(False, "--force"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Ingest a file or directory for a tenant, with an explicit ACL."""
    service = _boot(env)
    try:
        actor = _scope(tenant, "tenant_admin", "ragctl")
        roles = {Role(r.strip()) for r in acl.split(",") if r.strip()}
        result = service.ingest(actor, path, acl=roles, classification=classification, force=force)
        typer.secho(
            f"{result.documents_indexed} indexed, {result.documents_skipped} unchanged, "
            f"{result.chunks_added} chunks in {result.duration_ms:.0f} ms",
            fg=typer.colors.GREEN,
        )
        if result.pii_found:
            typer.secho(f"PII handled: {result.pii_found}", fg=typer.colors.YELLOW)
    except FileNotFoundError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    finally:
        service.close()


@app.command()
def query(
    question: str,
    tenant: str = typer.Option(..., "--tenant"),
    roles: str = typer.Option("reader", "--roles"),
    principal: str = typer.Option("ragctl@local", "--principal"),
    top_k: int = typer.Option(5, "--top-k"),
    show_json: bool = typer.Option(False, "--json"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Ask a question as a specific tenant and role."""
    service = _boot(env, quiet=True)
    try:
        scope = _scope(tenant, roles, principal)
        answer = service.query(scope, question, top_k=top_k)
    except QueryBlockedError as exc:
        typer.secho(f"blocked: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    else:
        if show_json:
            typer.echo(answer.model_dump_json(indent=2))
            return
        typer.echo(answer.text)
        if answer.citations:
            typer.secho("\nSources:", fg=typer.colors.CYAN, bold=True)
            for citation in answer.citations:
                typer.echo(f"  [{citation.marker}] {citation.doc_id} (p.{citation.page})")
        diagnostics = answer.diagnostics
        typer.secho(
            f"\ncache={diagnostics.cache} "
            f"tier={diagnostics.routing.tier if diagnostics.routing else '-'} "
            f"provider={diagnostics.llm_provider} "
            f"attribution={answer.attribution.attribution_rate:.2f}"
            f"{'  [FLAGGED]' if answer.attribution.flagged else ''}"
            f"{'  [DEGRADED]' if diagnostics.degraded else ''}",
            fg=typer.colors.BRIGHT_BLACK,
        )
    finally:
        service.close()


@app.command()
def token(
    tenant: str = typer.Option(..., "--tenant"),
    roles: str = typer.Option("reader", "--roles"),
    subject: str = typer.Option("dev@example.com", "--subject"),
    ttl: int = typer.Option(3600, "--ttl"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Mint a development JWT. Refuses outside dev/test."""
    settings = build_settings(env)
    parsed = {Role(r.strip()) for r in roles.split(",") if r.strip()}
    try:
        typer.echo(mint_token(settings, subject, tenant, parsed, ttl_seconds=ttl))
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #


@audit_app.command("verify")
def audit_verify(env: str | None = typer.Option(None, "--env")) -> None:
    """Recompute the whole hash chain."""
    service = _boot(env, quiet=True)
    try:
        valid, problems = service.audit.verify_chain()
        checkpoint = service.audit.checkpoint()
        if valid:
            typer.secho(
                f"chain OK: {checkpoint['records']} records, head {checkpoint['head_hash'][:16]}…",
                fg=typer.colors.GREEN,
            )
        else:
            typer.secho("CHAIN INVALID", fg=typer.colors.RED, bold=True)
            for problem in problems:
                typer.secho(f"  - {problem}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
    finally:
        service.close()


@audit_app.command("export")
def audit_export(
    tenant: str = typer.Option(..., "--tenant"),
    out: Path = typer.Option(Path("audit-export.jsonl"), "--out"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Export one tenant's records for a compliance request."""
    service = _boot(env, quiet=True)
    try:
        written = service.audit.export(tenant, out)
        typer.secho(f"exported {written} records to {out}", fg=typer.colors.GREEN)
    finally:
        service.close()


@audit_app.command("review")
def audit_review(
    tenant: str = typer.Option(..., "--tenant"),
    principal_hash: str = typer.Option(..., "--principal-hash"),
    days: int = typer.Option(30, "--days"),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """ "What did this person see?" — the access review a regulator asks for."""
    service = _boot(env, quiet=True)
    try:
        now = datetime.now(UTC)
        typer.echo(
            json.dumps(
                service.audit.what_did_they_see(
                    tenant, principal_hash, now - timedelta(days=days), now
                ),
                indent=2,
            )
        )
    finally:
        service.close()


# --------------------------------------------------------------------------- #
# Quality and conformance
# --------------------------------------------------------------------------- #


@app.command("eval")
def run_eval(
    update_baseline: bool = typer.Option(False, "--update-baseline"),
    no_gate: bool = typer.Option(False, "--no-gate", help="Report without failing."),
    env: str | None = typer.Option(None, "--env"),
) -> None:
    """Run the golden set and the prod promotion gate."""
    service = _boot(env, quiet=True)
    try:
        settings = service.settings
        examples = load_golden(settings.resolved_path(settings.eval.golden_path))
        report = evaluate(service, examples)
        report_path = settings.resolved_path(settings.eval.report_path)
        write_report(report, report_path)

        typer.secho(f"\nGolden set: {report.n_examples} examples", bold=True)
        for metric, floor in report.thresholds.items():
            value = float(getattr(report, metric))
            ok = value >= floor
            typer.secho(
                f"  {metric:<18} {value:.3f}  (threshold {floor:.2f})  {'PASS' if ok else 'FAIL'}",
                fg=typer.colors.GREEN if ok else typer.colors.RED,
            )
        typer.echo(f"  {'answer_rate':<18} {report.answer_rate:.3f}")

        if report.leaks:
            typer.secho("\nISOLATION LEAKS:", fg=typer.colors.RED, bold=True)
            for leak in report.leaks:
                typer.secho(f"  - {leak}", fg=typer.colors.RED)

        baseline_path = settings.resolved_path(settings.eval.baseline_path)
        ok, notes = compare_to_baseline(report, baseline_path, settings.eval.max_regression)
        if notes:
            typer.secho("\nBaseline comparison:", bold=True)
            for note in notes:
                typer.secho(f"  {note}", fg=typer.colors.GREEN if ok else typer.colors.RED)

        typer.echo(f"\nreport: {report_path} | {report_path.with_suffix('.md')}")

        if update_baseline:
            write_baseline(report, baseline_path)
            typer.secho(f"baseline updated: {baseline_path}", fg=typer.colors.GREEN)

        if not no_gate and (not report.passed or not ok):
            typer.secho("\nPROMOTION GATE FAILED", fg=typer.colors.RED, bold=True)
            for failure in report.failures():
                typer.secho(f"  - {failure}", fg=typer.colors.RED)
            raise typer.Exit(code=1)
    finally:
        service.close()


@app.command()
def conformance(env: str | None = typer.Option(None, "--env")) -> None:
    """Run the ACL conformance suite against the configured backend.

    A backend that has not passed this must not hold multi-tenant data.
    """
    settings = build_settings(env)
    configure_logging("ERROR", False)
    import tempfile  # noqa: PLC0415

    from ragplatform.store.embedded import EmbeddedVectorStore  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp())
    counter = {"n": 0}

    def make(dimensions: int):  # type: ignore[no-untyped-def]
        counter["n"] += 1
        if settings.store.backend == "embedded":
            return EmbeddedVectorStore(tmp / f"conf{counter['n']}.sqlite3", dimensions)
        if settings.store.backend == "milvus":
            from ragplatform.store.milvus import MilvusVectorStore  # noqa: PLC0415

            return MilvusVectorStore(
                uri=settings.store.uri,
                collection=f"conformance_{counter['n']}",
                dimensions=dimensions,
            )
        from ragplatform.store.elastic import ElasticVectorStore  # noqa: PLC0415

        return ElasticVectorStore(
            uri=settings.store.uri, index=f"conformance-{counter['n']}", dimensions=dimensions
        )

    failures = run_conformance(make)
    if failures:
        typer.secho(
            f"{settings.store.backend} FAILED the ACL conformance suite:",
            fg=typer.colors.RED,
            bold=True,
        )
        for failure in failures:
            typer.secho(f"  - {failure}", fg=typer.colors.RED)
        raise typer.Exit(code=1)
    typer.secho(f"{settings.store.backend}: conformant", fg=typer.colors.GREEN)


@app.command()
def stats(env: str | None = typer.Option(None, "--env")) -> None:
    """Platform health and per-tenant counts."""
    service = _boot(env, quiet=True)
    try:
        ok, detail = service.health()
        typer.secho(
            f"status: {'ok' if ok else 'DEGRADED'}",
            fg=typer.colors.GREEN if ok else typer.colors.YELLOW,
            bold=True,
        )
        typer.echo(f"env:            {service.settings.env}")
        typer.echo(f"store:          {service.store.name} ({service.store.count()} chunks)")
        typer.echo(f"embedding:      {service.embedder.fingerprint}")
        typer.echo(f"llm chain:      {', '.join(service.chain.names)}")
        typer.echo(f"cache:          {service.cache.stats()}")
        typer.echo(f"audit:          {service.audit.checkpoint()}")
        for tenant in service.tenants.list():
            typer.echo(
                f"  tenant {tenant.tenant_id:12} chunks={service.store.count(tenant.tenant_id)}"
            )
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

    uvicorn.run("ragplatform.api.app:app", host=host, port=port, reload=reload, log_config=None)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
