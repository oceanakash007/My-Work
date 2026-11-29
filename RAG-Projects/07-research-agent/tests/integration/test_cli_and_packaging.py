"""The CLI, and the parts of a repository that rot silently.

The packaging tests exist because three things drift without anyone noticing:
the three documents get merged or duplicated, the demo stops demonstrating what
the README claims, and a path that resolves against the repository root starts
resolving against the working directory instead. The last one looks like an
empty library and reports no error at all.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchagent.cli import app
from researchagent.settings import REPO_ROOT

runner = CliRunner()
QUESTION = "What retrieval recall target should a production RAG system use?"


def run(*args: str) -> tuple[int, str]:
    """`--env` is a per-command option, so it goes after the command name."""
    result = runner.invoke(app, [*args, "--env", "test"])
    return result.exit_code, result.stdout


# -- the CLI --------------------------------------------------------------------- #


def test_research_prints_a_report_and_its_verdict() -> None:
    code, out = run("research", QUESTION)
    assert code == 0, out
    assert "## Findings" in out
    assert "PASSED" in out


def test_research_as_json_is_machine_readable(tmp_path: Path) -> None:
    code, out = run("research", QUESTION, "--json")
    assert code == 0
    body = json.loads(out[: out.rindex("}") + 1])
    assert body["report"]["bibliography"]
    assert body["markdown"].startswith("# ")
    del tmp_path


def test_plan_does_not_research() -> None:
    code, out = run("plan", QUESTION)
    assert code == 0, out
    assert "## SQ1" in out
    assert "source mix (minimum)" in out


def test_a_saved_plan_can_be_approved_and_run(tmp_path: Path) -> None:
    """The checkpoint across two invocations, which is how it is really used:
    one person plans, another signs."""
    plan_file = tmp_path / "plan.json"
    code, _ = run("plan", QUESTION, "--out", str(plan_file))
    assert code == 0 and plan_file.exists()
    result = runner.invoke(app, ["approve", str(plan_file), "--approver", "alex@example.org", "--env", "test"])
    assert result.exit_code == 0, result.stdout
    assert "approved by alex@example.org" in result.stdout


def test_a_plan_file_that_is_not_a_plan_fails_cleanly(tmp_path: Path) -> None:
    bad = tmp_path / "notaplan.json"
    bad.write_text('{"hello": "world"}', encoding="utf-8")
    result = runner.invoke(app, ["approve", str(bad), "--approver", "a", "--env", "test"])
    assert result.exit_code == 1
    assert "not a plan file" in result.stdout


def test_sources_lists_every_connector() -> None:
    code, out = run("sources")
    assert code == 0, out
    for kind in ("academic", "web", "internal"):
        assert kind in out


def test_status_reports_the_configuration() -> None:
    code, out = run("status")
    assert code == 0
    assert "planner:" in out and "connectors:" in out


def test_health_exits_nonzero_on_the_development_secret() -> None:
    """`ra health` is meant to be usable as a deploy check, so it fails on a
    configuration that must not reach production — and names the variable, not
    the value."""
    code, out = run("health")
    assert code == 1
    assert "RA_JWT_SECRET" in out
    assert "dev-only-insecure" not in out


def test_eval_runs_the_golden_set_and_passes() -> None:
    code, out = run("eval")
    assert code == 0, out
    assert "GATE PASSED" in out
    assert "conflict_recall" in out
    assert "claim_grounding" in out


def test_the_demo_actually_demonstrates_what_the_readme_claims() -> None:
    """The front page, as a test. If this fails, the README describes a system
    that no longer exists."""
    code, out = run("demo")
    assert code == 0, out
    assert "refused without approval" in out, "the human checkpoint was not demonstrated"
    assert "read" in out and "sources" in out, "the research step reported nothing"
    assert "0.90" in out and "0.70" in out, "the disagreement between sources was not shown"
    assert "citation integrity" in out, "the quality gate was not shown"
    assert "PASSED" in out


def test_report_output_can_be_written_to_a_file(tmp_path: Path) -> None:
    target = tmp_path / "report.md"
    code, _ = run("research", QUESTION, "--quiet", "--out", str(target))
    assert code == 0
    assert "## Sources" in target.read_text(encoding="utf-8")


# -- documents ---------------------------------------------------------------------- #


def test_the_three_documents_exist_and_are_distinct() -> None:
    """Three documents, never merged: a reader arriving at 3am wants
    OPERATIONS, not a README with an operations section halfway down."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    for document in (readme, architecture, operations):
        assert len(document) > 4000
    assert len({readme[:500], architecture[:500], operations[:500]}) == 3
    assert "ARCHITECTURE.md" in readme and "OPERATIONS.md" in readme


def test_the_architecture_document_covers_the_decisions_it_must() -> None:
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8").lower()
    for topic in (
        "map-reduce",
        "terminat",
        "claim",
        "disagreement",
        "schema",
        "freeform",
        "readability",
        "mermaid",
    ):
        assert topic in architecture, topic


def test_the_architecture_diagram_shows_the_whole_pipeline() -> None:
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "```mermaid" in architecture
    diagram = architecture.split("```mermaid")[1].split("```")[0]
    for stage in ("PLAN", "RESEARCH LOOP", "SYNTHESIS", "REPORT"):
        assert stage in diagram, stage


def test_operations_covers_the_procedures_the_prompt_asks_for() -> None:
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8").lower()
    for topic in (
        "tuning critic strictness",
        "adding a source",
        "auditing citation integrity",
        "human-in-the-loop",
        "troubleshooting",
    ):
        assert topic in operations, topic


def test_operations_has_a_troubleshooting_table_with_enough_rows() -> None:
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    section = operations.split("## 10. Troubleshooting")[-1]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) - 1 >= 10, f"troubleshooting table has {len(rows) - 1} rows"


def test_the_sample_report_is_committed_and_passes_its_own_checks() -> None:
    """A committed sample that would fail the gate is worse than no sample."""
    sample = (REPO_ROOT / "docs" / "examples" / "sample_report.md").read_text(encoding="utf-8")
    assert "## Executive summary" in sample
    assert "Sources disagree" in sample, "the sample does not show a real disagreement"
    assert "sources agree" in sample, "the sample does not show a real corroboration"
    cited = set(re.findall(r"\[(S\d+)\]", sample))
    listed = set(re.findall(r"^- (S\d+)\. ", sample, re.MULTILINE))
    assert cited and cited <= listed, f"citations with no bibliography entry: {sorted(cited - listed)}"


def test_the_env_example_lists_every_secret_the_settings_read() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for variable in ("RA_ENV", "RA_JWT_SECRET", "RA_OPENAI_API_KEY", "RA_TAVILY_API_KEY", "RA_REPO_ROOT"):
        assert variable in example, variable


def test_no_credential_shaped_string_is_committed() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"=\s*sk-[A-Za-z0-9]", example)
    assert not (REPO_ROOT / ".env").exists() or ".env" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


def test_the_compose_file_refuses_to_start_without_a_real_secret() -> None:
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "RA_JWT_SECRET:?" in compose, "the compose file would start with the development secret"


def test_the_dockerfile_sets_the_repo_root_and_drops_root() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "RA_REPO_ROOT=/app" in dockerfile
    assert "USER agent" in dockerfile
    assert "COPY data ./data" in dockerfile, "the image would ship without the research library"


# -- installed behaviour ------------------------------------------------------------- #


@pytest.mark.slow
def test_the_installed_package_works_from_another_directory(tmp_path: Path) -> None:
    """The bug this catches: a path resolved against the working directory
    instead of the repository root. It looks like an empty library and reports
    no error at all."""
    result = subprocess.run(
        [sys.executable, "-m", "researchagent.cli", "research", QUESTION, "--env", "test", "--quiet"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RA_REPO_ROOT": str(REPO_ROOT)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "PASSED" in result.stdout


@pytest.mark.slow
def test_a_wrong_repository_root_fails_loudly_rather_than_reporting_no_sources(tmp_path: Path) -> None:
    """The container-built-from-a-wheel case.

    An editable install always finds the checkout by walking up from
    `__file__`, so this failure only appears when the package is installed
    without its source tree — which is exactly what the Docker image does.
    Pointing RA_REPO_ROOT at an empty directory reproduces it, and the
    requirement is that it says what is wrong rather than producing a report
    with no sources and exiting 0.
    """
    result = subprocess.run(
        [sys.executable, "-m", "researchagent.cli", "research", "anything", "--env", "test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RA_REPO_ROOT": str(tmp_path)},
        check=False,
    )
    assert result.returncode != 0
    assert "RA_REPO_ROOT" in (result.stdout + result.stderr)
