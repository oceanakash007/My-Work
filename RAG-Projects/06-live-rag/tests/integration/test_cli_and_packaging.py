"""The CLI, and the parts of the repository that rot silently.

The packaging tests exist because three things drift without anyone noticing:
the three documents get merged or duplicated, the demo stops demonstrating what
the README claims, and a path that resolves against the repository root starts
resolving against the working directory instead. The last one looks like an
empty index and reports no error at all.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from liverag.cli import app
from liverag.settings import REPO_ROOT

runner = CliRunner()


def run(*args: str) -> tuple[int, str]:
    """`--env` is a per-command option, so it goes after the command name."""
    result = runner.invoke(app, [*args, "--env", "test"])
    return result.exit_code, result.stdout


# -- the CLI ---------------------------------------------------------------------- #


def test_ask_answers_from_the_seeded_index() -> None:
    code, out = run("ask", "What is the support email?")
    assert code == 0, out
    assert "support@example.com" in out


def test_ask_as_json_is_machine_readable() -> None:
    code, out = run("ask", "What is the support email?", "--json")
    assert code == 0
    body = json.loads(out)
    assert body["claims"]
    assert body["newest_evidence_at"]


def test_explain_shows_both_rankings() -> None:
    """The `moved` column is what makes a freshness claim checkable."""
    code, out = run("explain", "What is the status of the Helios rollout?")
    assert code == 0
    assert "sim #" in out and "moved" in out and "recency" in out


def test_freshness_prints_the_policy_in_operator_units() -> None:
    code, out = run("freshness")
    assert code == 0
    for kind in ("news", "events", "wiki", "reference"):
        assert kind in out
    assert "half-life" in out


def test_publish_indexes_immediately() -> None:
    code, out = run("publish", "A brand new event happened just now in production.", "--title", "New event")
    assert code == 0
    assert "indexed" in out


def test_status_reports_sources_and_the_queue() -> None:
    code, out = run("status")
    assert code == 0
    assert "index:" in out and "queue:" in out and "cache:" in out


def test_an_empty_dead_letter_queue_says_so() -> None:
    code, out = run("dlq")
    assert code == 0
    assert "empty" in out


def test_health_exits_nonzero_on_the_development_secrets() -> None:
    """`lr health` is meant to be usable as a deploy check, so it fails on a
    configuration that must not reach production — and names the variable, not
    the value."""
    code, out = run("health")
    assert code == 1
    assert "LIVE_JWT_SECRET" in out or "webhook_secret" in out


def test_eval_runs_the_golden_set_and_passes() -> None:
    code, out = run("eval")
    assert code == 0, out
    assert "GATE PASSED" in out
    assert "freshness_gain" in out


def test_the_demo_actually_demonstrates_a_live_update() -> None:
    """The story the README tells, as a test. If this fails, the front page is
    describing a system that no longer exists."""
    code, out = run("demo")
    assert code == 0, out
    assert "paused" in out, "the before-state was not shown"
    assert "resumed" in out, "the answer did not change after the update"
    assert "from_cache=True" in out, "the cache never served anything"
    assert "from_cache=False" in out, "the cache was not invalidated by the update"
    assert "queryable" in out, "the publish-to-queryable latency was not reported"
    assert "unavailable" in out, "the source-down path was not shown"


# -- packaging and repository hygiene ------------------------------------------------ #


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
        "incremental",
        "batch re-indexing",
        "half-life",
        "kafka",
        "contradiction",
        "cache",
        "mermaid",
        "sequencediagram",
    ):
        assert topic in architecture, topic


def test_the_architecture_diagram_shows_both_paths_on_one_timeline() -> None:
    """The prompt asks for it and it is the diagram that makes the design
    legible: ingestion and query are concurrent, not sequential."""
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "```mermaid" in architecture
    diagram = architecture.split("```mermaid")[-1].split("```")[0]
    assert "INGESTION PATH" in diagram and "QUERY PATH" in diagram


def test_operations_has_a_troubleshooting_table_with_enough_rows() -> None:
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    section = operations.split("## 10. Troubleshooting")[-1]
    rows = [line for line in section.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) - 1 >= 10, f"troubleshooting table has {len(rows) - 1} rows"


def test_operations_covers_the_five_procedures_the_prompt_asks_for() -> None:
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8").lower()
    for topic in (
        "adding a live data source",
        "tuning half-lives",
        "freshness panel",
        "replaying the dead-letter queue",
        "troubleshooting",
    ):
        assert topic in operations, topic


def test_the_env_example_lists_every_secret_the_settings_read() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for variable in ("LIVE_ENV", "LIVE_JWT_SECRET", "LIVE_AUTH__WEBHOOK_SECRET", "LIVE_OPENAI_API_KEY"):
        assert variable in example, variable


def test_no_credential_shaped_string_is_committed() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"=\s*sk-[A-Za-z0-9]", example)
    assert not (REPO_ROOT / ".env").exists() or ".env" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


def test_the_compose_file_runs_the_worker_separately_from_the_api() -> None:
    """That separation is the reason the queue exists; running them in one
    process gives it up."""
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "worker:" in compose and "api:" in compose
    assert "lr" in compose and "ingest" in compose
    # Distinct consumer names, or two processes claim the same one.
    assert compose.count("LIVE_BUS__CONSUMER") >= 2


def test_the_mock_publisher_signs_its_events() -> None:
    """If the demo publisher skipped the signature, the demo would not be
    testing the authentication path it appears to test."""
    publisher = (REPO_ROOT / "scripts" / "mock_publisher.py").read_text(encoding="utf-8")
    assert "sign(" in publisher
    assert "SIGNATURE_HEADER" in publisher


@pytest.mark.slow
def test_the_installed_package_works_from_another_directory(tmp_path: Path) -> None:
    """The bug this catches: a path resolved against the working directory
    instead of the repository root. It looks like an empty index and reports no
    error at all."""
    result = subprocess.run(
        [sys.executable, "-m", "liverag.cli", "ask", "What is the support email?", "--env", "test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "LIVE_REPO_ROOT": str(REPO_ROOT)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "support@example.com" in result.stdout


@pytest.mark.slow
def test_a_wrong_repository_root_fails_loudly_rather_than_reporting_an_empty_index(tmp_path: Path) -> None:
    """The container-built-from-a-wheel case.

    An editable install always finds the checkout by walking up from
    `__file__`, so the failure only appears when the package is installed
    without the source tree — which is exactly what the Docker image does.
    Pointing LIVE_REPO_ROOT at an empty directory reproduces it, and the
    requirement is that it says what is wrong rather than reporting an empty
    index and exiting 0.
    """
    result = subprocess.run(
        [sys.executable, "-m", "liverag.cli", "ask", "anything", "--env", "test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "LIVE_REPO_ROOT": str(tmp_path)},
        check=False,
    )
    assert result.returncode != 0
    assert "LIVE_REPO_ROOT" in (result.stdout + result.stderr)
