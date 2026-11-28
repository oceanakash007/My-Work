"""The CLI, and the parts of the repository that rot silently.

The packaging tests exist because three specific things drift without anyone
noticing: the committed example traces stop matching what the agent does, the
three documents get merged or duplicated, and a path that resolves against the
repository root starts resolving against the working directory instead. The
last one produced a real bug on the previous system in this playbook — "13
documents, 0 points, no error" — and was found only by running the installed
CLI from another directory.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentrag.cli import app
from agentrag.settings import REPO_ROOT

runner = CliRunner()


def run(*args: str) -> tuple[int, str]:
    """`--env` is a per-command option, so it goes after the command name."""
    result = runner.invoke(app, [*args, "--env", "test"])
    return result.exit_code, result.stdout


# -- the CLI -------------------------------------------------------------------- #


def test_ask_prints_an_answer_and_a_trace_id() -> None:
    code, out = run("ask", "How long are security logs retained?")
    assert code == 0
    assert "one year" in out
    assert "ar trace" in out


def test_ask_with_trace_shows_the_reasoning() -> None:
    code, out = run("ask", "how quickly must a breach be reported?", "--trace")
    assert code == 0
    assert "ISRET" in out and "CRAG" in out


def test_ask_as_json_is_machine_readable() -> None:
    code, out = run("ask", "What is 17 * 23?", "--json")
    assert code == 0
    body = json.loads(out)
    assert body["answer"]["answer"]
    assert body["trace"]["steps"]


def test_a_per_run_step_cap_is_honoured() -> None:
    code, out = run("ask", "Retrieve last quarter's revenue and calculate the QoQ growth rate", "--max-steps", "3")
    assert code == 0
    assert "3 steps" in out


def test_tools_lists_the_registry() -> None:
    code, out = run("tools")
    assert code == 0
    for name in ("search", "calculator", "sql"):
        assert name in out


def test_health_reports_the_corpus_and_flags_the_development_secret() -> None:
    """Exit 1 is correct here: the corpus is loaded but the JWT secret is the
    development default, and `ar health` is meant to be usable as a deploy
    check. It names the variable and never its value."""
    code, out = run("health")
    assert code == 1
    assert '"ready": true' in out.lower()
    assert "RAG_JWT_SECRET" in out


def test_an_unknown_trace_id_exits_nonzero() -> None:
    code, _ = run("trace", "0123456789ab")
    assert code == 1


def test_eval_runs_the_golden_set_and_passes() -> None:
    code, out = run("eval")
    assert code == 0, out
    assert "GATE PASSED" in out
    assert "route_accuracy" in out


# -- packaging and repository hygiene -------------------------------------------- #


def test_the_committed_example_traces_are_current() -> None:
    """Regenerating is the only way these stay true. If this fails, run
    `python scripts/record_examples.py` and read the diff before committing it:
    a changed trace is a changed behaviour."""
    before = {p: p.read_text(encoding="utf-8") for p in (REPO_ROOT / "examples" / "traces").glob("*.txt")}
    assert before, "no example traces are committed"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "record_examples.py")],
        check=True,
        capture_output=True,
        cwd=REPO_ROOT,
    )
    for path, old in before.items():
        new = path.read_text(encoding="utf-8")
        # Trace ids and timings differ every run and say nothing about
        # behaviour; the steps, verdicts and answers are what must match.
        assert _stable(old) == _stable(new), f"{path.name} is stale; re-run scripts/record_examples.py"


def _stable(text: str) -> str:
    text = re.sub(r"trace [0-9a-f]{6,}", "trace <id>", text)
    text = re.sub(r"\d+\.\d+ms", "<ms>", text)
    return re.sub(r"\d+ms\b", "<ms>", text)


def test_both_a_clean_and_a_corrective_trace_are_committed() -> None:
    """The prompt for this repository asks for both, and for a reason: a
    reader who only ever sees the happy path has no idea what the corrective
    machinery is for."""
    traces = REPO_ROOT / "examples" / "traces"
    clean = (traces / "clean.txt").read_text(encoding="utf-8")
    corrective = (traces / "corrective.txt").read_text(encoding="utf-8")
    assert "rewrite" not in clean and "fallback" not in clean
    assert "rewrite" in corrective
    assert corrective.count("retrieve") > clean.count("retrieve")


def test_the_three_documents_exist_and_are_distinct() -> None:
    """Three documents, never merged: a reader arriving at 3am wants
    OPERATIONS, not a README with an operations section halfway down."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    for document in (readme, architecture, operations):
        assert len(document) > 3000
    assert len({readme[:500], architecture[:500], operations[:500]}) == 3
    # Each points at the others rather than repeating them.
    assert "ARCHITECTURE.md" in readme and "OPERATIONS.md" in readme


def test_operations_has_a_troubleshooting_table_with_enough_rows() -> None:
    operations = (REPO_ROOT / "docs" / "OPERATIONS.md").read_text(encoding="utf-8")
    rows = [line for line in operations.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) >= 11, f"troubleshooting table has {len(rows) - 1} rows"


def test_the_architecture_document_covers_the_decisions_it_must() -> None:
    architecture = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8").lower()
    for topic in ("self-rag", "crag", "state machine", "termination", "fine-tun", "stateDiagram".lower()):
        assert topic in architecture, topic


def test_the_env_example_lists_every_secret_the_settings_read() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for variable in ("RAG_JWT_SECRET", "RAG_OPENAI_API_KEY", "RAG_ANTHROPIC_API_KEY", "RAG_TAVILY_API_KEY"):
        assert variable in example, variable
    assert "RAG_ENV" in example


def test_no_secret_is_committed() -> None:
    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"=\s*sk-[A-Za-z0-9]", example)
    assert not (REPO_ROOT / ".env").exists() or ".env" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


@pytest.mark.slow
def test_the_installed_package_works_from_another_directory(tmp_path: Path) -> None:
    """The bug this catches: a path resolved against the working directory
    instead of the repository root. It looks like an empty corpus and reports
    no error at all."""
    result = subprocess.run(
        [sys.executable, "-m", "agentrag.cli", "ask", "How long are security logs retained?", "--env", "test"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RAG_REPO_ROOT": str(REPO_ROOT)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "one year" in result.stdout
