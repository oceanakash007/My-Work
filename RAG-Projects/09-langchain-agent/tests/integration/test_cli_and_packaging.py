"""The CLI as a process, and the package as a stranger receives it.

Two things an in-process test cannot see.

**The CLI as a process.** Calling `cli.ask(...)` as a function tests the
function. It does not test that the console script is wired up, that the flags
match the ones the README documents, that a failing gate exits non-zero, or
that `--json` emits something a pipe can parse.

**The package as installed.** The suite runs against the repository, where
`configs/` and `data/` sit beside the source and every relative path happens to
resolve. A wheel installed elsewhere, run from an unrelated directory, has
neither. So the last test builds the wheel, installs it non-editable into a
throwaway environment, `cd`s somewhere unrelated, and runs the console script
there.
"""

from __future__ import annotations

import json
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import tempfile
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]


def run(*args: str, env: dict[str, str] | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "LCA_ENV": "test", "COLUMNS": "200", **(env or {})}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "lcagent.cli", *args],
        cwd=str(REPO),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


# -- the commands ------------------------------------------------------------------ #


def test_ask_answers_and_shows_the_path() -> None:
    result = run("ask", "What does retention cost per GB per month beyond the included days?", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "$0.03" in result.stdout
    assert "grade_documents" in result.stdout


def test_ask_json_is_machine_readable() -> None:
    result = run("ask", "What is the Standard tier ingest rate per GB?", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert "$0.18" in payload["answer"]
    assert payload["outcome"] == "answered"
    assert payload["trail"]


def test_citations_survive_the_terminal() -> None:
    """Citation markers look exactly like rich markup tags.

    `[pricing > Retention pricing]` was parsed as a style and silently removed,
    so every answer the CLI printed lost the citations the system exists to
    produce -- while the JSON output was fine, which is how it went unnoticed.
    """
    result = run("ask", "What is the maximum retention in the queryable tier?", "--env", "test")
    assert "[limits" in result.stdout


def test_search_prints_the_matching_branch() -> None:
    result = run("search", "50,000 active series", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    documents = json.loads(result.stdout)
    assert any("50,000" in document["content"] for document in documents)
    assert all("matched_on" in document["metadata"] for document in documents)


def test_graph_prints_mermaid() -> None:
    result = run("graph", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "grade_documents" in result.stdout
    assert "rewrite_query --> retrieve" in result.stdout


def test_versions_works_without_building_the_service() -> None:
    """The command that still runs after a bad version bump.

    Deliberately does not construct the agent: after an upgrade that breaks an
    import, this is what tells you which versions you have.
    """
    result = run("versions")
    assert result.returncode == 0, result.stderr
    assert "langgraph" in result.stdout
    assert "langchain-core" in result.stdout


def test_eval_exits_zero_when_the_gate_passes() -> None:
    result = run("eval", "--env", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GATE PASSED" in result.stdout


def test_eval_exits_non_zero_when_the_agent_stops_correcting() -> None:
    """The gate has to be able to fail, or CI is decoration.

    Rather than move a threshold to an impossible number -- which would only
    prove that arithmetic works -- this breaks the system in the way the gate
    exists to catch: the corrective branches are disabled, so questions the
    corpus cannot answer get answered from the nearest paragraph instead.
    Routing accuracy and correction rate collapse; the command must exit
    non-zero.
    """
    result = run(
        "eval",
        "--env",
        "test",
        env={"LCA_AGENT__MAX_REWRITES": "0", "LCA_AGENT__WEB_SEARCH_FALLBACK": "false"},
    )
    assert result.returncode != 0
    assert "GATE FAILED" in result.stdout


def test_health_reports_the_development_secret() -> None:
    result = run("health", "--env", "test")
    assert result.returncode != 0, "a dev-default signing secret is not a healthy service"
    assert "LCA_JWT_SECRET" in result.stdout


def test_status_reports_versions_and_index() -> None:
    result = run("status", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["index"]["chunks"] > 0
    assert payload["versions"]["langgraph"]


def test_prune_defaults_to_a_dry_run() -> None:
    result = run("prune", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["dry_run"] is True


def test_demo_runs_every_path() -> None:
    result = run("demo", "--env", "test", timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    for expected in ("$0.03", "4500 * 0.18 = 810", "web_search", "refused", "GATE PASSED"):
        assert expected in result.stdout, f"the demo no longer shows: {expected}"


def test_prod_refuses_to_start_with_development_settings() -> None:
    result = run("status", "--env", "prod")
    assert result.returncode != 0
    assert "refusing to start in prod" in (result.stdout + result.stderr)


# -- the package -------------------------------------------------------------------- #


def test_a_built_wheel_works_from_an_unrelated_directory() -> None:
    """Build, install non-editable, run from somewhere else entirely.

    Non-editable is the point. An editable install leaves the repository on
    `sys.path`, so a data file missing from the wheel is still found and the
    test passes for a package that is broken for everyone who installs it.
    """
    pytest.importorskip("hatchling")
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        dist = tmp / "dist"
        build = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(dist), str(REPO)],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
        )
        assert build.returncode == 0, build.stdout[-3000:] + build.stderr[-3000:]
        wheels = list(dist.glob("lcagent-*.whl"))
        assert wheels, "no wheel was produced"

        environment = tmp / "venv"
        venv.EnvBuilder(with_pip=True, symlinks=True).create(environment)
        python = environment / "bin" / "python"
        _borrow_dependencies(python)
        install = subprocess.run(  # noqa: S603
            [str(python), "-m", "pip", "install", "--quiet", "--no-deps", str(wheels[0])],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
        )
        assert install.returncode == 0, install.stdout[-3000:] + install.stderr[-3000:]

        elsewhere = tmp / "elsewhere"
        elsewhere.mkdir()

        imported = subprocess.run(  # noqa: S603
            [str(python), "-c", "import lcagent, lcagent.cli, lcagent.service; print(lcagent.__file__)"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert imported.returncode == 0, imported.stderr[-3000:]
        assert str(REPO) not in imported.stdout, "the installed package resolved back to the repository"

        script = environment / "bin" / "lca"
        assert script.is_file(), "the `lca` console script was not installed"

        # Without a corpus it must fail with an instruction, not a stack trace.
        naked = subprocess.run(  # noqa: S603
            [str(script), "status", "--env", "test"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
            env={**os.environ, "LCA_ENV": "test", "LCA_REPO_ROOT": str(elsewhere)},
        )
        assert "LCA_REPO_ROOT" in (naked.stdout + naked.stderr) or "corpus" in (naked.stdout + naked.stderr)

        # Pointed at a corpus, it answers, from a directory that is not the
        # repository and with nothing importable from it.
        workspace = tmp / "workspace"
        shutil.copytree(REPO / "data", workspace / "data")
        shutil.copytree(REPO / "configs", workspace / "configs")
        answered = subprocess.run(  # noqa: S603
            [str(script), "ask", "What is the Standard tier ingest rate per GB?", "--env", "test"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            env={**os.environ, "LCA_ENV": "test", "LCA_REPO_ROOT": str(workspace)},
        )
        assert answered.returncode == 0, answered.stdout[-3000:] + answered.stderr[-3000:]
        assert "$0.18" in answered.stdout

        # The golden set must ship INSIDE the wheel. The eval is part of the
        # package's contract, and a gate that only runs in the source tree is a
        # gate that stops running the day someone deploys.
        located = subprocess.run(  # noqa: S603
            [
                str(python),
                "-c",
                "from importlib.resources import files;"
                "print(len(files('lcagent.eval.golden').joinpath('golden_set.yaml').read_text()))",
            ],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert located.returncode == 0, located.stderr[-2000:]
        assert int(located.stdout.strip()) > 1000


def _borrow_dependencies(python: Path) -> None:
    """Make the current environment's third-party packages visible to the new one.

    `lcagent` itself is installed properly, non-editable, from a built wheel --
    that is what this test is about. Its dependencies are borrowed through a
    `.pth` file rather than downloaded, because resolving fifty pinned packages
    from an index would turn a packaging check into a flaky network test, and
    the versions already present are the ones every other test just validated
    against.

    The property under test is preserved exactly: the repository is not on the
    new environment's path, so anything the wheel failed to ship is genuinely
    missing.
    """
    borrowed = [path for path in site.getsitepackages() if Path(path).is_dir()]
    target = Path(
        sysconfig.get_path(
            "purelib",
            scheme="venv" if "venv" in sysconfig.get_scheme_names() else sysconfig.get_default_scheme(),
            vars={"base": str(python.parent.parent), "platbase": str(python.parent.parent)},
        )
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "_borrowed_dependencies.pth").write_text("\n".join(borrowed) + "\n")
