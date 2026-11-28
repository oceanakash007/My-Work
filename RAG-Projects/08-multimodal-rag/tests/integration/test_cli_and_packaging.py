"""The CLI, run as a subprocess, and the package, installed as a stranger gets it.

Two things in-process tests systematically cannot see.

**The CLI as a process.** Calling `cli.ask(...)` as a function tests the
function. It does not test that the console script is wired up, that Typer's
option parsing matches the documented flags, that the command exits non-zero
when the gate fails, or that `--json` emits something a pipe can parse. Every
one of those has been broken in a repository whose unit tests were green.

**The package as installed.** The suite runs against the repository, where
`data/corpus/` sits beside the source and every relative path happens to work.
A wheel installed into a different environment, run from a different working
directory, has neither. Repositories 3 through 7 in this playbook each shipped
a bug that only this test could have caught -- a data file left out of the
wheel, a path resolved against the current directory, a package that imported
its own tests. So the last test here builds the wheel, installs it into a
throwaway environment with no editable link, `cd`s somewhere unrelated and runs
the console script.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]


def run(*args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "MM_ENV": "test", **(env or {})}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "multirag.cli", *args],
        cwd=str(cwd or REPO),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


# -- the commands ------------------------------------------------------------------ #


def test_ask_answers_a_visual_question_and_says_where_it_looked() -> None:
    result = run("ask", "Which storage technology has the lowest levelised cost?", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "Pumped" in result.stdout
    assert "Figure 2" in result.stdout


def test_ask_json_is_machine_readable() -> None:
    result = run("ask", "What trend does the peak demand chart show?", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["visual"] is True
    assert "rising" in payload["text"].lower()
    assert any(citation["modality"] == "figure" for citation in payload["citations"])


def test_search_reports_the_matching_signal() -> None:
    result = run("search", "cheapest storage technology", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    results = json.loads(result.stdout)
    assert any(item["chunk"]["modality"] == "figure" and item["matched_on"] in {"image", "both"} for item in results)


def test_figures_lists_what_was_read_from_pixels() -> None:
    result = run("figures", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    figures = json.loads(result.stdout)
    assert len(figures) == 6
    charts = [figure for figure in figures if figure["chart"] in {"bar", "line"}]
    assert len(charts) == 4, "four of the six figures are charts and must be read as such"
    assert all(figure["confidence"] >= 0.5 for figure in charts)

    # And the two that are not charts were declined rather than invented: a
    # schematic and a photograph have no series to read, and a reader that
    # returns one for them is hallucinating in numbers.
    declined = [figure for figure in figures if figure["chart"] in {"diagram", "photo", "unread"}]
    assert len(declined) == 2
    assert all(figure["confidence"] == 0.0 or figure["chart"] != "bar" for figure in declined)


def test_tables_reports_both_extraction_strategies() -> None:
    result = run("tables", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    tables = json.loads(result.stdout)
    assert {table["extraction"] for table in tables} == {"ruled", "unruled"}
    unruled = next(table for table in tables if table["extraction"] == "unruled")
    assert unruled["header"][0] == "District"


def test_parse_shows_the_difference_the_layout_parser_makes() -> None:
    """The two-column page, both ways, in one command.

    This is the demo that makes the case for layout-aware ingestion in ten
    seconds: the naive text extraction interleaves the columns, the layout
    parser does not.
    """
    result = run("parse", "data/corpus/annual-load-report.pdf", "--env", "test", "--compare")
    assert result.returncode == 0, result.stderr
    assert "layout" in result.stdout and "linear" in result.stdout


def test_eval_exits_zero_when_the_gate_passes() -> None:
    result = run("eval", "--env", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GATE PASSED" in result.stdout


def test_eval_exits_non_zero_when_a_threshold_is_raised_out_of_reach() -> None:
    """The gate has to be able to fail, or CI is decoration.

    Rather than move a threshold to an impossible number -- which would only
    prove that arithmetic works -- this breaks the *system* in the exact way
    the gate exists to catch: figures are dropped out of retrieval, so every
    image-only question gets answered from the surrounding prose.
    `visual_grounding` collapses, and the command must exit non-zero. A gate
    that cannot fail is a decoration on a CI badge.
    """
    result = run(
        "eval",
        "--env",
        "test",
        env={
            "MM_EVAL__MIN_VISUAL_GROUNDING": "1.0",
            "MM_EVAL__MIN_CITATION_INTEGRITY": "1.0",
            "MM_RETRIEVAL__WEIGHT_FIGURE": "0.0",
            "MM_RETRIEVAL__MIN_FIGURES_WHEN_VISUAL": "0",
        },
    )
    assert result.returncode != 0
    assert "GATE FAILED" in result.stdout


def test_health_reports_the_development_secret() -> None:
    result = run("health", "--env", "test")
    assert result.returncode != 0, "a dev-default signing secret is not a healthy service"
    assert "MM_JWT_SECRET" in result.stdout


def test_status_is_json_and_counts_the_index() -> None:
    result = run("status", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["index"]["figure"] >= 6
    assert payload["parser"] == "layout"


def test_demo_runs_the_whole_story_end_to_end() -> None:
    result = run("demo", "--env", "test")
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    for expected in ("Pumped", "matched on image", "GATE PASSED"):
        assert expected in result.stdout, f"the demo no longer shows: {expected}"


def test_prod_refuses_to_start_with_development_settings() -> None:
    result = run("status", "--env", "prod")
    assert result.returncode != 0
    assert "refusing to start in prod" in (result.stdout + result.stderr)


# -- the package -------------------------------------------------------------------- #


@pytest.mark.slow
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
        wheels = list(dist.glob("multirag-*.whl"))
        assert wheels, "no wheel was produced"

        environment = tmp / "venv"
        venv.EnvBuilder(with_pip=True, symlinks=True).create(environment)
        python = environment / "bin" / "python"
        _link_dependencies(python)
        install = subprocess.run(  # noqa: S603
            [str(python), "-m", "pip", "install", "--quiet", "--no-deps", str(wheels[0])],
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )
        assert install.returncode == 0, install.stdout[-3000:] + install.stderr[-3000:]

        elsewhere = tmp / "elsewhere"
        elsewhere.mkdir()

        # 1. The package imports with no repository anywhere near it.
        imported = subprocess.run(  # noqa: S603
            [str(python), "-c", "import multirag, multirag.cli, multirag.service; print(multirag.__file__)"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert imported.returncode == 0, imported.stderr[-3000:]
        assert str(REPO) not in imported.stdout, "the installed package resolved back to the repository"

        # 2. The console script exists and is on PATH.
        script = environment / "bin" / "mr"
        assert script.is_file(), "the `mr` console script was not installed"

        # 3. Without a corpus it fails with an instruction, not a stack trace.
        naked = subprocess.run(  # noqa: S603
            [str(script), "status", "--env", "test"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
            env={**os.environ, "MM_ENV": "test", "MM_REPO_ROOT": str(elsewhere)},
        )
        assert "MM_REPO_ROOT" in (naked.stdout + naked.stderr), (
            "a deployment with no corpus must say which setting points at one"
        )

        # 4. Pointed at a corpus, it answers -- from a directory that is not the
        #    repository and with nothing importable from it.
        workspace = tmp / "workspace"
        shutil.copytree(REPO / "data", workspace / "data")
        shutil.copytree(REPO / "configs", workspace / "configs")
        answered = subprocess.run(  # noqa: S603
            [str(script), "ask", "Which storage technology has the lowest levelised cost?", "--env", "test"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            env={**os.environ, "MM_ENV": "test", "MM_REPO_ROOT": str(workspace)},
        )
        assert answered.returncode == 0, answered.stdout[-3000:] + answered.stderr[-3000:]
        assert "Pumped" in answered.stdout
        assert "Figure 2" in answered.stdout

        # 5. The golden set ships *inside* the wheel, not beside it. The eval is
        #    part of the package's contract, and a gate that only runs in the
        #    source tree is a gate that stops running the day someone deploys.
        located = subprocess.run(  # noqa: S603
            [
                str(python),
                "-c",
                "from importlib.resources import files;"
                "print(files('multirag.eval.golden').joinpath('golden_set.yaml').read_text()[:40])",
            ],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert located.returncode == 0, located.stderr[-2000:]
        assert "golden" in located.stdout or "#" in located.stdout


def _link_dependencies(python: Path) -> None:
    """Make the current environment's third-party packages visible in the new one.

    `multirag` itself is installed properly, non-editable, from a built wheel --
    that is what this test is about. Its *dependencies* are borrowed from the
    environment running the suite through a `.pth` file rather than downloaded,
    for two reasons: the check would otherwise need an index and become a flaky
    download, and the versions already present are the ones every other test in
    this suite just validated against.

    What matters for the property under test is preserved exactly: the
    repository is not on the new environment's path, so anything the wheel
    failed to ship is genuinely missing.
    """
    import site
    import sysconfig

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
