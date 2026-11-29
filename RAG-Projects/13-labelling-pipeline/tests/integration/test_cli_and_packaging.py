"""The CLI as a process, and the wheel as an artefact.

Every other test imports `labelq` from a source tree with the repository as the working directory,
which is the one environment nobody deploys into. These tests spend the extra seconds to run the
installed thing from somewhere else, because the defects they catch — a corpus that exists in the
checkout and not in the wheel, a path resolved relative to `os.getcwd()`, an entry point that
imports a test-only dependency — are invisible to the suite that does not.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def run_cli(*arguments: str, cwd: Path | None = None, expect: int = 0) -> subprocess.CompletedProcess[str]:
    """Run the CLI in a *fresh process*, never via typer's in-process runner.

    An in-process runner shares the parent's imports, working directory and already-read settings,
    so it cannot see a module that fails to import on its own or a path that only resolves because
    pytest happened to start in the repository root.
    """
    process = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "labelq.cli", *arguments],
        cwd=str(cwd or REPO),
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode == expect, (
        f"`lq {' '.join(arguments)}` exited {process.returncode}, expected {expect}\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    return process


# -- 1. the commands ------------------------------------------------------------------------ #


def test_no_arguments_prints_help_rather_than_a_traceback() -> None:
    process = subprocess.run(
        [sys.executable, "-m", "labelq.cli"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode != 0, "a bare invocation is a usage error"
    assert "Traceback" not in process.stderr
    assert "agreement" in process.stdout + process.stderr


def test_status_reports_the_quality_bar_it_will_apply() -> None:
    payload = json.loads(run_cli("status", "--env", "test", "--json").stdout)
    assert payload["quality"]["min_alpha"] >= 0.4
    assert payload["quality"]["require_interval"] is True
    assert payload["items"] > 300, "an empty corpus means the packaged data was not found"
    assert payload["schemas"]["severity"]["ordinal"] is True


def test_agreement_shows_the_gap_between_raw_and_corrected() -> None:
    payload = json.loads(
        run_cli("agreement", "--task", "triage", "--guideline", "v1", "--env", "test", "--json").stdout
    )
    assert payload["raw_agreement"] > payload["coefficient"] + 0.15, (
        "on this corpus a large part of the raw figure is what the label frequencies produce by "
        "chance, and the whole command exists to print both numbers next to each other"
    )
    assert payload["prevalence_index"] > 0.2
    assert payload["interval"] is not None


def test_agreement_is_deterministic_across_processes() -> None:
    """Including the bootstrap interval, which is seeded.

    An interval that moves between two runs of the same command is a number nobody can act on, and
    the usual cause is a seed taken from `hash()` -- which is salted per process, so it looks stable
    inside one test session and moves in CI.
    """
    arguments = ("agreement", "--task", "triage", "--guideline", "v1", "--env", "test", "--json")
    first = json.loads(run_cli(*arguments).stdout)
    second = json.loads(run_cli(*arguments).stdout)
    assert first == second


def test_omitting_the_guideline_on_a_two_version_log_is_refused() -> None:
    """The default is "whatever the log holds", and that log holds two answers to two questions.

    A default of `v1` would have scored one of them silently, which is the quiet version of the
    mistake this repository is about.
    """
    process = run_cli("batch", "--task", "triage", "--env", "test", expect=1)
    combined = process.stdout + process.stderr
    assert "guideline" in combined.lower()
    assert "measures the edit" in combined


def test_batch_reports_the_evidence_and_the_suspensions() -> None:
    payload = json.loads(
        run_cli("batch", "--task", "triage", "--guideline", "v1", "--env", "test", "--json").stdout
    )
    assert payload["verdict"] in {"ship", "hold"}
    assert set(payload["suspended"]) == {"eli", "fay", "gus"}
    assert payload["agreement"]["bias_index"] > 0.2, "dev's systematic reading is visible"
    assert payload["excluded_by_hand"] == []


def test_excluding_an_annotator_is_recorded_in_the_json() -> None:
    payload = json.loads(
        run_cli(
            "batch",
            "--task",
            "triage",
            "--guideline",
            "v1",
            "--exclude",
            "dev",
            "--env",
            "test",
            "--json",
        ).stdout
    )
    assert payload["excluded_by_hand"] == ["dev"]
    assert payload["verdict"] == "ship"


def test_annotators_reports_both_the_raw_and_corrected_agreement() -> None:
    rows = {
        row["annotator"]: row
        for row in json.loads(
            run_cli("annotators", "--task", "triage", "--guideline", "v1", "--env", "test", "--json").stdout
        )
    }
    assert rows["eli"]["leave_one_out_accuracy"] > 0.5
    assert rows["eli"]["leave_one_out_kappa"] < 0.2, (
        "the straight-liner's raw agreement with the consensus looks respectable and their "
        "corrected agreement is zero; printing only the first is the annotator-level version of "
        "the mistake this repository is about"
    )
    assert rows["hal"]["suspended"] is False


def test_the_queue_is_ordered_worst_first() -> None:
    rows = json.loads(
        run_cli("queue", "--task", "triage", "--guideline", "v1", "--env", "test", "--json").stdout
    )
    assert rows
    assert rows[0]["label"] is None
    supports = [row["support"] for row in rows if row["label"] is not None]
    assert supports == sorted(supports), "resolved items follow, weakest majority first"


def test_guidelines_lists_both_versions() -> None:
    output = run_cli("guidelines", "--task", "triage", "--env", "test").stdout
    assert "v1" in output
    assert "v2" in output
    assert "measures the edit" in output


def test_honeypots_reports_per_item_outcomes() -> None:
    payload = json.loads(run_cli("honeypots", "--task", "triage", "--env", "test", "--json").stdout)
    assert payload["honeypot_items"] >= 8
    assert 0.0 <= float(payload["accuracy"]) <= 1.0


def test_eval_runs_the_gate_and_exits_zero() -> None:
    payload = json.loads(run_cli("eval", "--env", "test", "--json").stdout)
    assert payload["gate"] == "PASSED"
    assert payload["passed"] == payload["cases"]
    assert payload["cases"] >= 30, "the standard is at least thirty golden examples"
    assert payload["metrics"]["coefficient_accuracy"] == 1.0


def test_gold_refuses_to_write_from_a_rejected_batch(tmp_path: Path) -> None:
    target = tmp_path / "gold.jsonl"
    process = run_cli(
        "gold", "--task", "triage", "--guideline", "", "--out", str(target), "--env", "test", expect=1
    )
    assert not target.exists(), "the whole point of the pipeline is not shipping this file"
    assert "rejected" in process.stderr


def test_gold_writes_the_unresolved_rows_too(tmp_path: Path) -> None:
    target = tmp_path / "gold.jsonl"
    run_cli("gold", "--task", "triage", "--guideline", "v1", "--out", str(target), "--env", "test")
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line]
    assert rows
    assert any(row["label"] is None for row in rows), (
        "dropping the unresolved rows produces a dataset that looks complete and is missing exactly "
        "its hardest examples"
    )
    assert all("resolution" in row and "support" in row for row in rows)


def test_an_unknown_env_is_refused_rather_than_silently_defaulted() -> None:
    process = run_cli("status", "--env", "nonsense", expect=2)
    assert "Traceback" not in process.stderr


def test_the_corpus_matches_its_generator() -> None:
    """The committed fixture is regenerable, and CI runs this too.

    Every expected value in the golden set and in the tests is read out of `data/`, so a hand-edited
    row would make the whole suite quietly wrong. This also catches the accident that happened while
    these tests were being written: a test submitting an annotation against the committed log.
    """
    process = subprocess.run(
        [sys.executable, "scripts/make_corpus.py", "--check"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr


# -- 2. the wheel ---------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel, install it into a throwaway venv, and return that venv.

    Non-editable on purpose. An editable install points back at the source tree, so it proves
    nothing about what the wheel contains — which is where the corpus and the golden set go missing.
    """
    work = tmp_path_factory.mktemp("packaging")
    dist = work / "dist"
    build = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--wheel-dir", str(dist)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if build.returncode != 0:  # pragma: no cover - a build failure is the finding
        pytest.fail(f"building the wheel failed:\n{build.stdout}\n{build.stderr}")
    wheels = sorted(dist.glob("labelq-*.whl"))
    assert wheels, f"no wheel produced: {list(dist.iterdir())}"

    environment = work / "venv"
    venv.create(environment, with_pip=True, symlinks=True)
    python = environment / "bin" / "python"
    install = subprocess.run(  # noqa: S603
        [str(python), "-m", "pip", "install", "--quiet", str(wheels[-1])],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    if install.returncode != 0:  # pragma: no cover
        pytest.fail(f"installing the wheel failed:\n{install.stdout}\n{install.stderr}")
    return environment


def run_installed(environment: Path, *arguments: str, cwd: Path, expect: int = 0) -> str:
    executable = environment / "bin" / "lq"
    assert executable.exists(), "the `lq` entry point is not in the wheel"
    process = subprocess.run(  # noqa: S603
        [str(executable), *arguments],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=900,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(cwd), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode == expect, (
        f"installed `lq {' '.join(arguments)}` in {cwd} exited {process.returncode}\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    return process.stdout


def test_the_wheel_carries_the_data_the_pipeline_cannot_start_without(
    installed: Path, tmp_path: Path
) -> None:
    """Run from a directory that is not the repository, with no PYTHONPATH.

    The corpus and the YAML configuration live outside the package in a checkout, and a wheel that
    does not carry them produces a service that imports cleanly and has no items — which looks like
    a configuration mistake at the far end of somebody else's deployment.
    """
    foreign = tmp_path / "somewhere-else"
    foreign.mkdir()
    payload = json.loads(run_installed(installed, "status", "--env", "test", "--json", cwd=foreign))
    assert payload["items"] > 300
    assert payload["annotations"] > 1000
    assert payload["schemas"]["triage"]["labels"]


def test_the_installed_gate_passes_from_a_foreign_directory(installed: Path, tmp_path: Path) -> None:
    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    payload = json.loads(run_installed(installed, "eval", "--env", "test", "--json", cwd=foreign))
    assert payload["gate"] == "PASSED", "the golden set must be inside the wheel, not beside it"
    assert payload["cases"] >= 30


def test_the_installed_cli_reaches_the_same_verdict(installed: Path, tmp_path: Path) -> None:
    foreign = tmp_path / "third"
    foreign.mkdir()
    payload = json.loads(
        run_installed(
            installed,
            "batch",
            "--task",
            "triage",
            "--guideline",
            "v1",
            "--env",
            "test",
            "--json",
            cwd=foreign,
        )
    )
    assert payload["verdict"] in {"ship", "hold"}
    assert set(payload["suspended"]) == {"eli", "fay", "gus"}


def test_the_wheel_does_not_depend_on_a_development_tool(installed: Path, tmp_path: Path) -> None:
    """`pytest` and `ruff` are not installed in that venv, so importing the package proves it."""
    foreign = tmp_path / "fourth"
    foreign.mkdir()
    python = installed / "bin" / "python"
    process = subprocess.run(  # noqa: S603
        [
            str(python),
            "-c",
            "import labelq, labelq.api.app, labelq.cli, labelq.eval.harness, labelq.service; print('ok')",
        ],
        cwd=str(foreign),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "ok" in process.stdout
