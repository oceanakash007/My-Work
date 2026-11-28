"""The CLI as a process, and the wheel as an artefact.

Every other test imports `mgate` from a source tree with the repository as the working
directory, which is the one environment nobody deploys into. These tests spend the extra
seconds to run the installed thing from somewhere else, because the defects they catch —
a data file that exists in the checkout and not in the wheel, a path resolved relative to
`os.getcwd()`, an entry point that imports a test-only dependency — are invisible to the
suite that does not.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def run_cli(*arguments: str, cwd: Path | None = None, expect: int = 0) -> subprocess.CompletedProcess[str]:
    """Run the CLI in a *fresh process*, never via typer's in-process runner.

    An in-process runner shares the parent's imports, working directory and already-read
    settings, so it cannot see a module that fails to import on its own or a path that
    only resolves because pytest happened to start in the repository root.
    """
    process = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "mgate.cli", *arguments],
        cwd=str(cwd or REPO),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode == expect, (
        f"`mg {' '.join(arguments)}` exited {process.returncode}, expected {expect}\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    return process


# -- 1. the commands ------------------------------------------------------------------- #


def test_no_arguments_prints_help_rather_than_a_traceback() -> None:
    process = subprocess.run(
        [sys.executable, "-m", "mgate.cli"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode != 0, "a bare invocation is a usage error"
    assert "Traceback" not in process.stderr
    assert "simulate" in process.stdout + process.stderr


def test_status_reports_the_boundary_actually_applied() -> None:
    payload = json.loads(run_cli("status", "--env", "test", "--json").stdout)
    decision = payload["decision"]
    assert decision["per_look_boundary"] < decision["alpha"], (
        "the whole point of the sequential correction is that the per-look boundary is "
        "stricter than the nominal alpha; a status page showing them equal is a status "
        "page that would hide the bug"
    )
    assert payload["registry"]["versions"], "an empty registry means the packaged data was not found"


def test_boundary_command_explains_the_cost_of_looking_repeatedly() -> None:
    output = run_cli("boundary", "--env", "test").stdout
    assert "per-look boundary" in output
    assert "requests needed per arm" in output


def test_models_lists_the_registry_with_fingerprints() -> None:
    payload = json.loads(run_cli("models", "--env", "test", "--json").stdout)
    assert "fraud:v1" in payload["versions"]
    fingerprints = payload["fingerprints"]
    assert fingerprints["fraud:v2"] == fingerprints["fraud:v2-copy"], (
        "the A/A control exists so that two registry entries can be known to be the same "
        "model; if the CLI reported different fingerprints the control would be a lie"
    )
    assert fingerprints["fraud:v2"] != fingerprints["fraud:v2-retrain"]
    assert "rules" in payload["allowed_implementations"], (
        "the allow-list is the reason a registry write is configuration and not code execution, "
        "so it is worth being able to see it"
    )


def test_simulate_is_deterministic_across_processes() -> None:
    first = json.loads(run_cli("simulate", "-n", "120", "--env", "test", "--json").stdout)
    second = json.loads(run_cli("simulate", "-n", "120", "--env", "test", "--json").stdout)
    assert first["served"] == second["served"], (
        "assignment must not depend on PYTHONHASHSEED: `hash()` is salted per process, so "
        "a router built on it keeps one entity on one variant within a process and moves it "
        "on the next deploy — the failure mode this asserts against"
    )
    assert first["decision"] == second["decision"]


def test_simulate_stops_a_broken_canary_and_says_what_it_rolled_back_to() -> None:
    payload = json.loads(
        run_cli(
            "simulate",
            "-n",
            "200",
            "--canary",
            "fraud:v3-flaky",
            "--weight",
            "0.5",
            "--env",
            "test",
            "--json",
        ).stdout
    )
    assert payload["rollbacks"], "a canary failing a quarter of its requests must not survive 200 of them"
    record = payload["rollbacks"][0]
    assert record["used_registry"] is False, (
        "a rollback that reads the registry cannot run when the registry is what is broken"
    )
    assert "fraud:v3-flaky" not in payload["deployment"]


def test_simulate_rejects_an_unregistered_canary_with_exit_two() -> None:
    process = run_cli("simulate", "--canary", "fraud:v99", "--env", "test", expect=2)
    assert "Traceback" not in process.stderr


def test_replay_without_traffic_explains_itself_instead_of_reporting_success() -> None:
    process = run_cli("replay", "fraud:v4-drifted", "--env", "test", expect=2)
    combined = process.stdout + process.stderr
    assert "no traffic" in combined or "nothing to replay" in combined
    assert "Traceback" not in process.stderr


def test_replay_reads_a_jsonl_log_and_finds_drift(tmp_path: Path) -> None:
    """The log is the interface a real replay uses: yesterday's traffic, not this process's."""
    log = tmp_path / "traffic.jsonl"
    lines = []
    for index in range(40):
        features = {
            "amount": 50.0 + (index * 37) % 900,
            "velocity_24h": index % 7,
            "is_new_device": index % 3 == 0,
        }
        lines.append(json.dumps({"request_id": f"log-{index}", "features": features, "score": 0.5}))
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = json.loads(
        run_cli("replay", "fraud:v4-drifted", "--log", str(log), "--env", "test", "--json").stdout
    )
    assert payload["requests"] == 40
    assert payload["agreement"] < 1.0


def test_balance_reports_realised_shares_close_to_the_configured_ones() -> None:
    payload = json.loads(run_cli("balance", "--samples", "20000", "--env", "test", "--json").stdout)
    assert abs(payload["fraud:v1"] - 1.0) < 1e-9, "the shipped deployment has one live variant"


def test_health_is_machine_readable() -> None:
    payload = json.loads(run_cli("health", "--env", "test", "--json").stdout)
    assert payload["rollbacks"] == 0
    assert payload["canary_under_judgement"] == []


def test_eval_runs_the_gate_and_exits_zero() -> None:
    payload = json.loads(run_cli("eval", "--env", "test", "--json").stdout)
    assert payload["gate"] == "PASSED"
    assert payload["passed"] == payload["cases"], "a passing gate means every case passed"
    assert payload["cases"] >= 30, "the standard is at least thirty golden examples"
    assert payload["metrics"]["shadow_isolation"] == 1.0


def test_an_unknown_env_is_refused_rather_than_silently_defaulted() -> None:
    process = run_cli("status", "--env", "nonsense", expect=2)
    assert "Traceback" not in process.stderr


# -- 2. the wheel ---------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel, install it into a throwaway venv, and return that venv.

    Non-editable on purpose. An editable install points back at the source tree, so it
    proves nothing about what the wheel contains — which is where the data files that the
    gateway cannot start without actually go missing.
    """
    if shutil.which("python") is None and not Path(sys.executable).exists():  # pragma: no cover
        pytest.skip("no interpreter to build with")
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
    wheels = sorted(dist.glob("mgate-*.whl"))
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
    executable = environment / "bin" / "mg"
    assert executable.exists(), "the `mg` entry point is not in the wheel"
    process = subprocess.run(  # noqa: S603
        [str(executable), *arguments],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=600,
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(cwd), "COLUMNS": "200"},
        check=False,
    )
    assert process.returncode == expect, (
        f"installed `mg {' '.join(arguments)}` in {cwd} exited {process.returncode}\n"
        f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    )
    return process.stdout


def test_the_wheel_carries_the_data_the_gateway_cannot_start_without(installed: Path, tmp_path: Path) -> None:
    """Run from a directory that is not the repository, with no PYTHONPATH.

    The registry and the YAML configuration live outside the package in a checkout, and a
    wheel that does not carry them produces a gateway that imports cleanly and has no
    models — which looks like a configuration mistake at the far end of a deployment.
    """
    foreign = tmp_path / "somewhere-else"
    foreign.mkdir()
    payload = json.loads(run_installed(installed, "status", "--env", "test", "--json", cwd=foreign))
    assert "fraud:v1" in payload["registry"]["versions"]
    assert payload["deployment"], "the shipped deployment came from the packaged YAML"


def test_the_installed_gate_passes_from_a_foreign_directory(installed: Path, tmp_path: Path) -> None:
    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    output = run_installed(installed, "eval", "--env", "test", "--json", cwd=foreign)
    payload = json.loads(output)
    assert payload["gate"] == "PASSED", "the golden set must be inside the wheel, not beside it"
    assert payload["cases"] >= 30


def test_the_installed_cli_simulates_and_rolls_back(installed: Path, tmp_path: Path) -> None:
    foreign = tmp_path / "third"
    foreign.mkdir()
    payload = json.loads(
        run_installed(
            installed,
            "simulate",
            "-n",
            "200",
            "--canary",
            "fraud:v3-flaky",
            "--weight",
            "0.5",
            "--env",
            "test",
            "--json",
            cwd=foreign,
        )
    )
    assert payload["rollbacks"]


def test_the_wheel_does_not_depend_on_a_development_tool(installed: Path, tmp_path: Path) -> None:
    """`pytest` and `ruff` are not installed in that venv, so importing the package proves it."""
    foreign = tmp_path / "fourth"
    foreign.mkdir()
    python = installed / "bin" / "python"
    process = subprocess.run(  # noqa: S603
        [
            str(python),
            "-c",
            "import mgate, mgate.api.app, mgate.cli, mgate.eval.harness, mgate.service; print('ok')",
        ],
        cwd=str(foreign),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert "ok" in process.stdout
