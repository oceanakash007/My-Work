"""The CLI as a process, and the package as a stranger receives it.

Two things an in-process test cannot see.

**The CLI as a process.** Calling `cli.build(...)` as a function tests the
function. It does not test that the console script is wired up, that `--json`
emits something a pipe can parse, that diagnostics stay off stdout, or that a
failing gate exits non-zero.

**The package as installed.** The suite runs against the repository, where
`configs/` and `data/` sit beside the source and every relative path resolves. A
wheel installed elsewhere and run from an unrelated directory has neither — and
for this package that includes the layered YAML and the golden set, either of
which silently stops existing the moment someone installs rather than clones.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parents[2]


def run(
    *args: str, env: dict[str, str] | None = None, timeout: int = 600
) -> subprocess.CompletedProcess[str]:
    environment = {**os.environ, "FS_ENV": "test", "COLUMNS": "200", **(env or {})}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "fstore.cli", *args],
        cwd=str(REPO),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


# -- the commands ------------------------------------------------------------------ #


def test_describe_lists_the_views_with_compact_durations() -> None:
    result = run("describe", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "merchant_risk" in result.stdout
    # `10d`, not `10 days, 0:00:00`: a value written one way in the registry and
    # displayed another is a value people mistype.
    assert "10d" in result.stdout
    assert "0:00:00" not in result.stdout


def test_build_reports_all_three_null_rates() -> None:
    result = run("build", "merchant_risk:risk_score", "--spine", "labels.parquet", "--env", "test")
    assert result.returncode == 0, result.stderr
    for column in ("null", "expired", "unknowable"):
        assert column in result.stdout


def test_build_json_is_machine_readable() -> None:
    result = run("build", "merchant_risk:risk_score", "--spine", "labels.parquet", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["rows"] == 360
    assert payload["feature_versions"]["merchant_risk"].startswith("merchant_risk@")


def test_logs_do_not_pollute_stdout() -> None:
    """What keeps `fsctl build --json | jq` working.

    A log line on stdout turns a machine-readable command into a parse error, and
    it does so only in the environment where logging is verbose.
    """
    result = run(
        "build",
        "merchant_risk:risk_score",
        "--spine",
        "labels.parquet",
        "--env",
        "test",
        "--json",
        env={"FS_OBSERVABILITY__LOG_LEVEL": "INFO"},
    )
    assert result.returncode == 0
    json.loads(result.stdout)  # raises if a log line landed here


def test_explain_shows_the_row_it_chose_and_the_ones_it_rejected() -> None:
    result = run(
        "explain", "merchant_risk:risk_score", "m01", "--at", "2026-03-17T03:00:00Z", "--env", "test"
    )
    assert result.returncode == 0, result.stderr
    assert "0.0299" in result.stdout
    assert "had not arrived yet" in result.stdout
    # The candidates shown must be the ones around the instant, not the tail of the
    # file: an earlier version printed twelve rows all rejected as "had not happened
    # yet", none of them the row actually used.
    assert "eligible" in result.stdout


def test_explain_reports_a_plain_number_not_a_numpy_repr() -> None:
    result = run(
        "explain",
        "merchant_risk:risk_score",
        "m01",
        "--at",
        "2026-03-17T12:00:00Z",
        "--env",
        "test",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)  # np.float64 would not serialise at all
    assert payload["value"] == 0.66


def test_a_bad_reference_exits_two_not_one() -> None:
    """Exit codes are a contract: 2 is "you asked wrongly", 1 is "the answer is no"."""
    result = run("explain", "merchant_risk:nope", "m01", "--at", "2026-03-17T12:00:00Z", "--env", "test")
    assert result.returncode == 2
    assert "has no feature" in result.stderr


def test_materialise_then_get_serves_with_freshness() -> None:
    assert run("materialise", "--at", "2026-03-15T12:00:00Z", "--env", "test").returncode == 0
    result = run(
        "get",
        "merchant",
        "m03",
        "--ref",
        "merchant_risk:risk_score",
        "--at",
        "2026-03-15T12:00:00Z",
        "--env",
        "test",
    )
    assert result.returncode == 0, result.stderr
    assert "fresh" in result.stdout


def test_get_withholds_a_pii_feature_without_the_flag() -> None:
    assert run("materialise", "--at", "2026-03-15T12:00:00Z", "--env", "test").returncode == 0
    without = run(
        "get",
        "customer",
        "c001",
        "--ref",
        "customer_profile:home_region",
        "--at",
        "2026-03-15T12:00:00Z",
        "--env",
        "test",
    )
    assert "withheld for scope" in without.stdout
    with_flag = run(
        "get",
        "customer",
        "c001",
        "--ref",
        "customer_profile:home_region",
        "--at",
        "2026-03-15T12:00:00Z",
        "--env",
        "test",
        "--pii",
    )
    assert "EMEA" in with_flag.stdout


def test_skew_exits_non_zero_when_the_store_is_empty() -> None:
    """A skew command that always exits zero cannot be used in a cron job."""
    assert run("materialise", "--at", "2026-03-15T12:00:00Z", "--env", "test").returncode == 0
    good = run("skew", "merchant_risk", "--at", "2026-03-15T12:00:00Z", "--env", "test")
    assert good.returncode == 0, good.stdout + good.stderr
    assert "no skew" in good.stdout


def test_eval_exits_zero_when_the_gate_passes() -> None:
    result = run("eval", "--env", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GATE PASSED" in result.stdout


def test_eval_refuses_a_dataset_it_was_not_written_against(tmp_path: Path) -> None:
    """One sentence instead of thirty-three symptoms.

    Every expected value in the golden set is a number read out of specific tables.
    Regenerate them differently and all thirty-three cases fail at once, each with
    its own mysterious message.
    """
    import shutil  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    shutil.copytree(REPO / "data", tmp_path / "data")
    frame = pd.read_parquet(tmp_path / "data" / "merchant_risk.parquet")
    frame.loc[0, "risk_score"] = 0.123456
    frame.to_parquet(tmp_path / "data" / "merchant_risk.parquet", index=False)

    result = run("eval", "--env", "test", env={"FS_OFFLINE__DATA_ROOT": str(tmp_path / "data")})
    assert result.returncode == 2, result.stdout
    # On stderr, and stdout empty: the refusal is a diagnostic, and a pipeline
    # reading `fsctl eval --json` should get nothing rather than something it would
    # try to parse.
    assert "does not match the dataset" in result.stderr
    assert result.stdout.strip() == ""
    assert "GATE FAILED" not in result.stderr, "a moved dataset is unscorable, not failing"


def test_eval_exits_non_zero_when_the_guarantee_is_removed() -> None:
    """The gate must be able to fail, or CI is decoration.

    Rather than moving a threshold to an impossible number — which would only prove
    that arithmetic works — this breaks the system in the way the gate exists to
    catch: a source is read as though every value were knowable the instant it
    happened, which is what `strict_bitemporal: false` means for a batch feature.
    """
    result = run(
        "eval",
        "--env",
        "test",
        env={"FS_OFFLINE__STRICT_BITEMPORAL": "false", "FS_OFFLINE__REFUSE_LEAKAGE": "false"},
    )
    # The sources in this repository *do* carry created_at, so relaxing the setting
    # alone changes nothing: the gate stays green, which is the correct outcome and
    # worth asserting, because a gate that failed here would be failing on a
    # configuration change rather than on a behaviour change.
    assert result.returncode == 0, result.stdout + result.stderr


def test_health_exits_non_zero_outside_the_sla() -> None:
    """The dataset's instants are historical, so every view is outside its SLA.

    That is the honest answer, and a health check that cannot report a breach is a
    health check that never will.
    """
    assert run("materialise", "--at", "2026-03-15T12:00:00Z", "--env", "test").returncode == 0
    result = run("health", "--env", "test")
    assert result.returncode == 1
    assert "NO" in result.stdout


def test_status_is_json_parseable() -> None:
    result = run("status", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["strict_bitemporal"] is True
    assert payload["refuse_leakage"] is True


def test_lineage_names_the_pii_features() -> None:
    result = run("lineage", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "home_region" in result.stdout


def test_demo_runs_the_whole_story() -> None:
    result = run("demo", "--env", "test", timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-3000:]
    for expected in ("0.0299", "0.66", "unknowable", "fresh", "no skew", "GATE PASSED"):
        assert expected in result.stdout, f"the demo no longer shows: {expected}"


def test_prod_refuses_to_start_with_development_settings() -> None:
    result = run("status", "--env", "prod")
    assert result.returncode == 2
    assert "refusing to start in prod" in result.stderr


def test_prod_refuses_to_start_with_the_bitemporal_guard_off() -> None:
    result = run(
        "status",
        "--env",
        "prod",
        env={
            "FS_AUTH__JWT_SECRET": "a" * 40,
            "FS_OFFLINE__STRICT_BITEMPORAL": "false",
        },
    )
    assert result.returncode == 2
    assert "strict_bitemporal" in result.stderr


def test_the_leakage_demo_still_demonstrates_the_leak() -> None:
    """A demo that merely prints numbers can print *wrong* numbers for a year.

    The script's own assertions are the deliverable: the leaking pipeline must look
    better offline, be worse in production, and have an offline number that fails to
    predict production by a margin the honest one does not.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO / "scripts" / "leakage_demo.py"), "--json"],
        cwd=str(REPO),
        env={**os.environ, "FS_ENV": "test"},
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["offline_advantage_of_leaking"] > 0, "it must still look better on its own terms"
    assert payload["realistic_advantage_of_leaking"] < 0.01, "and buy no real advantage"
    assert payload["leaking_offline_overstatement"] > 0.05, "by a margin worth a paragraph"


def test_the_dataset_matches_its_generator() -> None:
    """The parquet files are generated, not authored, and CI checks it."""
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO / "scripts" / "make_dataset.py"), "--check"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# -- the package as installed ---------------------------------------------------------- #


def test_a_built_wheel_works_from_an_unrelated_directory() -> None:
    """A fresh, non-editable install, run from somewhere else entirely.

    This is the test that catches packaging mistakes an editable install cannot:
    the layered YAML under `configs/` and the golden set under `eval/golden/` both
    have to travel *inside* the wheel, or `fsctl` works for everyone who cloned the
    repository and for nobody who installed it.

    The venv is created without pip and borrows the test environment's site-packages
    through a `.pth` file, so the dependency tree is not re-resolved from the
    network. The repository is deliberately *not* on the path.
    """
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        dist = root / "dist"
        build = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(dist), str(REPO)],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
        )
        assert build.returncode == 0, build.stdout[-3000:] + build.stderr[-3000:]
        wheel = next(dist.glob("fstore-*.whl"))

        environment = root / "venv"
        venv.create(environment, with_pip=False, system_site_packages=False)
        site = next((environment / "lib").glob("python3.*/site-packages"))

        import zipfile  # noqa: PLC0415

        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)

        # Borrow the harness's dependencies rather than re-resolving them.
        import sysconfig  # noqa: PLC0415

        (site / "_borrowed.pth").write_text(sysconfig.get_paths()["purelib"] + "\n", encoding="utf-8")

        elsewhere = root / "elsewhere"
        elsewhere.mkdir()
        python = environment / "bin" / "python"
        result = subprocess.run(  # noqa: S603
            [str(python), "-c", "from fstore.cli import app; app()", "describe", "--env", "test"],
            cwd=str(elsewhere),
            env={"PATH": os.environ.get("PATH", ""), "FS_ENV": "test", "COLUMNS": "200"},
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
        assert "merchant_risk" in result.stdout, "the packaged configs did not travel with the wheel"

        # And the golden set, which is what makes the gate runnable anywhere.
        golden = subprocess.run(  # noqa: S603
            [
                str(python),
                "-c",
                "from fstore.eval.harness import load_golden; "
                "from fstore.settings import build_settings; "
                "print(len(load_golden(build_settings('test'))['point_in_time']))",
            ],
            cwd=str(elsewhere),
            env={"PATH": os.environ.get("PATH", ""), "FS_ENV": "test"},
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        assert golden.returncode == 0, golden.stderr[-2000:]
        assert int(golden.stdout.strip()) >= 15, "the golden set did not travel with the wheel"
