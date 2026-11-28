"""The CLI as a process, and the package as a stranger receives it.

Two things an in-process test cannot see.

**The CLI as a process.** Calling `cli.extract(...)` as a function tests the
function. It does not test that the console script is wired up, that `--json`
emits something a pipe can parse, that a failing gate exits non-zero, or that a
citation marker survives the terminal.

**The package as installed.** The suite runs against the repository, where
`configs/` and `data/` sit beside the source and every relative path resolves. A
wheel installed elsewhere, run from an unrelated directory, has neither — and
for this package that includes the golden set, which has to ship *inside* the
wheel or the gate silently stops being runnable anywhere but a checkout.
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
    environment = {**os.environ, "DI_ENV": "test", "COLUMNS": "220", **(env or {})}
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "docint.cli", *args],
        cwd=str(REPO),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


# -- the commands ------------------------------------------------------------------ #


def test_extract_shows_values_pages_and_clauses() -> None:
    result = run("extract", "msa-northwind", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "GBP 1,200,000" in result.stdout
    assert "5.1" in result.stdout, "the clause label is missing from the output"


def test_extract_json_is_machine_readable() -> None:
    result = run("extract", "msa-northwind", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    cap = next(row for row in rows if row["name"] == "liability_cap")
    assert cap["page"] == 2
    assert json.loads(cap["bbox_json"])["x1"] > 0
    assert cap["quote"]


def test_logs_do_not_pollute_stdout() -> None:
    """Diagnostics on stderr, results on stdout, or `| jq` breaks."""
    result = run("queue", "--env", "test", "--json")
    assert result.returncode == 0, result.stderr
    json.loads(result.stdout)


def test_explain_shows_why_the_confidence_is_what_it_is() -> None:
    result = run("explain", "msa-brightline", "termination_notice_days", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "words only" in result.stdout
    assert "source text" in result.stdout


def test_signals_publishes_the_scoring_weights() -> None:
    """A threshold nobody can inspect is a threshold nobody can defend."""
    result = run("signals")
    assert result.returncode == 0, result.stderr
    assert "contradicted" in result.stdout
    assert "-0.30" in result.stdout


def test_the_queue_lists_the_flagged_field() -> None:
    result = run("queue", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "sow-harbourgate" in result.stdout
    assert "expiry_date" in result.stdout


def test_ask_answers_a_structured_question_from_the_store() -> None:
    result = run("ask", "which contracts have a termination notice shorter than 30 days", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "answered from: structured" in result.stdout
    assert "sow-harbourgate" in result.stdout


def test_citations_survive_the_terminal() -> None:
    """A citation marker looks exactly like a rich markup tag.

    Unescaped, `[msa-northwind, 3.3, p1]` is parsed as a style and silently
    removed — while the JSON output stays correct, which is how this goes
    unnoticed.
    """
    result = run("ask", "What happens to confidential information on termination?", "--env", "test")
    assert result.returncode == 0, result.stderr
    assert "[msa-northwind" in result.stdout


def test_render_writes_a_highlighted_page() -> None:
    result = run("render", "msa-northwind", "liability_cap", "--env", "test")
    assert result.returncode == 0, result.stderr
    path = Path(result.stdout.strip())
    assert path.is_file() and path.suffix == ".png"


def test_verify_checks_every_anchor() -> None:
    result = run("verify", "--env", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "still resolves" in result.stdout


def test_audit_verify_walks_the_chain() -> None:
    result = run("audit", "--env", "test", "--verify")
    assert result.returncode == 0, result.stdout
    assert "chain intact" in result.stdout


def test_redaction_publishes_its_blind_spots() -> None:
    """A redactor that hides what it cannot do gets trusted for it."""
    result = run("redaction")
    assert result.returncode == 0, result.stderr
    assert "not detected" in result.stdout
    assert "personal names" in result.stdout


def test_eval_exits_zero_when_the_gate_passes() -> None:
    result = run("eval", "--env", "test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GATE PASSED" in result.stdout


def test_eval_exits_non_zero_when_review_stops_happening() -> None:
    """The gate must be able to fail, or CI is decoration.

    Rather than move a threshold to an impossible number — which would only
    prove that arithmetic works — this breaks the system in the way the gate
    exists to catch: cross-field errors no longer route to review, so the
    contradiction in `sow-harbourgate.pdf` is auto-accepted into the store.
    Routing accuracy collapses and the command must exit non-zero.
    """
    result = run("eval", "--env", "test", env={"DI_REVIEW__REVIEW_ON_VALIDATION_ERROR": "false"})
    assert result.returncode != 0
    assert "GATE FAILED" in result.stdout


def test_eval_refuses_a_store_a_human_has_reviewed(tmp_path: Path) -> None:
    """Three false alarms, or one true sentence.

    The golden set describes what the extractor produces unaided. Evaluating a
    working store after a single correction used to report a wrong value, a
    routing miss and a validation rule that "did not fire" — none of them the
    actual problem, and nothing naming the review that caused all three.
    """
    store = {
        "DI_STORE__SQLITE_PATH": str(tmp_path / "reviewed.sqlite"),
        "DI_STORE__AUDIT_PATH": str(tmp_path / "audit.jsonl"),
    }
    assert run("eval", "--env", "test", env=store).returncode == 0

    decided = run(
        "review",
        "sow-harbourgate",
        "expiry_date",
        "--env",
        "test",
        "--reviewer",
        "a.reviewer",
        "--value",
        "2027-01-12",
        env=store,
    )
    assert decided.returncode == 0, decided.stdout + decided.stderr

    result = run("eval", "--env", "test", env=store)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "holds human review decisions" in result.stdout
    assert "sow-harbourgate" in result.stdout
    assert "GATE FAILED" not in result.stdout, "a reviewed store is unscorable, not failing"


def test_demo_runs_the_whole_story() -> None:
    result = run("demo", "--env", "test", timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    for expected in ("bbox", "expiry_after_effective", "reconcile_gross_profit", "chain intact", "GATE PASSED"):
        assert expected in result.stdout, f"the demo no longer shows: {expected}"


def test_health_reports_the_development_secret() -> None:
    result = run("health", "--env", "test")
    assert result.returncode != 0, "a dev-default signing secret is not a healthy service"
    assert "DI_JWT_SECRET" in result.stdout


def test_prod_refuses_to_start_with_development_settings() -> None:
    result = run("status", "--env", "prod")
    assert result.returncode != 0
    assert "refusing to start in prod" in (result.stdout + result.stderr)


def test_a_scanned_document_fails_with_an_instruction(tmp_path: Path) -> None:
    """An image-only PDF is not a parsing bug; it needs OCR, and says so.

    Returning an empty document instead would put a contract with zero clauses
    into the store, where every structured query silently excludes it.
    """
    from pdfplumber.utils.exceptions import PdfminerException  # noqa: F401  (import guard only)
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas as pdfcanvas

    scanned = tmp_path / "scanned.pdf"
    page = pdfcanvas.Canvas(str(scanned), pagesize=A4)
    page.rect(100, 100, 300, 300, fill=0)  # geometry only, no text
    page.showPage()
    page.save()

    from docint.parsing.pipeline import ScannedDocumentError, parse_pdf
    from docint.settings import build_settings

    with pytest.raises(ScannedDocumentError) as caught:
        parse_pdf(scanned, build_settings("test"))
    assert "OCR" in str(caught.value)
    assert "DI_PARSING__ALLOW_EMPTY" in str(caught.value)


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
        wheels = list(dist.glob("docint-*.whl"))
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
            [str(python), "-c", "import docint, docint.cli, docint.service; print(docint.__file__)"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        assert imported.returncode == 0, imported.stderr[-3000:]
        assert str(REPO) not in imported.stdout, "the installed package resolved back to the repository"

        script = environment / "bin" / "di"
        assert script.is_file(), "the `di` console script was not installed"

        # Without a corpus it must fail with an instruction, not a stack trace.
        naked = subprocess.run(  # noqa: S603
            [str(script), "status", "--env", "test"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
            env={**os.environ, "DI_ENV": "test", "DI_REPO_ROOT": str(elsewhere)},
        )
        assert "DI_REPO_ROOT" in (naked.stdout + naked.stderr) or "corpus" in (naked.stdout + naked.stderr)

        # Pointed at a corpus, it extracts — from a directory that is not the
        # repository, with nothing importable from it.
        workspace = tmp / "workspace"
        shutil.copytree(REPO / "data", workspace / "data")
        shutil.copytree(REPO / "configs", workspace / "configs")
        extracted = subprocess.run(  # noqa: S603
            [str(script), "extract", "msa-northwind", "--env", "test", "--json"],
            cwd=str(elsewhere),
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            env={**os.environ, "DI_ENV": "test", "DI_REPO_ROOT": str(workspace)},
        )
        assert extracted.returncode == 0, extracted.stdout[-3000:] + extracted.stderr[-3000:]
        rows = json.loads(extracted.stdout)
        assert any(row["name"] == "liability_cap" for row in rows)

        # The golden set must ship INSIDE the wheel. The gate is part of the
        # package's contract, and one that only runs in a source checkout is a
        # gate that stops running the day someone deploys.
        located = subprocess.run(  # noqa: S603
            [
                str(python),
                "-c",
                "from importlib.resources import files;"
                "print(len(files('docint.eval.golden').joinpath('golden_set.yaml').read_text()))",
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

    `docint` itself is installed properly, non-editable, from a built wheel —
    which is what this test is about. Its dependencies are borrowed through a
    `.pth` file rather than downloaded, because resolving them from an index
    would turn a packaging check into a flaky network test, and the versions
    already present are the ones every other test just validated against.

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
