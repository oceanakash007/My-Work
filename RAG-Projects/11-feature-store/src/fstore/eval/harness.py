"""The quality gate: hand-labelled cases over the synthetic dataset.

What makes this gate worth having is that the expected values were worked out by
reading the generator, not by running the code and recording what came back. A
golden set captured from the implementation asserts that the implementation has
not changed; this one asserts it is *right*.

Six metrics, and the reason each exists:

* **point_in_time_correctness** — the value at an instant is what the dataset says
  it was. Gated at 1.0: this is the claim, not a quality score.
* **leakage_rate** — how often a join returned something not yet knowable. Gated
  at 0.0, and measured independently of the audit inside the join so that turning
  the audit off is visible here rather than nowhere.
* **skew_rate** — offline against online. Gated at 0.0.
* **freshness_accuracy** — a served value is labelled fresh, stale or missing as
  the per-view SLA says it should be. A freshness flag that is wrong is worse than
  no flag, because people act on it.
* **null_accounting** — the null and expired rates a training set reports match
  the dataset's deliberate gaps. This is the metric that notices when a default
  starts quietly standing in for a missing value.
* **restatement_correctness** — a corrected value is visible after the correction
  arrived and not before. The case that distinguishes a bitemporal store from one
  with two timestamp columns.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from fstore.logging_setup import get_logger
from fstore.models import Freshness, LeakageError
from fstore.service import FeatureStore
from fstore.settings import Settings

log = get_logger(__name__)

FLOAT_TOLERANCE = 1e-6
"""How close a float has to be to count as the expected value.

Loose enough for a value that has been through parquet and JSON, tight enough that
a unit mismatch -- pence against pounds -- fails rather than passes."""


class PointInTimeCase(BaseModel):
    """One (reference, key, instant) with the value a human worked out."""

    id: str
    reference: str
    key: str
    as_of: str
    expect: Any = None
    expect_missing: bool = False
    reason: str = ""
    """Why this case is in the set. A case with no reason is a case nobody can
    judge when it fails."""


class FreshnessCase(BaseModel):
    id: str
    entity: str
    reference: str
    key: str
    as_of: str
    materialise_at: str
    expect: str
    reason: str = ""


class NullCase(BaseModel):
    id: str
    reference: str
    expect_null_rate: float
    expect_expired_rate: float = 0.0
    expect_unknowable_rate: float = 0.0
    tolerance: float = 0.0005
    reason: str = ""


class EvalResult(BaseModel):
    cases: int = 0
    passed_count: int = 0
    metrics: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    failures: list[dict[str, str]] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        if self.failures or self.regressions:
            return False
        return all(
            self.metrics.get(name, 0.0) >= threshold
            if not name.endswith("_rate") or name == "null_accounting"
            else self.metrics.get(name, 1.0) <= threshold
            for name, threshold in self.thresholds.items()
        )

    def render(self) -> str:
        lines = ["", f"{'metric':26}{'score':>8}{'threshold':>12}"]
        for name, threshold in sorted(self.thresholds.items()):
            score = self.metrics.get(name, float("nan"))
            lower_is_better = name.endswith("_rate") and name != "null_accounting"
            ok = score <= threshold if lower_is_better else score >= threshold
            lines.append(f"{name:26}{score:8.3f}{threshold:12.3f}  {'ok' if ok else 'FAIL'}")
        lines.append("")
        lines.append(f"{self.cases} cases, {self.passed_count} passed, {self.seconds:.1f}s")
        for failure in self.failures:
            lines.append(f"  FAIL {failure['case']}: {failure['detail']}")
        for regression in self.regressions:
            lines.append(f"  REGRESSION {regression}")
        lines.append("")
        lines.append("GATE PASSED" if self.passed else "GATE FAILED")
        return "\n".join(lines)

    def dump(self) -> dict[str, Any]:
        return {
            "cases": self.cases,
            "passed": self.passed_count,
            "metrics": {name: round(value, 6) for name, value in self.metrics.items()},
            "thresholds": self.thresholds,
            "failures": self.failures,
            "regressions": self.regressions,
            "gate": "PASSED" if self.passed else "FAILED",
            "seconds": round(self.seconds, 3),
        }


class DatasetMismatchError(RuntimeError):
    """The dataset is not the one the golden set was written against.

    Raised rather than scored. Every expected value in the golden set is a number
    read out of specific tables; regenerate them with a different coefficient and
    all thirty-three cases fail at once, each with its own mysterious message. One
    sentence naming the mismatch is worth more than thirty-three symptoms of it,
    and it is the difference between "the join broke" and "the data moved".
    """


def dataset_fingerprint(root: Path, names: list[str]) -> dict[str, str]:
    """Hash each table's *contents*, canonically.

    Not the parquet bytes: page layout and metadata move between pyarrow versions,
    so a byte hash would report a mismatch on every upgrade and teach everyone to
    pass --skip-fingerprint.
    """
    import hashlib  # noqa: PLC0415

    out: dict[str, str] = {}
    for name in names:
        frame = pd.read_parquet(root / name)
        canonical = frame.sort_values(list(frame.columns)).to_csv(index=False)
        out[name] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return out


def _refuse_a_different_dataset(store: FeatureStore, golden: dict[str, Any]) -> None:
    expected = golden.get("dataset_fingerprint") or {}
    if not expected:
        return
    actual = dataset_fingerprint(store.settings.data_root, sorted(expected))
    differing = sorted(name for name in expected if expected[name] != actual.get(name))
    if differing:
        raise DatasetMismatchError(
            f"{', '.join(differing)} does not match the dataset this golden set was written against. "
            "Either run `python scripts/make_dataset.py` to restore it, or -- if the change was "
            "deliberate -- re-derive the expected values and update `dataset_fingerprint`."
        )


def load_golden(settings: Settings) -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / settings.eval.golden_path
    if not path.exists():
        path = settings.resolved_path(f"src/fstore/{settings.eval.golden_path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


@dataclass
class Scoreboard:
    """The accumulating state the five scoring passes share.

    Passed explicitly rather than closed over, so each pass below is a function
    that can be read -- and tested -- on its own. `run_eval` was one 136-statement
    function with five sections separated by comments, which is the shape a gate
    grows into and the shape nobody reviews.
    """

    result: EvalResult
    scores: dict[str, list[float]] = field(default_factory=dict)

    def record(self, name: str, ok: bool) -> None:
        self.scores.setdefault(name, []).append(1.0 if ok else 0.0)

    def observe(self, name: str, rate: float) -> None:
        """For a metric that is already a rate rather than a pass/fail."""
        self.scores.setdefault(name, []).append(rate)

    def fail(self, case: str, detail: str) -> None:
        self.result.failures.append({"case": case, "detail": detail})

    def passed(self) -> None:
        self.result.passed_count += 1

    def counted(self) -> None:
        self.result.cases += 1


def _score_point_in_time(store: FeatureStore, golden: dict[str, Any], board: Scoreboard) -> None:
    # -- 1. point-in-time values, and restatements --------------------------------- #
    for raw in golden.get("point_in_time", []):
        case = PointInTimeCase(**raw)
        board.counted()
        metric = "restatement_correctness" if "restat" in case.reason.lower() else "point_in_time_correctness"
        try:
            explained = store.explain(case.reference, case.key, case.as_of)
        except (ValueError, LeakageError) as exc:
            board.record(metric, False)
            board.fail(case.id, f"explain raised: {exc}")
            continue
        actual = explained["value"]
        if case.expect_missing:
            ok = actual is None
            detail = f"expected no value, got {actual!r}"
        elif actual is None:
            ok = False
            detail = f"expected {case.expect!r}, got nothing"
        elif isinstance(case.expect, float):
            ok = abs(float(actual) - case.expect) < FLOAT_TOLERANCE
            detail = f"expected {case.expect!r}, got {actual!r}"
        else:
            ok = str(actual) == str(case.expect)
            detail = f"expected {case.expect!r}, got {actual!r}"
        board.record(metric, ok)
        if ok:
            board.passed()
        else:
            board.fail(case.id, detail)


def _score_leakage(store: FeatureStore, golden: dict[str, Any], board: Scoreboard) -> None:
    # -- 2. leakage, measured over the whole label window --------------------------- #
    # Independent of the audit inside the join: this reads the *output* and checks
    # every attached value against the source. If somebody sets refuse_leakage to
    # false, the audit goes quiet and this metric does not.
    for raw in golden.get("leakage", []):
        board.counted()
        reference = str(raw["reference"])
        view = store.registry.view(reference.split(":", 1)[0])
        entity = store.registry.entity(view.entity)
        spine = store.load_spine(str(raw["spine"]))
        try:
            frame, _ = store.training_set(spine, [reference])
        except LeakageError as exc:
            # The join's own audit caught it first. Scored as total leakage and
            # reported with the message rather than allowed to propagate: a gate
            # that crashes leaves a traceback as CI's only artefact, and the number
            # a reviewer needs -- "how much leaked" -- is then nowhere.
            board.observe("leakage_rate", 1.0)
            board.fail(str(raw["id"]), f"the join refused this build: {exc}")
            continue
        features = store.builder.prepared(view)
        violations = 0
        checked = 0
        as_of = pd.to_datetime(frame["as_of"], utc=True)
        for position in range(len(frame)):
            value = frame.iloc[position][reference]
            if pd.isna(value):
                continue
            checked += 1
            key = frame.iloc[position][entity.join_key]
            instant = as_of.iloc[position]
            knowable = features[
                (features[entity.join_key] == key) & (features[view.created_time_column] <= instant)
            ]
            column = reference.split(":")[1]
            if value not in set(knowable[column].tolist()):
                violations += 1
        rate = 0.0 if checked == 0 else violations / checked
        board.observe("leakage_rate", rate)
        if violations == 0:
            board.passed()
        else:
            board.fail(
                str(raw["id"]), f"{violations} of {checked} values were not knowable at their as-of instant"
            )


def _score_skew(store: FeatureStore, golden: dict[str, Any], board: Scoreboard) -> None:
    # -- 3. skew ------------------------------------------------------------------- #
    for raw in golden.get("skew", []):
        board.counted()
        instant = pd.Timestamp(str(raw["as_of"]))
        if instant.tzinfo is None:
            instant = instant.tz_localize("UTC")
        # Clear first, and the reason is worth knowing: `write` refuses to move a
        # value backwards, so materialising at an earlier instant than the last run
        # leaves the newer value in place and every key reads as skewed. That guard
        # is correct for production -- a backfill must not undo tonight's job -- and
        # it makes "what would serving have held at 03:00" answerable only from a
        # clean view. Without this line the case ordering in this file would change
        # the result, which is the worst property a gate can have.
        store.store.clear_view(str(raw["view"]))
        try:
            store.materialise(str(raw["view"]), instant.to_pydatetime())
            report = store.skew(str(raw["view"]), as_of=instant.to_pydatetime())
        except LeakageError as exc:
            # Materialisation runs the same join, so it is refused by the same
            # audit. Scored, not raised: every metric this gate reports has to
            # survive the system being broken, or the gate cannot describe the
            # breakage it exists to find.
            board.observe("skew_rate", 1.0)
            board.fail(str(raw["id"]), f"materialisation was refused: {exc}")
            continue
        board.observe("skew_rate", report.rate)
        if report.ok:
            board.passed()
        else:
            detail = f"{len(report.mismatches)} mismatch(es), {len(report.missing_online)} missing online"
            if report.mismatches:
                detail += f"; first: {report.mismatches[0]}"
            board.fail(str(raw["id"]), detail)


def _score_freshness(store: FeatureStore, golden: dict[str, Any], board: Scoreboard) -> None:
    # -- 4. freshness -------------------------------------------------------------- #
    for raw in golden.get("freshness", []):
        case = FreshnessCase(**raw)
        board.counted()
        view_name = case.reference.split(":")[0]
        # Same reason as the skew cases above: a freshness case states the instant
        # its store was materialised at, and that only holds from a clean view.
        store.store.clear_view(view_name)
        try:
            store.materialise(view_name, pd.Timestamp(case.materialise_at).to_pydatetime())
        except LeakageError as exc:
            board.record("freshness_accuracy", False)
            board.fail(case.id, f"materialisation was refused: {exc}")
            continue
        vectors = store.serve(
            case.entity,
            [case.key],
            [case.reference],
            as_of=pd.Timestamp(case.as_of).to_pydatetime(),
            scopes=frozenset({store.settings.redaction.pii_scope}),
        )
        served = vectors[0].values.get(case.reference)
        actual = Freshness.MISSING.value if served is None else served.freshness.value
        ok = actual == case.expect
        board.record("freshness_accuracy", ok)
        if ok:
            board.passed()
        else:
            board.fail(case.id, f"expected {case.expect}, got {actual}")


def _score_nulls(store: FeatureStore, golden: dict[str, Any], board: Scoreboard) -> None:
    # -- 5. null accounting -------------------------------------------------------- #
    null_cases = golden.get("nulls", [])
    if null_cases:
        spine = store.load_spine(str(golden.get("null_spine", "labels.parquet")))
        references = [str(item["reference"]) for item in null_cases]
        try:
            _, metadata = store.training_set(spine, references)
        except LeakageError as exc:
            for raw in null_cases:
                board.counted()
                board.record("null_accounting", False)
                board.fail(str(raw["id"]), f"the join refused this build: {exc}")
            return
        for raw in null_cases:
            case = NullCase(**raw)
            board.counted()
            actual_null = metadata.null_rate.get(case.reference, -1.0)
            actual_expired = metadata.expired_rate.get(case.reference, -1.0)
            actual_unknowable = metadata.unknowable_rate.get(case.reference, -1.0)
            ok = (
                abs(actual_null - case.expect_null_rate) <= case.tolerance
                and abs(actual_expired - case.expect_expired_rate) <= case.tolerance
                and abs(actual_unknowable - case.expect_unknowable_rate) <= case.tolerance
            )
            board.record("null_accounting", ok)
            if ok:
                board.passed()
            else:
                board.fail(
                    case.id,
                    f"null {actual_null:.6f} (expected {case.expect_null_rate}), "
                    f"expired {actual_expired:.6f} (expected {case.expect_expired_rate}), "
                    f"unknowable {actual_unknowable:.6f} (expected {case.expect_unknowable_rate})",
                )


def run_eval(store: FeatureStore) -> EvalResult:
    started = time.perf_counter()
    golden = load_golden(store.settings)
    _refuse_a_different_dataset(store, golden)
    result = EvalResult()
    scores: dict[str, list[float]] = {}

    def record(name: str, ok: bool) -> None:
        scores.setdefault(name, []).append(1.0 if ok else 0.0)

    def fail(case: str, detail: str) -> None:
        result.failures.append({"case": case, "detail": detail})

    board = Scoreboard(result=result)
    for scorer in (
        _score_point_in_time,
        _score_leakage,
        _score_skew,
        _score_freshness,
        _score_nulls,
    ):
        scorer(store, golden, board)
    scores = board.scores

    result.metrics = {name: (sum(values) / len(values) if values else 0.0) for name, values in scores.items()}
    result.thresholds = {
        "point_in_time_correctness": store.settings.eval.min_point_in_time_correctness,
        "restatement_correctness": store.settings.eval.min_point_in_time_correctness,
        "leakage_rate": store.settings.eval.max_leakage_rate,
        "skew_rate": store.settings.eval.max_skew_rate,
        "freshness_accuracy": store.settings.eval.min_freshness_accuracy,
        "null_accounting": store.settings.eval.min_null_accounting,
    }
    # A threshold with no cases behind it reads as a passing metric, which is how
    # a whole section of a golden set can be deleted without the gate noticing.
    missing = [name for name in result.thresholds if name not in result.metrics]
    if missing:
        for name in missing:
            board.fail(
                f"metric:{name}", "no cases exercised this metric; the gate would pass on an empty set"
            )
    result.regressions = _regressions(store.settings, result.metrics)
    result.seconds = time.perf_counter() - started
    log.info("eval_complete", cases=result.cases, passed=result.passed_count, gate=result.passed)
    return result


def _regressions(settings: Settings, metrics: dict[str, float]) -> list[str]:
    path = settings.resolved_path(settings.eval.baseline_path)
    if not path.exists():
        return []
    try:
        baseline = json.loads(path.read_text(encoding="utf-8")).get("metrics", {})
    except (OSError, ValueError) as exc:
        log.warning("baseline_unreadable", path=str(path), error=str(exc)[:160])
        return []
    tolerance = settings.eval.regression_tolerance
    out: list[str] = []
    for name, previous in baseline.items():
        if name not in metrics:
            continue
        lower_is_better = name.endswith("_rate") and name != "null_accounting"
        if lower_is_better:
            if metrics[name] > previous + tolerance:
                out.append(f"{name} rose from {previous:.3f} to {metrics[name]:.3f}")
        elif metrics[name] < previous - tolerance:
            out.append(f"{name} fell from {previous:.3f} to {metrics[name]:.3f}")
    return out


def write_baseline(settings: Settings, result: EvalResult) -> Path:
    """Write the committed baseline — the scores, not the run.

    `seconds` is left out deliberately: it changes on every machine, and
    committing it means a diff on a file whose whole purpose is that a diff is a
    regression.
    """
    path = settings.resolved_path(settings.eval.baseline_path)
    payload = {key: value for key, value in result.dump().items() if key != "seconds"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
