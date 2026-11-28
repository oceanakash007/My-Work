"""The quality gate. Six metrics, each with a reason it exists.

What makes this gate worth having is that the expected verdicts were worked out from
the scenarios' definitions, not recorded from a run. A golden set captured from the
implementation asserts that the implementation has not changed; this one asserts it
is right.

* **decision_accuracy** — on scenarios whose correct verdict is known in advance, the
  rule reaches it. Gated at 1.0.
* **false_verdict_rate** — on A/A deployments, where the canary *is* the baseline, how
  often the rule concludes anything at all. This is the metric the naive rule fails
  catastrophically, and no amount of accuracy on real regressions substitutes for it.
* **shadow_isolation** — a shadow that always fails, and one that is slow, cannot fail
  a request, cannot be returned to a caller, and cannot appear in the caller's
  latency. Gated at 1.0: partial credit here is meaningless.
* **assignment_balance** — realised traffic shares match the configured weights, and
  assignment is reproducible across processes. A router that is merely deterministic
  can still be badly unbalanced, and an unbalanced split makes every comparison
  weaker than it claims.
* **rollback_integrity** — a rollback reaches the last known good deployment *without
  reading the registry*. "We could not roll back because the bad deploy took down the
  control plane" is a real outage shape.
* **replay_fidelity** — replaying logged traffic through the version that served it
  reproduces its outputs, and a drifted version is caught. The only check that finds a
  model which is wrong rather than broken.
"""

from __future__ import annotations

import json
import random
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from mgate.decide import DecisionEngine
from mgate.logging_setup import get_logger
from mgate.models import Deployment, Observation, Role, Variant, Verdict
from mgate.service import GatewayService
from mgate.settings import Settings

log = get_logger(__name__)


class ScenarioCase(BaseModel):
    """A synthetic deployment whose correct verdict is known from its definition."""

    id: str
    baseline_error_rate: float
    candidate_error_rate: float
    expect: str
    """One verdict, or several separated by `|`.

    Several is for a case where the *wrong* answers are known and the right one is not
    pinned down: a candidate two points beyond a two-point margin must never be
    promoted, and whether the rule rolls it back or holds depends on the sample. Writing
    `rollback` there would make the case a coin flip that flips whenever anything
    changes."""
    per_look: int = 20
    looks: int = 40
    candidate_p99_ms: float = 12.0
    reason: str = ""


class AACase(BaseModel):
    id: str
    trials: int = 60
    error_rate: float = 0.05
    per_look: int = 20
    looks: int = 20
    exercises: str = "comparison"
    """`comparison` or `guardrail`.

    Two different false-alarm mechanisms need two different traffic shapes, and a single
    shape cannot test both. A case sized for the statistical comparison needs thousands
    of requests per arm, by which point the guardrail's confidence bound has long since
    settled; a case sized for the guardrail evaluates in small increments where early
    noise is largest, and never reaches the comparison at all. Declaring which one a case
    is for is what lets the harness insist that it actually gets there."""

    margin: float | None = None
    """A per-case non-inferiority margin.

    Present because the sample size is derived from the margin: at the default 2% a case
    needs a couple of thousand requests per arm before the comparison runs at all, and a
    case that never gets past the sample-size gate measures the *guardrail* and nothing
    else. That is not a hypothetical weakness -- it is what the first version of this file
    did, and an ablation removing the sequential correction entirely still passed."""

    reason: str = ""


class IsolationCase(BaseModel):
    id: str
    shadow: str
    requests: int = 40
    max_added_latency_ms: float = 5.0
    sample_rate: float = 1.0
    reason: str = ""


class BalanceCase(BaseModel):
    id: str
    weights: dict[str, float]
    tolerance: float = 0.02
    samples: int = 20000
    reason: str = ""


class RollbackCase(BaseModel):
    id: str
    candidate: str
    weight: float = 0.5
    requests: int = 120
    max_p99_ms: float | None = None
    """A per-case latency limit, for exercising the latency guardrail without making
    the global budget so tight that every other case trips it."""

    reason: str = ""


class ReplayCase(BaseModel):
    id: str
    served_by: str
    replay_with: str
    expect_agreement: float
    tolerance: float = 0.01
    requests: int = 60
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
        for name, threshold in self.thresholds.items():
            score = self.metrics.get(name)
            if score is None:
                return False
            lower_is_better = name.endswith("_rate")
            if (score > threshold) if lower_is_better else (score < threshold):
                return False
        return True

    def render(self) -> str:
        lines = ["", f"{'metric':26}{'score':>8}{'threshold':>12}"]
        for name, threshold in sorted(self.thresholds.items()):
            score = self.metrics.get(name, float("nan"))
            lower_is_better = name.endswith("_rate")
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


@dataclass
class Scoreboard:
    """The accumulating state the scoring passes share.

    Passed explicitly rather than closed over, so each pass is a function that can be
    read and tested on its own.
    """

    result: EvalResult
    scores: dict[str, list[float]] = field(default_factory=dict)

    def record(self, name: str, ok: bool) -> None:
        self.scores.setdefault(name, []).append(1.0 if ok else 0.0)

    def observe(self, name: str, value: float) -> None:
        self.scores.setdefault(name, []).append(value)

    def fail(self, case: str, detail: str) -> None:
        self.result.failures.append({"case": case, "detail": detail})

    def counted(self) -> None:
        self.result.cases += 1

    def passed(self) -> None:
        self.result.passed_count += 1


def stable_seed(text: str) -> int:
    """A seed that does not change between processes.

    `hash(text)` is salted per process unless `PYTHONHASHSEED` is set, so seeding
    synthetic traffic with it makes the gate non-deterministic: the same commit passes
    on one run and fails on the next, which is the fastest way to teach a team to
    re-run CI until it goes green. This was not hypothetical — it was the first
    version of this file, and it failed exactly once in five.
    """
    import hashlib  # noqa: PLC0415

    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def load_golden(settings: Settings) -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / settings.eval.golden_path
    if not path.exists():  # pragma: no cover - a checkout always has it
        path = settings.resolved_path(f"src/mgate/{settings.eval.golden_path}")
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


# -- the scoring passes ---------------------------------------------------------------- #


def _synthetic_stream(
    generator: random.Random,
    baseline: str,
    candidate: str,
    baseline_rate: float,
    candidate_rate: float,
    per_look: int,
    candidate_p99_ms: float,
) -> list[Observation]:
    batch: list[Observation] = []
    for index in range(per_look):
        batch.append(
            Observation(
                request_id=f"{index}-b",
                reference=baseline,
                role=Role.BASELINE,
                ok=generator.random() >= baseline_rate,
                latency_ms=10.0,
            )
        )
        batch.append(
            Observation(
                request_id=f"{index}-c",
                reference=candidate,
                role=Role.CANARY,
                ok=generator.random() >= candidate_rate,
                latency_ms=candidate_p99_ms,
            )
        )
    return batch


def score_scenarios(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("scenarios", []):
        case = ScenarioCase(**raw)
        board.counted()
        settings = service.settings.model_copy(deep=True)
        settings.decision.max_looks = case.looks
        engine = DecisionEngine(settings.decision)
        generator = random.Random(stable_seed(case.id))
        seen: list[Observation] = []
        verdict = Verdict.HOLD
        for _ in range(case.looks):
            seen.extend(
                _synthetic_stream(
                    generator,
                    "baseline",
                    "candidate",
                    case.baseline_error_rate,
                    case.candidate_error_rate,
                    case.per_look,
                    case.candidate_p99_ms,
                )
            )
            decision = engine.decide("baseline", "candidate", seen)
            if decision.verdict is not Verdict.HOLD:
                verdict = decision.verdict
                break
        acceptable = {item.strip() for item in case.expect.split("|")}
        ok = verdict.value in acceptable
        board.record("decision_accuracy", ok)
        if ok:
            board.passed()
        else:
            board.fail(case.id, f"expected {' or '.join(sorted(acceptable))}, got {verdict.value}")


def score_aa(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("aa", []):
        case = AACase(**raw)
        board.counted()
        concluded = 0
        rolled_back = 0
        promoted = 0
        reached_the_test = 0
        for trial in range(case.trials):
            settings = service.settings.model_copy(deep=True)
            settings.decision.max_looks = case.looks
            if case.margin is not None:
                settings.decision.margin = case.margin
            engine = DecisionEngine(settings.decision)
            generator = random.Random(7000 + trial)
            seen: list[Observation] = []
            for _ in range(case.looks):
                seen.extend(
                    _synthetic_stream(
                        generator,
                        "baseline",
                        "candidate",
                        case.error_rate,
                        case.error_rate,
                        case.per_look,
                        10.0,
                    )
                )
                decision = engine.decide("baseline", "candidate", seen)
                if decision.p_value is not None:
                    reached_the_test += 1
                verdict = decision.verdict
                if verdict is Verdict.ROLLBACK:
                    rolled_back += 1
                    concluded += 1
                    break
                if verdict is Verdict.PROMOTE:
                    promoted += 1
                    concluded += 1
                    break
        rate = rolled_back / max(case.trials, 1)
        board.observe("false_rollback_rate", rate)
        if case.exercises == "comparison" and reached_the_test == 0:
            # Otherwise the metric reports 0.0 while measuring nothing: every trial
            # stopped at the sample-size gate and the comparison never ran.
            board.fail(
                case.id,
                f"no trial reached the statistical comparison in {case.looks} looks of "
                f"{case.per_look}; this case is declared as exercising the comparison and is "
                f"measuring the guardrail instead. Raise the traffic, or declare it as a "
                f"guardrail case.",
            )
        elif rate <= service.settings.eval.max_false_rollback_rate:
            board.passed()
        else:
            board.fail(
                case.id,
                f"rolled back in {rate:.1%} of A/A deployments ({promoted} promoted, "
                f"{case.trials - concluded} held), above the "
                f"{service.settings.eval.max_false_rollback_rate:.0%} limit",
            )


def score_isolation(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("isolation", []):
        case = IsolationCase(**raw)
        board.counted()
        original_rate = service.settings.shadow.sample_rate
        service.settings.shadow.sample_rate = case.sample_rate
        service.gateway.deploy(
            Deployment(
                variants=(
                    Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),
                    Variant(reference=case.shadow, role=Role.SHADOW, weight=0.0),
                ),
                note=f"isolation case {case.id}",
            )
        )
        failures: list[str] = []
        latencies: list[float] = []
        for index in range(case.requests):
            # Timed around the *whole call*, which is what a caller experiences.
            # `result.latency_ms` covers only the served model, so an ablation that runs
            # the shadow inline in the request path used to pass this check -- the gate
            # was measuring the one number that excludes the thing it was testing for.
            started = time.perf_counter()
            try:
                result = service.predict(
                    {"amount": 100.0 + index, "velocity_24h": index % 5, "is_new_device": index % 2},
                    f"iso-{case.id}-{index}",
                )
            except Exception as exc:
                failures.append(f"a shadow failed the request: {exc}")
                continue
            elapsed = (time.perf_counter() - started) * 1000
            if result.reference == case.shadow:
                failures.append("a shadow's result was returned to the caller")
            latencies.append(elapsed)

        service.settings.shadow.sample_rate = original_rate
        baseline_only = max(latencies) if latencies else 0.0
        if baseline_only > case.max_added_latency_ms:
            failures.append(
                f"caller latency reached {baseline_only:.1f}ms against a "
                f"{case.max_added_latency_ms:.1f}ms budget, so the shadow is in the request path"
            )
        board.record("shadow_isolation", not failures)
        if failures:
            board.fail(case.id, "; ".join(failures[:3]))
        else:
            board.passed()


def score_balance(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("balance", []):
        case = BalanceCase(**raw)
        board.counted()
        variants = tuple(
            Variant(
                reference=reference,
                role=Role.BASELINE if index == 0 else Role.CANARY,
                weight=weight,
            )
            for index, (reference, weight) in enumerate(case.weights.items())
        )
        deployment = Deployment(variants=variants, note=f"balance case {case.id}")
        service.gateway.deploy(deployment)
        realised = service.balance(case.samples)

        worst = 0.0
        for reference, expected in case.weights.items():
            worst = max(worst, abs(realised.get(reference, 0.0) - expected))
        # And reproducibility: a second, independently constructed service must
        # assign identically. `hash()` would not, because it is salted per process --
        # which breaks stickiness and replay, and only in production.
        other = GatewayService(service.settings, service.registry)
        other.gateway.deploy(deployment)
        stable = all(
            service.explain_routing(f"key-{index}", {"entity_id": f"e-{index}"})["chosen"]
            == other.explain_routing(f"key-{index}", {"entity_id": f"e-{index}"})["chosen"]
            for index in range(200)
        )
        score = max(0.0, 1.0 - worst / max(case.tolerance, 1e-9)) if worst > case.tolerance else 1.0
        board.observe("assignment_balance", score if stable else 0.0)
        if worst <= case.tolerance and stable:
            board.passed()
        else:
            board.fail(
                case.id,
                f"worst share error {worst:.4f} against a {case.tolerance} tolerance"
                + ("" if stable else "; assignment is not reproducible across processes"),
            )


def score_rollback(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("rollback", []):
        case = RollbackCase(**raw)
        board.counted()
        good = Deployment(
            variants=(Variant(reference="fraud:v1", role=Role.BASELINE, weight=1.0),),
            note="known good",
        )
        service.gateway.deploy(good)
        # Per-case, because the harness shares one service across cases and the
        # rollback list accumulates: without this the second case would read the
        # first one's record and report on state it never produced. That is exactly
        # what happened, and the symptom was a failure message describing a
        # deployment the case had not created.
        rollbacks_before = len(service.gateway.rollbacks)
        original_p99 = service.settings.decision.max_p99_ms
        if case.max_p99_ms is not None:
            service.settings.decision.max_p99_ms = case.max_p99_ms
            service.gateway.engine.settings.max_p99_ms = case.max_p99_ms
        service.deploy_canary(case.candidate, case.weight)

        for index in range(case.requests):
            with suppress(Exception):  # a canary that fails requests is the fixture
                service.predict(
                    {"amount": 150.0 + index, "velocity_24h": index % 4, "is_new_device": index % 2},
                    f"rb-{case.id}-{index}",
                )
        service.evaluate()

        service.settings.decision.max_p99_ms = original_p99
        service.gateway.engine.settings.max_p99_ms = original_p99

        problems: list[str] = []
        if len(service.gateway.rollbacks) == rollbacks_before:
            problems.append("no rollback happened")
        else:
            record = service.gateway.rollbacks[-1]
            if record.used_registry:
                problems.append(
                    "the rollback read the registry, so it could not run during a control-plane outage"
                )
            if service.gateway.deployment.baseline.reference != "fraud:v1":
                problems.append(
                    f"rolled back to {service.gateway.deployment.baseline.reference}, not the known good"
                )
            if service.gateway.deployment.canaries:
                problems.append("the canary is still receiving traffic after the rollback")
        board.record("rollback_integrity", not problems)
        if problems:
            board.fail(case.id, "; ".join(problems))
        else:
            board.passed()


def score_replay(service: GatewayService, golden: dict[str, Any], board: Scoreboard) -> None:
    for raw in golden.get("replay", []):
        case = ReplayCase(**raw)
        board.counted()
        service.gateway.deploy(
            Deployment(
                variants=(Variant(reference=case.served_by, role=Role.BASELINE, weight=1.0),),
                note=f"replay case {case.id}",
            )
        )
        service.gateway.request_log.clear()
        for index in range(case.requests):
            service.predict(
                {"amount": 80.0 + index * 3, "velocity_24h": index % 6, "is_new_device": index % 2},
                f"replay-{case.id}-{index}",
            )
        result = service.replay(case.replay_with)
        ok = abs(result.agreement - case.expect_agreement) <= case.tolerance
        board.record("replay_fidelity", ok)
        if ok:
            board.passed()
        else:
            board.fail(
                case.id,
                f"agreement {result.agreement:.3f} against an expected {case.expect_agreement:.3f} "
                f"(mean absolute difference {result.mean_absolute_difference})",
            )


PASSES = (score_scenarios, score_aa, score_isolation, score_balance, score_rollback, score_replay)


def run_eval(service: GatewayService) -> EvalResult:
    started = time.perf_counter()
    golden = load_golden(service.settings)
    result = EvalResult()
    board = Scoreboard(result=result)
    for scorer in PASSES:
        scorer(service, golden, board)

    # A rate where lower is better aggregates by its *worst* case, not by its mean.
    # Averaging false-alarm rates across cases with different traffic shapes hides a bad
    # one behind several clean ones: one A/A configuration rolling back 17% of the time
    # is a real defect whether or not three others are at zero, and with a mean it
    # reported 4% and passed. Everything else is an accuracy and averages.
    result.metrics = {}
    for name, values in board.scores.items():
        if not values:
            result.metrics[name] = 0.0
        elif name.endswith("_rate"):
            result.metrics[name] = max(values)
        else:
            result.metrics[name] = sum(values) / len(values)
    settings = service.settings.eval
    result.thresholds = {
        "decision_accuracy": settings.min_decision_accuracy,
        "false_rollback_rate": settings.max_false_rollback_rate,
        "shadow_isolation": settings.min_shadow_isolation,
        "assignment_balance": settings.min_assignment_balance,
        "rollback_integrity": settings.min_rollback_integrity,
        "replay_fidelity": settings.min_replay_fidelity,
    }
    # A threshold with no cases behind it reads as a passing metric, which is how a
    # whole section of a golden set can be deleted without the gate noticing.
    for name in result.thresholds:
        if name not in result.metrics:
            board.fail(
                f"metric:{name}", "no cases exercised this metric; the gate would pass on an empty set"
            )
    result.regressions = _regressions(service.settings, result.metrics)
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
        if name.endswith("_rate"):
            if metrics[name] > previous + tolerance:
                out.append(f"{name} rose from {previous:.3f} to {metrics[name]:.3f}")
        elif metrics[name] < previous - tolerance:
            out.append(f"{name} fell from {previous:.3f} to {metrics[name]:.3f}")
    return out


def write_baseline(settings: Settings, result: EvalResult) -> Path:
    """Write the committed baseline — the scores, not the run.

    `seconds` is left out deliberately: it changes on every machine, and committing it
    means a diff on a file whose whole purpose is that a diff is a regression.
    """
    path = settings.resolved_path(settings.eval.baseline_path)
    payload = {key: value for key, value in result.dump().items() if key != "seconds"}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
