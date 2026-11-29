"""Break one property at a time and assert the gate notices.

A gate that has never failed is a gate nobody has any reason to trust. Each test here
removes one guarantee and asserts two things: that the gate fails, and that it fails on
the *right metric*. The second half matters more — a gate that goes red for the wrong
reason sends whoever is on call to the wrong file.

Writing these is what found the two statistical flaws recorded in the changelog: the
guardrail firing on small-sample noise, and the sample size being derived from a noisy
baseline estimate. Neither was visible from reading the code.
"""

from __future__ import annotations

from typing import Any

import pytest

from mgate.decide import DecisionEngine
from mgate.eval.harness import EvalResult, run_eval
from mgate.models import Verdict
from mgate.service import GatewayService
from mgate.settings import build_settings

pytestmark = pytest.mark.slow


def evaluate(**overrides: Any) -> EvalResult:
    settings = build_settings("test")
    for key, value in overrides.items():
        section, _, field = key.partition("__")
        setattr(getattr(settings, section), field, value)
    return run_eval(GatewayService(settings))


def off_threshold(result: EvalResult) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, threshold in result.thresholds.items():
        score = result.metrics.get(name)
        if score is None:
            continue
        lower_is_better = name.endswith("_rate")
        if (score > threshold) if lower_is_better else (score < threshold):
            out[name] = round(score, 3)
    return out


def test_the_gate_passes_unmodified() -> None:
    """The control. Without it the ablations below prove nothing."""
    result = evaluate()
    assert result.passed, result.render()
    assert result.cases >= 30, "the Global Standards ask for at least thirty golden examples"
    assert not result.failures


def test_the_gate_is_deterministic() -> None:
    """Run twice, get the same numbers.

    The first version of the harness seeded its synthetic traffic with `hash(case.id)`,
    which Python salts per process — so the same commit passed on one run and failed on
    the next. A gate that fails at random teaches a team to re-run CI until it is green,
    which is worse than having no gate.
    """
    first, second = evaluate(), evaluate()
    assert first.metrics == second.metrics
    assert first.cases == second.cases


def test_the_sequential_correction_is_not_claimed_to_be_gate_visible() -> None:
    """The ablation that is deliberately *not* here, and why.

    Removing the sequential correction does not fail the gate, and three attempts to
    make it do so all failed honestly:

    * On A/A data it makes almost no difference, because a non-zero margin already
      makes a false rollback vanishingly rare — the observed difference would have to
      exceed the margin *plus* a couple of standard errors.
    * On a real regression a looser boundary is *better*: it concludes sooner. Measured,
      on a candidate 2.8 points beyond a 2-point margin: nominal alpha rolls back after
      1,740 requests, the corrected boundary is still holding at 2,400.
    * Counting A/A promotions as errors made the metric fire at 80-100% — on a rule that
      was working, because with enough traffic on identical arms the interval genuinely
      fits inside the margin.

    So the correction's cost is latency-to-detection and its benefit is a controlled
    false-positive rate *when the margin is small*. That property is proved directly, by
    simulation, in `test_decide.py::test_the_pocock_boundary_actually_controls_the_error_rate`
    — which runs at margin zero, where it is the only thing standing between the rule and
    a 22% false-alarm rate.

    This test exists to keep that reasoning attached to the code rather than in a commit
    message, and to stop the ablation being "restored" as an assertion that is not true.
    """
    from mgate.decide import pocock_boundary  # noqa: PLC0415

    settings = build_settings("test")
    boundary = pocock_boundary(settings.decision.alpha, settings.decision.max_looks)
    assert boundary < settings.decision.alpha
    assert evaluate().passed, "the control must still pass, or the note above is stale"


def test_removing_the_guardrails_confidence_bound_fails_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ablation 2: compare the observed rate against the limit, as everybody does.

    Three errors in twenty requests then trips a 10% guardrail, which a variant with a
    true 5% rate produces about one time in thirteen. This is not a hypothetical: it was
    measured at 11.7% against a nominal 5%.
    """
    from mgate.decide import DecisionEngine as Engine  # noqa: PLC0415
    from mgate.models import Decision, Reason  # noqa: PLC0415

    original = Engine._guardrails

    def observed_rate_only(self: Engine, baseline: Any, candidate: Any) -> Any:
        if candidate.requests < self.settings.guardrail_min_sample:
            return None
        if candidate.error_rate > self.settings.max_error_rate:
            return Decision(
                verdict=Verdict.ROLLBACK,
                reason=Reason.GUARDRAIL_ERRORS,
                detail="ablation: the observed rate, with no confidence bound",
                baseline=baseline,
                candidate=candidate,
            )
        return original(self, baseline, candidate)

    monkeypatch.setattr(Engine, "_guardrails", observed_rate_only)
    result = evaluate()
    assert not result.passed
    assert "false_rollback_rate" in off_threshold(result), off_threshold(result)
    assert any("aa_guardrail" in failure["case"] for failure in result.failures), result.failures


def test_removing_the_event_floor_fails_the_gate() -> None:
    """Ablation 3: run the comparison before either arm has seen errors.

    The normal approximation behind every number needs a handful of events, and a
    zero-error baseline *shrinks* the required sample — so the rule reaches its most
    confident conclusions from its least informative data.
    """
    result = evaluate(decision__min_events=0)
    assert not result.passed
    off = off_threshold(result)
    assert "decision_accuracy" in off or "false_rollback_rate" in off, off


def test_sizing_from_the_point_estimate_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 4: size the test from the observed baseline rate.

    Obviously right, and a trap: the observed rate is noisy, and the noise runs the wrong
    way. A run of luck that makes the baseline look clean both shrinks the requirement
    and inflates the apparent difference, so the two errors compound.
    """
    from mgate import decide as module  # noqa: PLC0415

    monkeypatch.setattr(
        module,
        "conservative_rate",
        lambda errors, requests, confidence=0.95: errors / requests if requests else 0.0,  # noqa: ARG005
    )
    result = evaluate(decision__min_events=0)
    assert not result.passed


def test_letting_a_shadow_answer_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 5: route to a shadow.

    The property the whole gateway rests on. Broken here by making the router return the
    shadow, which is what a refactor returning "the last variant configured" would do.
    """
    from mgate.router import Router  # noqa: PLC0415

    def leaking(self: Router, deployment: Any, request_id: str, features: dict[str, Any]) -> Any:  # noqa: ARG001
        shadows = deployment.shadows
        return shadows[0] if shadows else deployment.live()[0]

    monkeypatch.setattr(Router, "choose", leaking)
    result = evaluate()
    assert not result.passed
    assert "shadow_isolation" in off_threshold(result), off_threshold(result)


def test_awaiting_a_shadow_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 6: run the shadow inline, in the request path.

    The subtlest of the three isolation properties and the one that gets lost: the
    shadow's answer is still discarded and its exceptions are still caught, so every
    other isolation check passes. Only the latency budget notices.
    """
    from mgate.gateway import Gateway  # noqa: PLC0415

    def inline(self: Gateway, features: dict[str, Any], request_id: str) -> int:
        if not self.settings.shadow.enabled:
            return 0
        dispatched = 0
        for shadow in self.router.shadows(self.deployment, request_id, self.settings.shadow.sample_rate):
            self._shadow_body(shadow, features, request_id)
            dispatched += 1
        return dispatched

    monkeypatch.setattr(Gateway, "_dispatch_shadows_sync", inline)
    result = evaluate()
    assert not result.passed
    assert "shadow_isolation" in off_threshold(result), off_threshold(result)
    assert any("request path" in failure["detail"] for failure in result.failures), result.failures


def test_rolling_back_via_the_registry_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 7: read the registry to roll back.

    Which cannot run when the registry is what is broken. The record's `used_registry`
    field exists so the gate can see the difference.
    """
    from mgate.gateway import Gateway  # noqa: PLC0415

    original = Gateway.rollback

    def via_registry(self: Gateway, reason: Any, detail: str) -> Any:
        record = original(self, reason, detail)
        # The *recorded* record, because that is what an operator and the gate read. An
        # earlier version of this ablation returned a modified copy and changed nothing
        # anybody looks at — which is its own small lesson about where state lives.
        amended = record.model_copy(update={"used_registry": True})
        self.rollbacks[-1] = amended
        return amended

    monkeypatch.setattr(Gateway, "rollback", via_registry)
    result = evaluate()
    assert not result.passed
    assert "rollback_integrity" in off_threshold(result), off_threshold(result)


def test_a_rollback_that_leaves_the_canary_serving_fails_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ablation 8: record the rollback and change nothing.

    The failure mode that looks fine in every dashboard: the decision was made, the
    counter went up, the log line was written, and the broken canary is still taking
    half the traffic. Recording an intention is not performing an action, and the gate
    checks the *deployment* afterwards rather than the record.
    """
    from mgate.gateway import Gateway  # noqa: PLC0415
    from mgate.models import RollbackRecord  # noqa: PLC0415

    def record_only(self: Gateway, reason: Any, detail: str) -> Any:
        record = RollbackRecord(
            from_deployment=self.deployment.describe(),
            to_deployment=self.last_known_good.describe(),
            reason=reason,
            detail=detail,
            used_registry=False,
        )
        self.rollbacks.append(record)
        return record

    monkeypatch.setattr(Gateway, "rollback", record_only)
    result = evaluate()
    assert not result.passed
    assert "rollback_integrity" in off_threshold(result), off_threshold(result)
    assert any("still receiving traffic" in failure["detail"] for failure in result.failures), result.failures


def test_an_unbalanced_router_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 9: assign on the low bits of the key rather than on a hash.

    A router that is deterministic but unbalanced passes every determinism test and makes
    every comparison weaker than it claims — the arms end up different sizes, and nothing
    in the decision log says so.

    (Pooling a shadow's observations into the live comparison is the other property worth
    ablating, and it is covered directly by
    `test_decide.py::test_shadow_observations_never_enter_the_comparison`: the gate's
    scenario cases build their own synthetic observations, so there is no shadow in them
    to pool.)
    """
    from mgate import router as module  # noqa: PLC0415

    def skewed(key: str, salt: str) -> float:  # noqa: ARG001
        digits = "".join(character for character in key if character.isdigit()) or "0"
        return (int(digits[-1]) % 3) / 3.0

    monkeypatch.setattr(module, "bucket", skewed)
    result = evaluate()
    assert not result.passed
    assert "assignment_balance" in off_threshold(result), off_threshold(result)


def test_a_gate_with_no_cases_does_not_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deleting a section of the golden set must fail, not silently pass.

    A threshold with no cases behind it reads as a passing metric, which is how a whole
    category of checks disappears without anybody noticing.
    """
    from mgate.eval import harness  # noqa: PLC0415

    monkeypatch.setattr(harness, "load_golden", lambda settings: {})  # noqa: ARG005
    result = evaluate()
    assert not result.passed
    assert len(result.failures) == len(result.thresholds)
    assert all("no cases exercised" in failure["detail"] for failure in result.failures)


def test_the_naive_rule_would_fail_this_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rule the repository argues against, run through the gate itself.

    `naive_decide` is kept in the codebase for the demonstration, and this is the
    assertion that keeps the demonstration honest: the gate must reject it.
    """
    from mgate.decide import naive_decide  # noqa: PLC0415

    settings = build_settings("test")
    service = GatewayService(settings)

    class NaiveEngine(DecisionEngine):
        def decide(self, baseline_reference: str, candidate_reference: str, observations: Any) -> Any:
            return naive_decide(
                baseline_reference, candidate_reference, observations, self.settings.min_sample
            )

    service.gateway.engine = NaiveEngine(settings.decision)
    from mgate.eval import harness as harness_module  # noqa: PLC0415

    # The harness constructs an engine of its own for the pure-statistics passes, so both
    # the served engine and that one have to be the naive rule; patching only the first
    # would measure the corrected rule and quietly pass.
    monkeypatch.setattr(harness_module, "DecisionEngine", NaiveEngine)
    result = run_eval(service)
    assert not result.passed
    assert "false_rollback_rate" in off_threshold(result), off_threshold(result)
    assert result.metrics["false_rollback_rate"] > 0.3, (
        "the naive rule is supposed to roll back constantly on identical models; if it no "
        "longer does, the premise of this repository has stopped holding"
    )


def test_verdicts_are_the_three_documented_ones() -> None:
    """A fourth verdict would need a fourth branch everywhere it is handled."""
    assert {verdict.value for verdict in Verdict} == {"hold", "promote", "rollback"}
