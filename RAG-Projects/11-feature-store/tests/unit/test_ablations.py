"""Break one property at a time and assert the gate notices.

A gate that has never failed is a gate nobody has any reason to trust. These
tests disable one guarantee each — the `created_time` filter, the restatement
tie-break, the TTL — and assert two things: that the gate fails, and that it fails
on the *right metric*. The second half matters more than the first. A gate that
goes red for the wrong reason sends whoever is on call to the wrong file.

Writing these found the most serious bug in the repository. With all thirty-three
golden cases passing, removing the restatement tie-break changed nothing: the
point-in-time cases were being answered by `explain()`, which had grown its own
copy of the selection rule for display purposes, so the gate was measuring a
debugging helper rather than the join that builds training sets. `explain()` now
takes its value from the join, and ablation 2 below fails as it always should
have.

The ablations patch `_pick`, the one function that decides which row a read
resolves to. Patching it rather than editing a copy of the file keeps the test
honest: it is the real join, with one property removed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from fstore.eval.harness import EvalResult, run_eval
from fstore.offline import asof as asof_module
from fstore.service import FeatureStore
from fstore.settings import build_settings

pytestmark = pytest.mark.slow


def evaluate(tmp_path: Any, *, refuse_leakage: bool = True) -> EvalResult:
    settings = build_settings("test")
    settings.online.sqlite_path = str(tmp_path / "online.sqlite")
    settings.offline.refuse_leakage = refuse_leakage
    store = FeatureStore(settings)
    store.store.clear()
    return run_eval(store)


def off_threshold(result: EvalResult) -> dict[str, float]:
    """Which metrics are on the wrong side of their threshold."""
    out: dict[str, float] = {}
    for name, threshold in result.thresholds.items():
        score = result.metrics.get(name)
        if score is None:
            continue
        lower_is_better = name.endswith("_rate") and name != "null_accounting"
        if (score > threshold) if lower_is_better else (score < threshold):
            out[name] = round(score, 3)
    return out


def test_the_gate_passes_unmodified(tmp_path: Any) -> None:
    """The control. Without it the ablations below prove nothing."""
    result = evaluate(tmp_path)
    assert result.passed, result.render()
    assert result.cases >= 30, "the Global Standards ask for at least thirty golden examples"
    assert not result.failures


def test_ignoring_created_time_fails_the_gate(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 1: the failure this whole repository exists to prevent."""
    original = asof_module._pick

    def blind(entity_slice: Any, as_of: Any, ttl: Any) -> Any:
        if entity_slice is None:
            return -1, "absent"
        events, createds, positions = entity_slice
        epoch = np.full(len(createds), np.datetime64("1970-01-01", "ns"))
        return original((events, epoch, positions), as_of, ttl)

    monkeypatch.setattr(asof_module, "_pick", blind)
    result = evaluate(tmp_path)
    assert not result.passed
    assert "leakage_rate" in off_threshold(result), off_threshold(result)


def test_ignoring_created_time_still_fails_with_the_audit_off(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The audit is a safety net, not the measurement.

    `offline.refuse_leakage` can be switched off — the leakage demonstration needs
    that. If switching it off also silenced the gate's leakage metric, the switch
    would be a way to make a broken build green.
    """
    original = asof_module._pick

    def blind(entity_slice: Any, as_of: Any, ttl: Any) -> Any:
        if entity_slice is None:
            return -1, "absent"
        events, createds, positions = entity_slice
        epoch = np.full(len(createds), np.datetime64("1970-01-01", "ns"))
        return original((events, epoch, positions), as_of, ttl)

    monkeypatch.setattr(asof_module, "_pick", blind)
    result = evaluate(tmp_path, refuse_leakage=False)
    assert not result.passed
    assert result.metrics["leakage_rate"] > 0.0


def test_losing_the_restatement_tie_break_fails_the_gate(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ablation 2: the one that used to pass, and the reason `explain` changed.

    Among rows sharing an event_time, take the *first* rather than the latest
    knowable one. That is a plausible-looking implementation and it silently
    returns superseded values for every restated row.
    """
    original = asof_module._pick

    def first_of_the_group(entity_slice: Any, as_of: Any, ttl: Any) -> Any:
        found, reason = original(entity_slice, as_of, ttl)
        if found >= 0 and reason == "ok":
            events, _, positions = entity_slice
            where = int(np.where(positions == found)[0][0])
            while where > 0 and events[where - 1] == events[where]:
                where -= 1
            return int(positions[where]), reason
        return found, reason

    monkeypatch.setattr(asof_module, "_pick", first_of_the_group)
    result = evaluate(tmp_path)
    assert not result.passed
    off = off_threshold(result)
    assert "restatement_correctness" in off, off
    failed = {failure["case"] for failure in result.failures}
    assert "restatement_after_the_correction" in failed, failed


def test_dropping_the_ttl_fails_the_gate(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ablation 3: serving a dormant customer's year-old aggregate forever."""
    original = asof_module._pick
    monkeypatch.setattr(
        asof_module, "_pick", lambda entity_slice, as_of, _ttl: original(entity_slice, as_of, None)
    )
    result = evaluate(tmp_path)
    assert not result.passed
    assert off_threshold(result), "dropping the TTL must move at least one metric"
    failed = {failure["case"] for failure in result.failures}
    assert "beyond_ttl_is_missing" in failed or "expired_during_the_stall" in failed, failed


def test_the_gate_reports_rather_than_crashes_when_a_join_is_refused(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate that crashes leaves a traceback as CI's only artefact.

    The number a reviewer needs — how much leaked — is then nowhere, and the run
    looks like an infrastructure failure rather than a data one.
    """
    original = asof_module._pick

    def blind(entity_slice: Any, as_of: Any, ttl: Any) -> Any:
        if entity_slice is None:
            return -1, "absent"
        events, createds, positions = entity_slice
        epoch = np.full(len(createds), np.datetime64("1970-01-01", "ns"))
        return original((events, epoch, positions), as_of, ttl)

    monkeypatch.setattr(asof_module, "_pick", blind)
    result = evaluate(tmp_path, refuse_leakage=True)
    assert not result.passed
    assert any("refused" in failure["detail"] for failure in result.failures), result.failures
    assert result.render().endswith("GATE FAILED")
