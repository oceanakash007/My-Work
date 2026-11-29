"""The allow-listed model implementations.

All deterministic and offline: a gateway's tests are about routing and decisions,
and a model that calls a hosted API makes every one of those tests slow, flaky and
dependent on somebody else's uptime.

Each one exists for a reason stated in its docstring. Two of them are deliberately
*bad* in specific ways, because a gateway that has never met a broken model has
never had its guardrails exercised.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from mgate.models import Prediction
from mgate.registry import predictor


def _stable_unit(seed: str) -> float:
    """A deterministic value in [0, 1) from a string.

    Deterministic, rather than `random.random()`, so a request replayed a month
    later produces the same answer. A model whose output depends on process state
    cannot be replayed, and replay is how a candidate is judged before it serves
    anything.
    """
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


@predictor("logistic")
def logistic(features: dict[str, Any], params: dict[str, Any]) -> Prediction:
    """A logistic model over named features. The ordinary case.

    `weights` and `bias` come from the registry entry, so two versions differing
    only in weights are two genuinely different models with the same code path --
    which is what a retrain looks like.
    """
    weights: dict[str, float] = params.get("weights", {})
    bias = float(params.get("bias", 0.0))
    total = bias
    for name, weight in weights.items():
        total += float(weight) * float(features.get(name, 0.0) or 0.0)
    score = 1.0 / (1.0 + math.exp(-total))
    threshold = float(params.get("threshold", 0.5))
    return Prediction(score=round(score, 9), label="yes" if score >= threshold else "no")


@predictor("rules")
def rules(features: dict[str, Any], params: dict[str, Any]) -> Prediction:
    """A threshold rule. The incumbent every ML model replaces.

    Kept because "is the model better than the rule it replaced" is the question a
    gateway is usually asked, and a baseline that is itself a model makes it
    impossible to demonstrate.
    """
    field = str(params.get("field", "amount"))
    threshold = float(params.get("threshold", 100.0))
    value = float(features.get(field, 0.0) or 0.0)
    score = 1.0 if value >= threshold else 0.0
    return Prediction(score=score, label="yes" if score > 0 else "no")


@predictor("flaky")
def flaky(features: dict[str, Any], params: dict[str, Any]) -> Prediction:
    """Fails a fixed fraction of requests, deterministically by request key.

    Deterministic so a guardrail test is reproducible: a model that fails randomly
    makes the test that checks the guardrail flaky, and a flaky test protecting a
    safety mechanism gets deleted.
    """
    rate = float(params.get("error_rate", 0.2))
    key = str(features.get("_request_key", ""))
    if _stable_unit(f"flaky|{key}") < rate:
        raise RuntimeError(f"injected failure (error_rate={rate})")
    return logistic(features, params)


@predictor("slow")
def slow(features: dict[str, Any], params: dict[str, Any]) -> Prediction:
    """Sleeps. For exercising the latency guardrail and the shadow timeout.

    The sleep is real rather than a faked timestamp, because what is being tested is
    that a slow *shadow* does not add to the caller's latency -- and a fake delay
    would pass that test without the property holding.
    """
    time.sleep(float(params.get("delay_ms", 50.0)) / 1000.0)
    return logistic(features, params)


@predictor("drifted")
def drifted(features: dict[str, Any], params: dict[str, Any]) -> Prediction:
    """Correct-looking output, systematically shifted.

    The dangerous kind of bad model: it never errors and it is never slow, so every
    guardrail passes. Only a comparison of *outputs* notices, which is what the
    replay path is for.
    """
    shift = float(params.get("shift", 0.25))
    base = logistic(features, params)
    score = min(1.0, max(0.0, base.score + shift))
    threshold = float(params.get("threshold", 0.5))
    return Prediction(score=round(score, 9), label="yes" if score >= threshold else "no")
