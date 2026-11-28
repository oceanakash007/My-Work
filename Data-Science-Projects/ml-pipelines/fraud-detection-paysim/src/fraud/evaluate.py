"""Metrics for a rare-event, cost-asymmetric problem."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def bootstrap_ci(y, p, metric, n_boot: int, seed: int) -> tuple[float, float]:
    """95% percentile bootstrap interval for ``metric`` over test rows."""
    rng = np.random.default_rng(seed)
    n, vals = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def recall_at_budget(y, p, budget: float) -> dict:
    """Precision and recall when only the top ``budget`` share of rows is reviewed."""
    k = max(int(round(len(y) * budget)), 1)
    top = np.argsort(-p, kind="stable")[:k]
    tp = int(y[top].sum())
    return {"alerts": k, "precision": tp / k, "recall": tp / max(int(y.sum()), 1)}


def cost_curve(y, p, amount, fp_cost: float):
    """Total cost of alerting on the k highest scores, for every k.

    cost = (amount of every missed fraud) + fp_cost * (legitimate rows alerted).
    Returns (thresholds, costs); entry 0 is "alert on nothing".
    """
    order = np.argsort(-p, kind="stable")
    y_s, a_s, p_s = y[order], amount[order], p[order]
    caught = np.concatenate([[0.0], np.cumsum(a_s * y_s)])
    fps = np.concatenate([[0.0], np.cumsum(1 - y_s)])
    costs = (a_s * y_s).sum() - caught + fp_cost * fps
    thresholds = np.concatenate([[np.inf], p_s])
    # Tied scores cannot be separated by a threshold: keep the last of each tie.
    last = np.concatenate([[True], p_s[1:] != p_s[:-1], [True]])[1:]
    keep = np.concatenate([[True], last])
    return thresholds[keep], costs[keep]


def pick_threshold(y, p, amount, fp_cost: float) -> float:
    thresholds, costs = cost_curve(y, p, amount, fp_cost)
    return float(thresholds[int(np.argmin(costs))])


def cost_at(y, p, amount, fp_cost: float, threshold: float) -> dict:
    alert = p >= threshold
    missed = float((amount * y * ~alert).sum())
    fp = int((alert & (y == 0)).sum())
    tp = int((alert & (y == 1)).sum())
    return {
        "threshold": threshold, "alerts": int(alert.sum()), "true_positives": tp,
        "false_positives": fp, "missed_fraud_amount": missed,
        "total_cost": missed + fp_cost * fp,
        "precision": tp / max(int(alert.sum()), 1), "recall": tp / max(int(y.sum()), 1),
    }


def summarize(y, p, n_boot: int, seed: int, budget: float) -> dict:
    lo, hi = bootstrap_ci(y, p, average_precision_score, n_boot, seed)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "pr_auc_ci95": [lo, hi],
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "at_alert_budget": recall_at_budget(y, p, budget),
    }
