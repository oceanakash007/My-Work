"""Evaluation: golden set, judges and the promotion gate."""

from kgrag.eval.harness import (
    EvalReport,
    GoldenExample,
    check_thresholds,
    compare_to_baseline,
    load_baseline,
    load_golden,
    run_eval,
    write_baseline,
)

__all__ = [
    "EvalReport",
    "GoldenExample",
    "check_thresholds",
    "compare_to_baseline",
    "load_baseline",
    "load_golden",
    "run_eval",
    "write_baseline",
]
