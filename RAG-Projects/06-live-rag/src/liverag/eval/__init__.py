"""Evaluation: the golden corpus, the time-aware judges, and the CI gate."""

from liverag.eval.harness import (
    GoldenExample,
    Report,
    load_baseline,
    load_golden,
    run,
    write_baseline,
)

__all__ = ["GoldenExample", "Report", "load_baseline", "load_golden", "run", "write_baseline"]
