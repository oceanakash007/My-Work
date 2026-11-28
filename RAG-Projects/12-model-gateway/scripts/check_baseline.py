#!/usr/bin/env python3
"""Is `eval_baseline.json` the baseline for the golden set that is actually committed?

The baseline holds the previous run's scores and the gate compares against it, so a golden
set edited without re-running the gate leaves a regression check that is silently comparing
today's metrics against yesterday's different set of cases. That failure is invisible: the
gate still passes, and it passes because the comparison has stopped meaning anything.

Run by the pre-commit hook whenever either file changes.

    python scripts/check_baseline.py

Exit 0 if the case counts agree, 1 with an explanation otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "eval_baseline.json"
GOLDEN = REPO / "src" / "mgate" / "eval" / "golden" / "golden_set.yaml"


def main() -> int:
    if not BASELINE.exists():
        print(f"{BASELINE.name} is missing: run `mg eval --env test --write-baseline`", file=sys.stderr)
        return 1
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    golden = yaml.safe_load(GOLDEN.read_text(encoding="utf-8")) or {}
    cases = sum(len(section) for section in golden.values() if isinstance(section, list))
    recorded = int(baseline.get("cases", -1))
    if recorded != cases:
        print(
            f"{BASELINE.name} records {recorded} cases and the golden set has {cases}. "
            "Run `mg eval --env test --write-baseline` and commit the result in the same commit, "
            "so the diff on the scores is visible in review.",
            file=sys.stderr,
        )
        return 1
    print(f"baseline matches the golden set: {cases} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
