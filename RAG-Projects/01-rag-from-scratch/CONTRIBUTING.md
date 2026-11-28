# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Everything runs offline by default. You do not need an API key to develop,
test, or run the evaluation.

## Before opening a pull request

```bash
ruff check --fix src tests
ruff format src tests
mypy
pytest -q
rag ingest data && rag eval     # the quality gate
```

## What review looks for

- **A bug fix includes a test that fails without the fix.** No exceptions.
- **A change to retrieval or generation includes the eval report delta.** Paste
  the before/after numbers in the PR description. "It seems better" is not a
  measurement, and the whole point of the eval harness is that you do not have
  to argue from intuition.
- **New magic numbers are explained.** Every threshold in this codebase has a
  comment saying what moving it does in both directions. Add yours.
- **Docstrings explain *why*, not *what*.** The code already says what it does.
  The valuable thing to write down is the alternative you rejected and the
  reason -- that is the part nobody can reconstruct later.

## Adding a golden example

Golden examples live in `src/ragscratch/eval/golden/golden_set.yaml`. Every
`expected_answer` must be verifiable against the cited source file; a golden set
that is itself wrong is worse than no golden set. Tag negatives with
`must_abstain: true` and keep at least a few of them — a set with no negatives
rewards a system that answers everything confidently.

## Conventions

- Python 3.11+, full type hints, `mypy --strict` clean.
- Pydantic v2 for anything crossing a module boundary.
- No orchestration frameworks. That constraint is the point of this repo, not
  an oversight: if a change would be easier with LangChain, that is a signal the
  mechanism is worth writing out, not importing.
