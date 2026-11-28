# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
./scripts/seed.sh
```

Everything runs offline. You do not need an API key, Milvus, or Elasticsearch to
develop, test, or run the evaluation.

## Before opening a pull request

```bash
ruff check --fix src tests && ruff format src tests
mypy
pytest -q
ragctl conformance          # the ACL contract
ragctl eval                 # quality + isolation + baseline comparison
```

## What review looks for

- **A bug fix includes a test that fails without the fix.** No exceptions.
- **A change to retrieval, caching or generation includes the eval delta.**
  Paste the before/after numbers. `isolation_rate` must be 1.000 in both.
- **A new vector-store backend must pass `run_conformance` before it is
  merged**, and the PR must say which backend feature provides the pre-filter.
  A backend that cannot express the filter natively must not hold multi-tenant
  data — say so in the PR rather than shipping a post-filter.
- **Every new cache key, every new code path that skips retrieval, and every
  new response field gets an isolation test.** Those are where leaks live; the
  vector store is the part that is already covered.
- **New thresholds are explained in both directions.** Every constant in this
  codebase has a comment saying what raising and lowering it does.

## The one rule that is not negotiable

`isolation_rate` has no tolerance band. A change that drops it from 1.000 does
not get merged with a note to fix it later, and the promotion gate is not
overridden to ship it. If you believe a golden example is wrong, change the
example in its own PR with the reasoning, and let review decide.
