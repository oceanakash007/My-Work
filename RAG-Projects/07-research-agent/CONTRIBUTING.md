# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## The loop

```bash
ruff check . && ruff format --check .
mypy                       # strict, over src and tests
pytest -q                  # unit + integration
ra eval --env test         # the golden set, as a gate
```

`pre-commit` runs the same commands, so a green commit means a green build.

## What a change has to come with

**A test that fails without it.** Not a test that exercises the new code — one
that fails on `main` and passes here.

**A reason, in the code.** Comments in this repository say *why*, and where a
threshold or a rule was arrived at by measurement, the measurement is written
down: "requiring two shared context words was the difference between a conflict
detector that found the seeded disagreement and one that also reported four
conflicts between metrics that were never in competition." A comment that
restates the code is worse than none.

**The eval, still passing.** `ra eval --env test` is a release gate, not a
report card.

## Changing the research library

`data/library/` is fixture evidence and it is load-bearing: the golden set
asserts that it contains a real conflict, a real corroboration and real gaps
(see the header of `src/researchagent/eval/golden/golden_set.yaml`).
`tests/unit/test_settings_and_sources.py` checks those specific sentences are
still present, so a well-meaning edit that smooths out the disagreement fails
the build rather than making the eval pass vacuously.

Adding a source: drop a markdown file with YAML frontmatter into
`data/library/`. Adding one that *changes* an existing finding: update the
golden set in the same commit and say why in `CHANGELOG.md`.

## Changing a threshold

Thresholds here have been tuned against the golden set, and tuning one to fix a
single example usually breaks two others. The procedure:

1. Record the current metrics: `ra eval --env test --json > before.json`.
2. Make the change and re-run.
3. Compare every metric, not the one you were aiming at.
4. If it is a net loss, **do not commit it and do not delete the example**.
   Mark the example `known_gap:` with what you tried and why you rejected it,
   and add the same to `CHANGELOG.md`. A gap that is written down stays visible;
   an example that is deleted does not.

## Adding a golden example

Every example must be *falsifiable by a plausible bug*. An example that passes
whatever the system does is a line of YAML that costs CI time and buys nothing.
Prefer examples that assert a specific source, conflict, corroboration or gap
over ones that only assert "a report was produced".

## Style

- Python 3.11+, full type hints, `pydantic` v2 models for anything crossing a
  boundary.
- `ruff` settings live in `pyproject.toml`; lint exceptions are configured there
  with a reason, not scattered as `noqa` comments.
- Tests are named as sentences: `test_a_wrong_repository_root_fails_loudly…`.
  The name is the specification.
- No network in the test suite. Anything that needs a provider is marked
  `@pytest.mark.live` and is not run in CI.

## Security

Never commit a credential; `.env` is gitignored and CI greps for
credential-shaped strings. Report vulnerabilities privately rather than in an
issue.
