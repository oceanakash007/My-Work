# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Everything runs offline. The models are deterministic pure functions resolved through an
allow-list, so there is no API key, no network call and no spend anywhere in the test suite
or the gate.

## The loop

```bash
ruff check . && ruff format --check .
mypy                        # --strict, on src, tests and scripts
pytest -q                   # 94 tests
mg eval --env test          # the gate: 33 golden cases, six metrics
scripts/demo.sh             # the argument, executed
```

`ruff` and `mypy` are pinned to exact versions in `pyproject.toml`, and `.pre-commit-config.yaml`
pins the same ones. A formatter release nobody chose can otherwise turn an untouched branch
red, and a hook that disagrees with CI is worse than no hook.

`pytest -m "not slow"` skips the subprocess, wheel-build and many-deployment tests when you
are iterating. CI runs all of them.

## What this repository is arguing, and how not to weaken it

The claim is narrow and measurable: **a promotion rule without a notion of evidence acts on
noise, and the fix costs traffic rather than correctness.** Everything here exists to keep
that claim testable. Two consequences for contributors:

**Do not lower a floor to make a test pass.** `min_sample`, `min_events`, the sequential
boundary and the event floor are the claim. A change that promotes sooner by relaxing one of
them is the naive rule again, wearing better vocabulary. If a floor is genuinely wrong,
change it in `configs/` with a comment saying what it costs, and expect the golden set to
disagree with you — that is the golden set working.

**Do not let the gate measure a reimplementation.** This happened twice while the repository
was being written, and both times the gate passed a broken system:

* the shadow-isolation cases timed the *served model* rather than the caller's whole call,
  which an inline (non-isolated) shadow passes happily;
* a sibling repository's gate scored `explain()` — a second implementation of the selection
  rule — rather than the rule itself.

A pass must run the same code path production runs. Every entry point constructs
`GatewayService` and nothing else, for this reason.

## Adding a golden case

The golden set is `src/mgate/eval/golden/golden_set.yaml`, grouped by the pass that scores
it. The rule for a new case:

**The expected verdict must follow from the scenario's definition, not from a recorded run.**
"I ran it and it said rollback" is a snapshot, and a snapshot passes forever including after
the rule breaks. `a_candidate_just_beyond_the_margin_is_not_promoted` is a good case because
the margin is 2% and the candidate is 3% worse: the right answer is derivable from those two
numbers.

```yaml
scenarios:
  - id: a_candidate_just_beyond_the_margin_is_not_promoted
    baseline_error_rate: 0.05
    candidate_error_rate: 0.078     # 2.8 points worse, and the margin is 2
    expect: rollback|hold           # see below
    per_look: 60
    looks: 40
    reason: >
      Say here why that expectation follows from those numbers. The `reason` is not
      decoration: a case whose expectation cannot be justified in prose is a case that
      was copied from a run.
```

Some notes learned the hard way:

* `expect` accepts `rollback|hold` because a case pinned to a single verdict can be a coin
  flip. If a scenario's right answer genuinely depends on which side of a boundary the noise
  lands, say so in the expectation rather than making the suite flaky and then quarantining
  it.
* A/A cases must declare what they exercise (`exercises: comparison` or `guardrail`) and the
  harness **enforces** it. An A/A case that never reaches the statistical comparison is a
  case that looks like coverage and is not — this was a real defect: the A/A traffic was too
  low to reach the sample gate, so a whole section of the gate was measuring the guardrail
  twice.
* Rate metrics aggregate by **worst case**, not by mean. One case at 16.7% behind three at
  0% averages to 4% and passes, which is how a broken case hides.
* A metric with no cases behind it fails the gate. Deleting the last case that exercises a
  threshold otherwise reads as a passing metric.

After a change: `mg eval --env test --write-baseline`, and commit `eval_baseline.json` in the
same commit. It holds the previous scores, the regression check compares against it, and a
diff on it in review is the point.

## Adding a model implementation

Two steps, and the separation is deliberate:

1. `@predictor("name")` in `src/mgate/predictors.py` — a **code** change, reviewed.
2. An entry in `registry/models.yaml` — a **configuration** change.

The registry resolves `implementation` through the allow-list built by that decorator. An
`importlib.import_module(...)` there would turn a registry write into arbitrary code
execution in the serving process, which is a much larger change than it looks.

A predictor must be a deterministic pure function of `(features, params)`. The fixtures rely
on this: `fraud:v3-flaky` fails a quarter of requests *by hash of the request key*, not
randomly, because a randomly failing fixture makes the test protecting a safety mechanism
flaky, and a flaky test protecting a safety mechanism gets deleted.

## Writing tests that find things

`tests/unit/test_ablations.py` is the pattern worth copying: break exactly one property,
assert the gate fails **and names the right metric**.

```python
def test_removing_the_sequential_correction_is_caught(...):
    # boundary() returns the nominal alpha at every look
    ...
    assert not result.passed
    assert "false_rollback_rate" in off_threshold(result)   # the right metric, not just a failure
```

A gate that fails for the wrong reason is a gate that will pass for the wrong reason later.
Most of the defects listed in `CHANGELOG.md` were found by writing one of these, not by
reading the code.

Numbers with statistical claims are validated against the thing they claim to control, not
against a table: the Pocock boundary is checked by simulating identical arms and measuring
the false-positive rate.

## Style

* Full type hints; `mypy --strict` covers `src`, `tests` and `scripts`.
* Comments explain **why**, especially where the obvious implementation is wrong. A comment
  restating the code is noise; a comment saying "this was a class attribute and every gateway
  in the process shared one limit" is the only record of a defect that cost an afternoon.
* No `# type: ignore` without the specific error code and a reason.
* Prefer a named constant over a literal in a comparison, and put the explanation on the
  constant.

## Pull requests

* One argument per pull request.
* The gate green, and `eval_baseline.json` updated if the scores moved (with a sentence in
  the description saying why they moved).
* If you changed a number in `configs/`, say what it costs. `mg boundary` prints the cost in
  requests.
* `CHANGELOG.md` updated under *Unreleased*.

Commit messages: imperative mood, and the body says what was wrong rather than what was
typed. "Fix guardrail" is unhelpful; "guardrail fired on 3 errors in 20 requests, which a
true 5% rate produces one time in thirteen; use the Wilson lower bound" is the sentence
somebody will want in two years.
