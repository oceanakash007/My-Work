# Contributing

## The checks

```bash
pip install -e ".[dev]" && pre-commit install

ruff check . && ruff format --check .
mypy                      # --strict, configured in pyproject.toml
pytest -q
ar eval                   # the gate; must print GATE PASSED
python scripts/record_examples.py && git diff --exit-code -- examples/
```

CI runs exactly these on 3.11 and 3.12, plus `pip-audit` and a Docker build
that boots the image and asks it a question.

## What a change has to come with

**A change to the graph** (a new state, a new edge) must update `TRANSITIONS`
in the same commit. `test_graph.py` asserts that the implementation takes no
undeclared edge and that every state can still reach `FINISH`, so an
undocumented path fails the suite rather than appearing quietly.

**A change that adds a cycle** must add a counter to `Budget` and a test in
`test_termination.py` that drives it with an *adversarial* component — a
grader that never accepts, a tool that always returns something new — not a
typical one. Termination is the claim this repository makes; it is proved
against the worst case or not at all.

**A new tool** follows `docs/OPERATIONS.md` §4, including the two golden
examples: one where it should be called and one where a similar-sounding
question should not call it.

**A fix for a wrong answer** starts with a golden example carrying the specific
wrong answer in `must_not_contain`, added *before* the fix. That is how you
learn whether the fix works, and how you learn later if the bug returns.

**A quality change** ends with `ar eval --update-baseline` and the new
`eval_baseline.json` committed alongside the code, so a reviewer sees the
number move next to the change that moved it.

## House style

* **Comments say why, not what.** Nearly every non-obvious constant in this
  repository has a comment naming the failure that produced it. Keep that up:
  the next person's first question is "why is this 0.5", and the commit
  message is not where they will look.
* **A test asserts a behaviour, not an implementation.** Name it after the
  behaviour — `test_a_rewrite_improves_a_previously_poor_retrieval`, not
  `test_rewrite_2`.
* **Test the test.** A suite that passes against a do-nothing implementation is
  a green tick over an unmeasured system. `tests/unit/test_eval.py` runs every
  judge against a deliberately broken answer for this reason.
* **Do not tune to a metric.** If a threshold change fixes one example and
  breaks two, record it as a known gap with what you tried and why you rejected
  it (`docs/OPERATIONS.md` §6). An unexplained `known_gap` is an excuse.
* **Offline first.** Every model-backed component has a deterministic fallback,
  because the quickstart, the tests and the CI gate all have to run with no key.

## Reporting a security issue

Do not open a public issue. The sandboxes worth reporting against are the
calculator's AST walker (`tools/calculator.py`), the SQL validator and
read-only connection (`tools/sql.py`), the injection screens (`service.py`,
`tools/web.py`) and the JWT verification (`api/auth.py`).
