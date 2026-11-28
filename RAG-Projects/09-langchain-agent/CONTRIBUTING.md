# Contributing

## Getting set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
scripts/demo.sh          # confirm it works before changing anything
```

Everything runs offline. If a change makes a test need a network call or an API
key, that is the change to reconsider — the reason this repository's gate can
block a pull request is that it costs nothing to run.

## Before you push

```bash
ruff check . && ruff format --check .
mypy
pytest -q
lca eval --env test
```

CI runs exactly these, plus a dependency audit, a Docker build that asks the
container a real question, and an assertion that `prod` still refuses
development settings.

## The rules that are not negotiable

**Control flow lives in edges, not in prompts.** If a new behaviour is "the
agent should try X when Y", it is a conditional edge with a counter, not a
sentence in a prompt. An instruction a model may ignore cannot be tested,
counted, or bounded.

**Every loop is bounded by state, not by the model.** A new loop needs a
counter in `AgentState`, a limit in `AgentSettings`, and a test that drives it
to its limit. An agent that stops only when a model chooses to will not stop on
the one question a week that nothing answers.

**Every node appends to `trail`.** It is the first thing anyone reads when an
answer is surprising, and it is returned with every response.

**Tool arguments are hostile input.** They come from a model, which got them
from a user. The calculator is the worked example: an AST walk over a
whitelist, because `eval(expression)` is remote code execution in one line.

**Nothing new logs to stdout.** Diagnostics go to stderr; results go to stdout.
That is what keeps `lca ask --json | jq` working.

## Adding a golden example

`src/lcagent/eval/golden/golden_set.yaml`. Set `expect`, `expect_sources`, and
— the field that matters — `expect_route`:

| Route | Means |
|---|---|
| `direct` | Retrieve once, generate, done. No correction. |
| `tool` | A tool was called. |
| `corrected` | The query was rewritten, or the answer regenerated. |
| `web` | The corrective branch left the corpus. |
| `refuse` | The graph declined to answer. |

`routing_accuracy` is gated at **1.0**, so a new example must route correctly or
the build fails. That is deliberate: routing is structural and binary, and
averaging it is how a gate comes to tolerate an agent that has stopped
correcting itself.

Add examples on **both** sides of any behaviour you touch. A branch that only
ever fires is as untested as one that never does.

## Recording a gap instead of tuning one

If a change fixes one example and breaks two, stop. Revert, and add the example
with a `known_gap` describing what you tried and why you rejected it. Examples
with a `known_gap` are not scored.

There are two in the set today — `G01` (a ranking weakness on vaguely phrased
questions) and `G02` (a pure paraphrase the offline embedder cannot bridge) —
and both record the fixes that were tried and what they cost. A threshold tuned
until the suite is green is a threshold overfitted to 35 examples.

## Changing a threshold

1. Change it.
2. `lca eval --env test`.
3. If it is a genuine improvement, re-baseline **in its own commit**:
   `lca eval --env test --write-baseline`. A baseline refreshed in the same
   commit as the change it excuses is how a quality gate becomes a formality.

## Adding a node to the graph

1. A method on `Nodes`, taking state and returning a partial update.
2. Wire it in `build_graph`, and add its name to the list in
   `test_the_graph_file_lists_the_nodes_it_compiles`.
3. If it introduces a branch, the routing function goes in `nodes.py` as a free
   function — that is what makes it testable without running the graph — and it
   gets a `lcagent_route` label.
4. Update the Mermaid diagram in `docs/ARCHITECTURE.md`. A test checks that the
   nodes still appear there.

## Upgrading LangChain or LangGraph

Read `docs/OPERATIONS.md` first. The short version: one package at a time, run
`tests/integration/test_smoke_after_upgrade.py` before anything else, update the
pin, and commit the pin with the code change.

Never loosen a pin to a range to make an install work. The ranges are the
problem these pins exist to prevent.

## Style

* Comments say *why*, never *what*. The code says what.
* `from __future__ import annotations` at the top of every module.
* Full type hints. `mypy --strict` has no exemptions in `src/`.
* Ruff ignores are documented in `pyproject.toml` with a reason. A new one needs
  one too.
* Prefer a named setting in `settings.py` when an operator might reasonably want
  to change it; prefer a commented literal when they would not.

## Pull requests

Say what changed, what you measured, and what you decided not to do. Paste the
eval numbers before and after — that is the evidence, and it is cheap to
produce.
