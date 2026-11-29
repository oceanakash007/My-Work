# Contributing

## Getting set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
scripts/demo.sh          # confirm it works before changing anything
```

Everything runs offline. No cloud store, no API key, no spend. If a change makes a
test need a network call, that is the change to reconsider — the reason this
repository's gate can block a pull request at all is that it costs nothing to run.

## Before you push

```bash
ruff check . && ruff format --check .
mypy
pytest -q
fsctl eval --env test                      # the gate
python scripts/make_dataset.py --check     # the parquet files match their generator
python scripts/leakage_demo.py             # the demonstration still demonstrates
```

CI runs exactly these, plus `pip-audit`, the auth tests on their own, a check that
`prod` refuses a development configuration, and a container build that computes an
anchored point-in-time value *inside the image*.

## The rules that are not negotiable

**Two timestamps, always.** Every source carries an event time and a creation time.
A source with no creation time is refused rather than assumed to have zero latency,
because the assumption is true for a streaming feature and false for every batch
job, and the failure is silent. `offline.strict_bitemporal: false` is for one source
you have personally checked, with the reason in the commit message.

**Nothing computes the selection rule twice.** There is one function that decides
which row a read resolves to (`_pick`, via `asof_join`). `explain` calls it;
materialisation calls it; serving's offline fallback calls it. This rule is written
down because breaking it cost this repository its most serious bug: `explain` grew
its own copy for display purposes, the evaluation harness read `explain` for its
point-in-time cases, and the gate was measuring a debugging helper. Removing the
restatement tie-break from the real join left all thirty-three cases green.

**Materialisation is the same query as training.** Not a faster equivalent. A
`GROUP BY entity ORDER BY event_time DESC LIMIT 1` publishes a row as soon as it
lands, which is right for *now* and different from what the training join produced
for the same instant — and the only symptom is a model that underperforms its
offline metric.

**Freshness is measured from `event_time`.** Never from the write. A pipeline that
rewrites the same number every night must not look healthy.

**A contradiction is refused, not resolved.** Two rows agreeing on the entity and
both timestamps while disagreeing on a value have no reproducible answer. Say what
disagrees and stop.

**Every expected value in the golden set is derived by hand.** From
`scripts/make_dataset.py`, confirmed with an independently written filter — never
captured from this implementation. A golden set recorded from the code under test
asserts only that the code has not changed.

## Adding a feature to an existing view

1. Add it to the view in `src/fstore/features.yaml`, with a `dtype` and a
   description written for whoever inherits it.
2. Mark `pii_derived: true` if it is computed from personal data, even when the
   value itself looks coarse.
3. Only set a `default` if the absence genuinely *means* that value. A default
   converts "we have never seen this customer" into "this customer has zero
   transactions", and those are different facts.
4. Add at least two golden cases at different instants (see below).
5. Note that the view's version hash changes, so re-materialise before serving.

## Adding a view

`docs/OPERATIONS.md` §1 is the procedure, and §3 and §4 are how to pick the TTL and
the SLA from the pipeline's actual cadence rather than from a round number.

## Adding a golden case

`src/fstore/eval/golden/golden_set.yaml`, in one of five sections:

* **`point_in_time`** — a value at an instant. Gated at **1.0**: this is the claim,
  not a quality score. Add *at least two at different instants*, because one can
  pass by coincidence — a join returning a constant satisfies a single case.
  Restatement cases (with "restat" in the reason) are scored as their own metric.
* **`leakage`** — a whole training build, re-checked against the source. Measured
  from the output on purpose, so switching the audit off cannot hide it.
* **`skew`** — a view and an instant. Prefer instants either side of a restatement:
  a materialisation that published a correction early passes the later check and
  fails the earlier one, and only running both makes the difference visible.
* **`freshness`** — a materialisation instant, a read instant, and the expected
  label. Pair every `fresh` case with a `stale` one for the same view, or an SLA of
  infinity would pass it.
* **`nulls`** — all three rates. A case that asserts only the total null rate cannot
  see a default appearing.

Every case carries a `reason`. A case whose purpose is not written down is a case
that gets deleted the first time it fails.

**If you change `scripts/make_dataset.py`, update `dataset_fingerprint`** and
re-derive every expected value it touches. The fingerprint exists so that a moved
dataset produces one clear sentence instead of thirty-three mysterious failures.

## Adding an ablation

`tests/unit/test_ablations.py` breaks one guarantee at a time and asserts the gate
fails *and names the right metric*. A new guarantee needs a new ablation: a gate
that has never failed is a gate nobody has any reason to trust.

Patch `_pick` rather than editing a copy of the join. The test is then the real
join with one property removed, which is the only version of the experiment worth
running.

## Changing a threshold

`point_in_time_correctness` and `leakage_rate` are gated with no tolerance and are
not open to negotiation — they are the claim, not a quality score. If you think one
should move, the conversation is about whether this repository still means what it
says.

For the others, say in the pull request what you measured and on which cases.

## Style

* Comments say *why*, never *what*. The code says what.
* `from __future__ import annotations` at the top of every module.
* Full type hints. `mypy --strict` has no exemptions in `src/`.
* Every timestamp is UTC and tz-aware. A naive one is refused at the boundary.
* Ruff ignores are documented in `pyproject.toml` with a reason. A new one needs one
  too.
* `ruff` and `mypy` are pinned exactly. CI gates on both, so a release nobody chose
  must not be able to turn an untouched branch red. Bump them deliberately, in their
  own commit.

## Pull requests

Say what changed, what you measured, and what you decided not to do. Paste the gate
output before and after — it is the evidence and it is cheap to produce. If you
touched the join or the materialiser, also paste `fsctl skew` for every view: a
change that silently breaks agreement between the two paths is the one thing the
other metrics can miss.
