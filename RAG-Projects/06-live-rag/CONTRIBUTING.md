# Contributing

## The checks

```bash
pip install -e ".[dev]" && pre-commit install

ruff check . && ruff format --check .
mypy                       # --strict, configured in pyproject.toml
pytest -q                  # redis-marked tests skip without a server
redis-server --daemonize yes && pytest -q -m redis   # ...so run them too
lr eval                    # the gate; must print GATE PASSED
lr demo --env test         # the story the README tells
```

CI runs exactly these on 3.11 and 3.12, with a real Redis service, plus
`pip-audit` and a docker-compose build that publishes a signed event and queries
for it.

## What a change has to come with

**A change to ranking** must come with a golden example where similarity
ranking and freshness ranking *disagree*, and must not lower `freshness_gain`.
A decay change that nothing measures is a decay change nobody can review.

**A change to ingestion** must keep the two invariants `test_ingest.py` asserts:
an unchanged redelivery costs no embedding, and a document that shrinks leaves
no orphans. Both look fine in production when broken, which is why they are
tested rather than reasoned about.

**A new bus or store implementation** implements the protocol, including the
dead-letter queue and the visibility timeout, and reports **queue depth as
consumer lag** rather than as total stream length.

**A new source connector** follows `docs/OPERATIONS.md` §8, including the two
golden examples: one the new source should answer, and one a similar question a
different source should still answer.

**A fix for a stale answer** starts with a golden example carrying the stale
text in `must_not_contain`, added *before* the fix.

**Any quality change** ends with `lr eval --update-baseline` and the new
`eval_baseline.json` committed alongside the code, so a reviewer sees the number
move next to the change that moved it.

## House style

* **Comments say why, not what.** Nearly every non-obvious constant here has a
  comment naming the failure that produced it. Keep that up: the next person's
  first question is "why is the half-life 6 hours", and the commit message is
  not where they will look.
* **Time is not metadata.** Anything that touches `published_at`,
  `ingested_at` or `observed_at` should say which one it means and why. They are
  three different questions and conflating any two produces a system that looks
  healthy while serving yesterday's answers.
* **Relative ages in fixtures, never absolute dates.** A freshness test pinned
  to a date stops testing anything the day after it is written.
* **Test the test.** `tests/unit/test_eval.py` runs every judge against a
  deliberately wrong answer, and asserts the golden set contains cases where
  freshness and similarity disagree — without those, the headline metric reads
  0/0 and the gate passes on a system that ignores time.
* **Do not tune to a metric.** If a change fixes one example and breaks two,
  record it as a known gap with what you tried and why you rejected it
  (`docs/OPERATIONS.md` §11). An unexplained `known_gap` is an excuse.
* **Offline first.** The bus, the store, the embedder, the generator and every
  judge have offline implementations, because the quickstart, the tests and the
  CI gate all have to run with no key and no broker.

## Reporting a security issue

Do not open a public issue. The boundaries worth reporting against are the
webhook's HMAC verification and replay window (`ingest/sources/webhook.py`), the
JWT verification (`api/auth.py`), and the injection screens (`service.py`).
