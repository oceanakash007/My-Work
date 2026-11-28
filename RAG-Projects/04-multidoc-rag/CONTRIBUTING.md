# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

No API key is needed for anything below. The default configuration is fully
offline: embedded Qdrant, a hashing embedder, a lexical reranker and an
extractive generator.

## Before opening a pull request

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest
dr eval
```

All five are CI gates. `dr eval` fails the build on a quality regression, not
only on a crash: it checks absolute thresholds *and* no regression against
`eval_baseline.json`.

If a change moves a metric deliberately, update the baseline in the same pull
request with `dr eval --update-baseline` and **say in the description what
moved and why**. A baseline update with no explanation is how a gate stops
being a gate.

### Against a real Qdrant server

The store conformance suite runs against embedded mode by default and against a
server when one is reachable. Both run in CI. Locally:

```bash
docker compose up -d qdrant
DOCRAG_TEST_QDRANT_URL=http://localhost:6333 pytest tests/integration/test_store_conformance.py -v
```

Sixteen tests skip without it. If you change anything in `store/`, run them.

### Before a release, additionally

```bash
cd /tmp && rm -rf check && mkdir check && cp -r <repo> check/repo
python -m venv check/venv && check/venv/bin/pip install ./check/repo
cd check/repo && ../venv/bin/dr ingest && ../venv/bin/dr query "What is the initial term of the Acme Logistics agreement?"
```

A **non-editable** install, deliberately. `pip install -e` puts the package in
`src/docrag/`, where walking two directories up reaches the repository root; a
normal install puts it in `site-packages/docrag/`, where it does not. That
difference shipped a broken Docker image in a sibling project, because the
image does a non-editable install and every relative path then resolved inside
the virtualenv. `_find_repo_root` searches for a marker instead, and
`test_repo_root_is_found_by_marker_not_parent_count` guards it — but the clean
install is what found it.

## Three rules specific to this repository

### 1. A test must be able to fail

Two tests here exist only to test other tests:

- `test_the_suite_would_fail_against_a_do_nothing_deduplicator` — if a
  deduplicator that flags nothing passed the dedup suite, the suite would be
  measuring nothing.
- `test_the_suite_fails_against_a_store_that_ignores_filters` — the metadata
  filter tests must fail when `build_filter` returns `None`.

When you add a mechanism, add the test that fails without it. "All tests pass"
is only information if some arrangement of the code makes them fail.

### 2. Numbers in comments and docs are measurements

Every threshold in this repository carries the measurement that produced it:
the dedup sweep table, the weak-match ratio, the retry policy's failure rate,
the phrase window. If you change a constant, re-run the measurement and update
the number *and* the surrounding sentence. If you add one, measure it first.

The reverse also holds: if a measurement contradicts what a comment claims,
change the comment. Several comments in this repository describe what was tried
and did not work, which is why they are long.

### 3. Do not tune to the eval

The golden set exists to detect regressions, not to be satisfied. If a change
makes one labelled example pass by moving a threshold a few percent, it has
probably made the system worse at everything the golden set does not cover.

There is a worked example in the repository: `cross_document_rate` sits at
0.909 because one example (C07) misses its second document by 0.001 of a
relative band. Moving the band would make the number 1.000 and would be tuning.
It is documented instead — in the README, in the eval harness and here.

## What good looks like in a change

- The **retrieval trace** still accounts for every stage. If you add a stage,
  add its counter to `RetrievalTrace` and to the trace line the CLI prints.
- Every claim still carries a **locator**. If you touch generation, check
  `citation_coverage` and `citation_precision` in `dr eval`, not just
  faithfulness.
- **Duplicates are flagged, never dropped.** A document-scoped query must
  always find that document's own copy of shared boilerplate; there is a test.
- **Ingestion stays idempotent.** Re-running `dr ingest` must report every
  document `unchanged` and write nothing.
- **Queries keep working during a migration.** `test_migration_serves_queries_
  during_backfill_and_after_swap` runs queries on a background thread through
  the whole sequence; keep it passing.

## Adding golden examples

`src/docrag/eval/golden/golden_set.yaml`. Each example needs an `id`, a
`question`, and a `kind` (`single`, `comparative`, `enumeration`, `filtered`,
`abstain`). Prefer:

- `expected_docs` over `expected_terms` — a document id in the retrieved set
  means retrieval reached the source; a term can appear coincidentally.
- `expect_cross_document: true` with the *full* list of documents the answer
  must cite, for anything comparative. That is what makes the cross-document
  rate meaningful.
- A `note` explaining what the example is *for*, especially when it encodes a
  past failure. Several do.

Add abstention examples when you add a capability. Anything that can answer can
answer wrongly.

## Commit and PR hygiene

Conventional commits (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`).
A pull request that changes behaviour should say, in the description:

1. what changed,
2. what measurement supports it,
3. what moved in `dr eval` and whether the baseline was updated.

## Licence

By contributing you agree that your contributions are licensed under the MIT
Licence, as in `LICENSE`.
