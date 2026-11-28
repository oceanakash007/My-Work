# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before opening a pull request

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest
kg build && kg eval && kg eval-resolution
```

All five are CI gates. The last two fail the build on a quality regression, not
just on a crash.

### Before a release, additionally

```bash
cd /tmp && rm -rf check && mkdir check && cp -r <repo> check/repo
python -m venv check/venv && check/venv/bin/pip install ./check/repo
cd check/repo && ../venv/bin/kg build && ../venv/bin/kg query "Who supplies Helion Dynamics?"
```

A **non-editable** install, deliberately. `pip install -e` puts the package in
`src/kgrag/`, where walking two directories up reaches the repo root; a normal
install puts it in `site-packages/kgrag/`, where it does not. That difference
shipped a broken Docker image once already — the image does a non-editable
install, so `kg build` failed at first run with a corpus path inside the
virtualenv. `test_the_repo_root_is_found_by_marker_not_by_parent_count` guards
it now, but the clean install is what found it.

## Two rules specific to this repository

### 1. A test must be able to fail

Several tests here exist only to test other tests, because this project has
twice shipped a suite that certified something broken:

- `test_the_conformance_suite_has_teeth` — a backend that stores nothing must
  fail **every** conformance check. When first written, four of nine passed
  vacuously (an empty list is trivially sorted, an empty result trivially
  respects a budget).
- `test_the_connectivity_check_itself_detects_a_disconnected_community` — the
  entire Leiden guarantee rests on one function; it is shown to fail on a
  genuinely disconnected partition.
- `test_the_label_set_contains_enough_hard_pairs` and
  `test_the_golden_set_is_large_and_mixed` — an easy dataset makes anything
  look good.

If you add a guarantee, add the test that proves the check for it can fail.

### 2. Do not tune to a metric

Every threshold in `configs/` and `settings.py` is set from measured behaviour
with a stated margin, and several carry a comment saying what must be checked
before changing them.

The worked example, because it nearly happened: measured on one-hop questions
alone, `hops=1` scores **better** context precision than `hops=2` with
identical recall. Taking that at face value would have removed multi-hop
traversal — the only thing the graph does that a retriever cannot. The fix was
to the golden set (four multi-hop questions, one of which `hops=1` fails
outright), not to the system.

So: if a metric tells you to remove a capability, suspect the metric. Add the
example that makes the metric see what the capability is for.

## Adding to the labelled datasets

**`data/labels/merge_decisions.yaml`** — entity-resolution pairs. Mark
`difficulty: hard` honestly; the hard slice is the number that matters. A hard
pair is either a true merge with *low* string similarity (an acronym, a
surname, a dropped diacritic) or a false merge with *high* similarity (a shared
first word, a one-digit difference). Both kinds are needed.

**`src/kgrag/eval/golden/golden_set.yaml`** — questions. Give every one an
expected `mode`; routing is a first-class quality dimension. `expected_docs` is
a stronger signal than `expected_terms`.

**`data/labels/community_truth.yaml`** — the corpus's designed community
structure. If you add documents, update it, and mark a block
`expected_to_split: true` when topic and graph structure genuinely disagree
rather than weakening the cohesion bar until it passes.

## Changing the corpus

`data/corpus/` is synthetic and CC0 and three properties are deliberate:

1. Four thematic blocks with sparse cross-links, so community detection has a
   ground truth.
2. **No survey article** — a "year in review" piece would let one chunk answer
   the corpus-wide questions and make global search look unnecessary.
3. **The joins are never stated** — no document says Northwind depends on
   Calder; it follows from two contracts in two articles.

Changing the corpus changes every asserted number in the tests and the docs.
Re-run everything and update `eval_baseline.json` with
`kg eval --update-baseline`.

## Style

- Type hints everywhere; `mypy --strict` passes.
- Comments explain *why*, especially where a simpler approach was rejected.
  A comment restating the code is noise; a comment recording the failure that
  motivated a guard is the most valuable line in the file.
- British spelling in prose and identifiers (`normalise`, `summarise`).
