# Contributing

## Getting set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
scripts/demo.sh          # confirm it works end to end before changing anything
```

Everything runs offline. If a change makes a test need a network call or an API
key, that is the change to reconsider — the reason this repository's quality
gate can block a pull request at all is that it costs nothing to run.

## Before you push

```bash
ruff check . && ruff format --check .
mypy
pytest -q
mr eval --env test
```

CI runs exactly these, plus a dependency audit, a Docker build, and an assertion
that `prod` still refuses development settings.

## The rules that are not negotiable

**Every heuristic gets a comment saying how its number was arrived at.** This
codebase is mostly thresholds — `max_band_occupancy = 0.12`, `fill ratio > 0.6`,
`min_overlap = 0.45`. A number with no explanation cannot be changed safely by
anyone, including the person who wrote it. Say what happens on each side of it.

**A reader that cannot read something says so.** No low-confidence guesses
dressed as values. The failure mode this repository is most afraid of is
invented numbers carrying a citation, and every refusal path in
`vision/chart.py` exists because of it.

**Degradation is recorded.** If you add a call that can fail and be worked
around, record a `Degradation` and let it reach the response. A silent fallback
is a system that lies about how well it is working.

**Markers are handed to the generator, never invented by it.** If you add an
evidence type, give it a citation marker in `models.py` and make sure
`CITATION` matches it. A marker that does not resolve fails
`judge_citation_integrity`, and it should.

## Adding a golden example

This is the part that is easy to get wrong in a way that quietly disables the
gate.

For a `text`, `table`, `figure` or `abstain` example: add it to
`src/multirag/eval/golden/golden_set.yaml` with `expect`, `expect_modality`,
and a `notes` line saying what it is for.

For an **`image_only`** example — the ones the whole system is judged on —
there is one more obligation. The expected answer must appear **nowhere in any
text block of the corpus**, and "nowhere" is stricter than it sounds:

* Not in prose. Obvious.
* Not in a caption — captions are text, and a caption that lists the answer
  makes the question answerable without ever looking at the image.
* **Not as a row label in a table.** This is the one that has actually bitten.
  Linearising a table emits every label it contains, so an answer that merely
  recites the table's rows contains the expected string without having chosen
  anything. A substring check cannot tell "Weather is the largest" from a list
  that happens to mention Weather. A leak is a leak at the level of the
  *label*, not the value.

Then prove it:

```bash
pytest tests/unit/test_eval.py -q
```

`test_image_only_questions_really_are_image_only` removes every figure from the
index and re-asks each `image_only` question. If yours still gets answered, the
corpus leaks it and the example is measuring nothing. Fix the **corpus**, not
the test — that is what `scripts/make_corpus.py`'s comment about the outage
table records.

## Changing the corpus

The sample PDFs in `data/corpus/` are committed but *generated*. Change
`scripts/make_corpus.py`, regenerate, and commit both:

```bash
python scripts/make_corpus.py
rm -rf var/                # the cache is keyed to the old PDFs
pytest -q && mr eval --env test
```

CI regenerates them too, so a PDF edited by hand will drift from its source and
be caught.

Before adding a fact to the corpus, ask whether it makes an `image_only`
question answerable from text. The ablation test will tell you, but knowing why
before you run it is faster.

## Changing a threshold

1. Change it.
2. Run `mr eval --env test`.
3. If one example is fixed and two break, **do not keep tuning**. Revert, and
   record a `known_gap` in the golden set with what you tried and why you
   rejected it. A threshold tuned until the suite is green is a threshold
   overfitted to 32 examples.
4. If it is a genuine improvement, re-baseline in its own commit:
   `mr eval --env test --write-baseline`.

## Adding a vision or embedding provider

Implement the `VisionModel` or embedder protocol, register it in `build_vision`
/ `build_joint_embedder`, and keep the import inside the function — optional
extras must not become import-time requirements. Raise `VisionUnavailable` for
anything transient; `FallbackVision` handles the rest, in one place, so no new
call site has to remember to.

## Style

* Comments say *why*, never *what*. The code says what.
* `from __future__ import annotations` at the top of every module.
* Full type hints. `mypy --strict` has no exemptions in `src/`.
* Ruff ignores are documented in `pyproject.toml` with a reason. A new one needs
  one too.
* Prefer a named setting in `settings.py` over a constant when an operator might
  reasonably want to change it; prefer a commented literal when they would not.

## Pull requests

Say what changed, what you measured, and what you decided not to do. The eval
numbers before and after belong in the description — that is the evidence, and
it is cheap to produce.
