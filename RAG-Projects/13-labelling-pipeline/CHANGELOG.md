# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Nothing yet.

## [0.1.0] — 2026-10-12

First release. An annotation pipeline whose agreement numbers mean something.

### Added

* **Chance-corrected agreement** (`agreement.py`): Krippendorff's alpha for any number of annotators
  with missing data, Cohen's kappa and Scott's pi for the two-annotator case, raw percent agreement
  kept and exercised because the argument is a comparison. Nominal and ordinal distance metrics, with
  the label order declared rather than inferred.
* **A bootstrapped interval** that resamples **items**, and a quality bar applied to its *lower
  bound*. A batch at alpha 0.71 with an interval of [0.52, 0.86] has not demonstrated 0.667.
* **The two paradoxes, reported**: `prevalence_index` separates "the annotators are guessing" from
  "this task is 95% one class", and `bias_index` separates inconsistency (retrain) from a systematic
  different reading (edit the guideline).
* **Adjudication that can refuse** (`adjudicate.py`): `Resolution.UNRESOLVED` as a first-class
  outcome with a `None` label, ties never broken, a configured majority-support threshold, and a
  review queue ordered worst-first.
* **Non-circular annotator scoring** (`quality.py`): leave-one-out gold, corrected for the
  annotator's own label habits, plus honeypots as the one absolute measurement. Suspension requires
  an absolute failure or a conjunction, and `consensus_disputed` protects the annotator who is right
  and alone.
* **Guideline versioning**: every annotation carries the version it was produced against, and
  aggregation refuses to pool versions rather than reporting across them.
* **The store** (`store.py`): an append-only JSONL log, label validation against the schema at the
  boundary, and duplicate-item detection by content rather than by id.
* **HTTP API** with four separated scopes, JWT (`exp`, audience, issuer and algorithm all verified),
  per-subject rate limiting, PII redaction on the way out, and a response model with no field for a
  honeypot answer.
* **CLI** (`lq`): `status`, `agreement`, `batch`, `annotators`, `queue`, `honeypots`, `guidelines`,
  `gold`, `eval`, `demo`, `serve`.
* **The quality gate**: 47 golden cases over six metrics (`coefficient_accuracy`,
  `verdict_accuracy`, `circularity_detection`, `spam_detection`, `false_suspension_rate`,
  `redaction`), every expectation derived from its case's construction.
* **Two demonstrations that are assertions.** `scripts/prevalence_demo.py` (two annotators who are
  not reading the items agree 90% of the time on a lopsided task and score alpha 0.0) and
  `scripts/circularity_demo.py` (a colluding pair scores 1.000 circular and 0.003 honest). Both exit
  non-zero if their claim stops holding, and CI runs them.
* **Ablation suite** (`tests/unit/test_ablations.py`): removes one property at a time and asserts the
  gate fails *and names the right metric*.
* A committed, regenerable corpus (`scripts/make_corpus.py --check`), layered YAML configuration with
  a `prod` guard, Docker, docker-compose, pre-commit, GitHub Actions, Prometheus and OpenTelemetry
  examples.

### Fixed during development

Kept in the record because each one is a mistake the obvious implementation makes, and several were
invisible to a passing test suite.

* **The marginals of the coincidence matrix were weighted.** Applying the `1/(m_u - 1)` pair weight
  to the label counts as well looks symmetric with the observed term and is wrong — the weight
  cancels exactly there. It gave 0.695 on Krippendorff's worked example where the hand-computed value
  is 0.675: small enough to survive review, large enough to move a batch across a 0.667 floor. A test
  now pins both numbers.
* **`bias_index` was defined only for two annotators**, so it read 0.0 on every real corpus — and a
  field that always reads zero is a field nobody looks at. Generalised to the largest
  total-variation distance between one annotator's label distribution and the pooled one, which is
  what makes the "retrain or edit the guideline" diagnosis available at all.
* **An undefined corrected score was returned as 0.0**, and 0.0 reads as "no better than chance". On
  a single-class batch every annotator's coefficient is undefined, so the pipeline suspended all of
  them for agreeing perfectly — on a rare-event task that is the entire workforce. Now the flag
  `no_variance_to_judge`, and a test pins it.
* **`consensus_disputed` could be earned by luck.** The bar for being believed *over* the majority
  was the same as the bar for not being suspended, so a colluder whose item-independent label
  happened to match 8 of 12 honeypot answers was read as the one person in the room who was right.
  Overturning a consensus now needs a clearly strong record (`disputed_honeypot_accuracy` 0.9 over at
  least ten honeypots).
* **Guidelines were keyed by version alone.** Two tasks both having a `v1` meant a single-key dict
  kept whichever loaded last: `lq guidelines` showed the severity guideline's summary against the
  triage annotations, and `Corpus.write` dropped a guideline row from the committed corpus. Now keyed
  by `(task, version)`.
* **The mixed-guideline refusal named the wrong cause.** A log holding two versions failed with "X
  annotated item Y more than once" — true, and a symptom: the same annotator labelled that item under
  each version. An operator reading that goes looking for a duplicate-submission bug that does not
  exist. `assert_one_guideline` now runs before grouping.
* **`--guideline` defaulted to `v1`**, which silently scored one version of a two-version log. It now
  defaults to "whatever the log holds": one version is used, several are refused with both named.
* **Structured logs went to stdout**, so `lq batch --json` emitted a log line in front of the payload
  and `json.loads` failed with "Extra data". Invisible for as long as every manual check piped stderr
  and stdout together. Logs go to stderr; stdout is the answer.
* **An out-of-schema label raised `ValueError`** rather than `StoreError`, so the HTTP layer answered
  500 for a caller's bad label and sent the wrong team to investigate. Now a 400.
* **`/annotators` and `/review` could not be called on a two-version log** and had no way to select a
  version; both now take `guideline`, and omitting it on a mixed log is a 409 that names the versions.
* **A test wrote an annotation into the committed `data/annotations.jsonl`**, which the generator
  verifies byte for byte. Three unrelated tests started failing with 409 an hour later. The service
  fixture now copies the log into `tmp_path`, and `make_corpus.py --check` runs in CI and in a hook.
* **The generated corpus used wall-clock timestamps**, so `--check` failed on every regeneration.
  Timestamps now derive from a fixed epoch.
* **The ordinal metric was demonstrated on the wrong data.** With errors spread uniformly across a
  scale, ordinal and nominal agreement are the same to within noise; the demonstration needs
  *adjacent* confusions, which is also how an ordered scale is actually misread. Both directions are
  now asserted, so "ordinal is higher" cannot quietly become "ordinal is a bonus".
* **Two golden cases were constructed wrongly rather than implemented wrongly**, which is worth
  recording: a 2-annotator-vs-2-colluder population made every annotator's leave-one-out consensus
  half-built by the colluders, and a case pinned to `hold` sat on an inherently knife-edge boundary.
  The first became `colluding_half_the_pool`, which pins the *limit* of the design; the second became
  `a_tiny_batch_is_never_rejected` plus a deterministic unit test for the exact boundary.
* Assorted correctness and hygiene: ties ordered by weight then label so the same corpus produces the
  same dataset in every process; the unit key type narrowed from `Hashable` to `str` (the generality
  was speculative and `Mapping` is invariant in its key, so every call site needed a cast); the
  review queue built from a typed row rather than a dict of `object`, because a cast in a sort key is
  how a queue silently orders by string; Prometheus collectors made re-import-safe; `Corpus.validate`
  checks the guideline against the item's *task*.
