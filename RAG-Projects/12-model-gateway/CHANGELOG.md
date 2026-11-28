# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Nothing yet.

## [0.1.0] — 2026-09-27

First release. A model gateway whose canary decisions are honest about evidence.

### Added

* **Sequential non-inferiority testing** (`decide.py`). A one-sided test against a named
  margin, with the per-look boundary derived from a Pocock-style constant boundary solved
  numerically, and the boundary actually applied recorded on every `Decision`.
* **Guardrails with confidence bounds.** Absolute error-rate and latency limits, compared
  against a fixed threshold rather than against the baseline, firing when the *lower* bound
  on the rate clears the limit.
* **Derived sample sizes.** `required_sample_size` from the margin, alpha and power, sized
  from a Wilson *upper* bound on the baseline rate rather than the point estimate. Plus an
  event floor (`min_events`) per arm.
* **Shadow isolation.** Shadows dispatched to a thread (sync path) or a task (async path),
  never awaited, results discarded, exceptions contained, latency excluded, concurrency
  bounded and over-limit shadows counted. `assert_no_shadow_leak` on every served request.
* **Reproducible routing** (`router.py`). SHA-256 over `salt|key`, `per_request` or `sticky`
  assignment, explainable per request via `mg routing <id>`.
* **In-memory rollback.** `last_known_good` held as a value, so a rollback needs no registry
  read, no file and no network; `RollbackRecord.used_registry` records that it did not.
* **Replay.** Score logged traffic with a candidate before it serves any, and report
  agreement and mean absolute difference.
* **Registry as data, implementations behind an allow-list** (`registry.py`,
  `predictors.py`), with `ModelVersion.fingerprint()` over behaviour-affecting fields only —
  which is what makes an A/A test constructible on purpose.
* **HTTP API** with separated scopes (`predict`, `deploy`, `admin`), JWT with `exp`, audience,
  issuer and algorithm verified, per-subject rate limiting.
* **CLI** (`mg`): `models`, `deployment`, `routing`, `simulate`, `replay`, `status`,
  `balance`, `boundary`, `health`, `eval`, `demo`, `rollback`, `serve`.
* **The quality gate**: 33 golden cases over six metrics (`decision_accuracy`,
  `false_rollback_rate`, `shadow_isolation`, `assignment_balance`, `rollback_integrity`,
  `replay_fidelity`), wired into CI and into `mg eval`.
* **Two demonstrations that are assertions.** `scripts/aa_demo.py` (identical arms: the naive
  rule concludes in 100% of deployments, the corrected rule in 0%) and `scripts/ab_demo.py`
  (the corrected rule still catches a real regression and still promotes a within-margin
  candidate). Both exit non-zero if their claim stops holding.
* **Ablation suite** (`tests/unit/test_ablations.py`): removes one property at a time and
  asserts the gate fails *and names the right metric*.
* Layered YAML configuration (`base` → `<env>` → `MG_*`), with `prod` refusing to start on a
  configuration that makes the decision rule meaningless; Docker, docker-compose,
  pre-commit, GitHub Actions, Prometheus and OpenTelemetry examples.

### Fixed during development

Kept in the record because each one is a mistake the obvious implementation makes, and
several were invisible to a passing gate.

* **Counting A/A promotions as false verdicts penalised the rule for working.** With enough
  traffic on identical arms the confidence interval shrinks inside the margin and promotion
  is the *correct* answer. The metric reported 80–100% and was complaining that the rule
  worked. `false_rollback_rate` now counts rollbacks only.
* **The error guardrail fired on 3 errors in 20 requests** — which a variant with a true 5%
  rate produces about one time in thirteen. That was the whole of an 11.7% false-rollback
  rate against a nominal 5% alpha, arriving through the guardrail rather than the carefully
  corrected test. Now the Wilson *lower* bound must clear the limit: 11.7% → 0.0%.
* **A nearest-rank p99 over twenty samples is the maximum**, so one slow request tripped an
  absolute p99 guardrail. Added `guardrail_min_breaches` and a floor of 1% of requests, and
  counted slow requests explicitly rather than inferring them from the percentile.
* **The sample size was derived from the observed baseline rate.** A run of luck that makes
  the baseline look clean both shrinks the required sample and inflates the apparent
  difference — the errors compound. Now sized from a Wilson upper bound (`conservative_rate`).
* **No event floor**, so the rule reached its most confident conclusions from its least
  informative data: a zero-error baseline shrank the required sample, letting the test run on
  noise. Added `min_events` with its own `INSUFFICIENT_EVENTS` reason, because the remedy
  differs from "wait for more traffic".
* **The eval harness seeded from `hash()`**, which is salted per process, so the gate was not
  deterministic across runs. Replaced with `stable_seed` (SHA-256).
* **The isolation check timed the served model rather than the caller's whole call**, so an
  inline shadow — the exact failure the property exists to prevent — passed. It now times the
  caller's call.
* **The A/A cases never reached the statistical comparison.** Their traffic was below the
  sample gate, so a whole section of the gate was measuring the guardrail twice while looking
  like coverage. Traffic raised, and cases now declare `exercises: comparison|guardrail`,
  which the harness enforces.
* **Rate metrics were averaged across cases**, hiding one case at 16.7% behind three at 0%.
  They now aggregate by worst case.
* **A golden case pinned to `rollback` was a coin flip** at 2.8 points against a 2-point
  margin. `expect` now accepts `rollback|hold` for cases whose right answer is "not
  promoted".
* **`Gateway._threads` was a class attribute**, so every gateway in the process shared one
  shadow-concurrency limit: a harness building a service per case had shadows silently
  dropped by a neighbour's in-flight threads, reported only as a counter nobody reads. Now
  per instance.
* **`deploy_canary` refused to canary a version that was already shadowed**, which is the
  intended progression — shadow, then canary. It now moves the version out of the shadow set,
  and refuses only the two genuinely incoherent cases (canarying the baseline, shadowing a
  version already taking live traffic).
* **`Settings.resolved_path` knew only the checkout layout.** `registry/models.yaml` sits
  beside the source in a checkout and inside the package in the wheel, so the installed CLI
  started with an empty registry — which looks like a configuration mistake at the far end of
  a deployment. Resolution now knows both layouts, checkout first, and
  `tests/integration/test_cli_and_packaging.py` runs the installed `mg` from a foreign
  directory to keep it that way.
* **`scripts/ab_demo.py` gave the "genuinely worse" scenario 600 requests** when the derived
  sample requirement is 1,743 per arm. The statistical test never ran, every rollback came
  from the guardrail, and the demonstration was measuring the guardrail twice while claiming
  to measure the test. Budget raised to 2,100, and the prose corrected: a doubling of the
  error rate costs about 1,650 requests to act on, not "tens".
* **The replay demonstration compared different architectures.** `fraud:v4-drifted` is
  `fraud:v2` shifted by 0.25, but the demo replayed it against traffic logged by the *rules*
  baseline, where clipping at 1.0 produced a coincidental 37% agreement. `mg demo` and the
  integration suite now replay the serving version first and assert 100% agreement before
  drawing any conclusion from a difference.
* Assorted correctness and hygiene: `bucket()` moved from `hash()` to SHA-256 (per-process
  salt breaks stickiness and replay only in production); Prometheus collectors made
  re-import-safe; `Deployment` refuses weights that do not sum to 1.0 rather than normalising
  them (normalising means a typo in one weight silently changes every other share); `Variant`
  refuses a weighted shadow; `promote` drops the old baseline rather than demoting it to a
  canary; `last_known_good` is only updated when the current deployment has no canary; the
  request log is a bounded deque.
