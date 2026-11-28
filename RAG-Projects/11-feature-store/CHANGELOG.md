# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] — 2026-09-26

First release. A feature store whose central claim is that a training set cannot
contain information that was not knowable at the label's timestamp.

### Added

**The point-in-time join**

- Three conditions on every read — the event had happened, we could have known it,
  it had not expired — expressed as three conditions in one reviewable function
  rather than folded into a clever single-pass query.
- A restatement-aware tie-break on `(event_time, created_time)`: a corrected value
  is visible after the correction arrived and not before, so a training set built
  last March is still reproducible.
- `searchsorted` over per-entity slices sorted once: O(n log n) to sort, O(log n)
  per lookup, no Python loop over feature rows.
- A leakage audit over the join's **output**, written independently of the query and
  sharing no code with it, raising rather than warning.
- A refusal, not a tie-break, for two rows that agree on the entity and both
  timestamps while disagreeing on a value.
- Every timestamp UTC and tz-aware, with a naive one refused at the boundary.

**Three kinds of missing**

- `absent`, `expired` and `unknowable` counted and published separately, with the
  precedence rule between the last two written down where it is implemented.
- Defaults optional and off by default, because a default converts "we have never
  seen this entity" into "this entity has zero of everything".

**The registry**

- Views, features, types, TTLs, freshness SLAs and owners as reviewable YAML, not
  decorators — so the registry can be diffed, and read by a process that has not
  imported the transformation code.
- Versioning by definition hash over everything that changes the *meaning* of the
  columns, and nothing that changes only their prose.
- Refusals for the definitions that produce a silently wrong answer: an unknown
  entity, one feature name claimed by two views for one entity, a timestamp column
  declared as a feature, an unreadable duration.

**Online serving**

- Materialisation as the *same* point-in-time query at `now`, so the two paths
  cannot drift.
- A refusal to move a value backwards, making a late backfill safe, with the skipped
  count reported; `clear_view` as the explicit escape hatch for reconstructing an
  earlier instant.
- Freshness per view, measured from `event_time` rather than from the write.
- A staleness policy that serves with a flag or withholds, and says which; a
  recorded fallback to the offline path; retries and a circuit breaker.
- PII-derived features withheld without the scope, and *listed as withheld* rather
  than blanked to zero.

**Evaluation**

- 33 hand-derived golden cases over a synthetic dataset built by a committed script,
  gating point-in-time correctness and leakage with no tolerance.
- A dataset fingerprint, so a moved dataset produces one clear sentence instead of
  thirty-three mysterious failures.
- Ablation tests that break one guarantee at a time and assert the gate fails *and
  names the right metric*.
- `scripts/leakage_demo.py`: the same model trained on both joins, with assertions
  rather than printed numbers, run in CI.

**Operations**

- Layered configuration with a `prod` guard refusing the four settings that make the
  guarantees hollow.
- JWT with the algorithm from configuration, `exp` required, audience and issuer
  verified; per-principal rate limiting, with its per-process scope stated.
- Dockerfile installing the wheel rather than copying the source, so the container
  tests what users get; compose with Prometheus and an OTLP collector.
- CLI covering the registry, lineage, training builds, explanation, materialisation,
  serving, skew, health, status, the gate and a demo.

### Fixed during development

Kept because each one is a mistake worth not repeating.

- **The demonstration proved nothing, twice.** The first version evaluated the
  leaking model on leaking features — the same mistake as the join, repeated at
  evaluation time — and showed it winning everywhere. The second compared a training
  period against a later one, which measures the leak *plus* however much easier
  that period happened to be; the second term turned out to be larger than the first,
  and the headline number moved by a tenth of an AUC point when the dataset's label
  weights were re-tuned. It now scores both models on identical rows and reports what
  the leak actually costs: not much model quality, but 0.078 AUC of *measurement*.
- **The gate was measuring a debugging helper.** With all thirty-three cases passing,
  removing the restatement tie-break from the join changed nothing: the
  point-in-time cases were answered by `explain()`, which had reimplemented the
  selection rule for display. `explain()` now takes its value from the join and keeps
  only the candidate listing, and the ablation fails as it always should have. Found
  by writing the ablations, not by reading the code.
- **The join was not deterministic under row reordering.** Two rows identical in both
  timestamps were separated only by their position in the file, so a compaction job
  that rewrote a partition would silently change a training set. The fix is not a
  cleverer tie-break — any rule would be invented rather than read from the data — but
  a refusal.
- **`expired` and `unknowable` were the same number in two places.** The join and an
  independently written check disagreed about two rows: one said unknowable, the
  other expired. Neither was wrong; the taxonomy was underspecified. Both are now
  published, with the precedence rule stated where it is implemented.
- **A skew check at an earlier instant reported every key as skewed.** The online
  store refuses to move a value backwards, so re-materialising at 03:00 after a run
  at midday leaves the newer value in place. Correct behaviour, and it made the
  evaluation harness's result depend on the order of its own cases — the worst
  property a gate can have. `clear_view` and an explanatory comment.
- **A refused join crashed the gate instead of failing it.** A traceback was CI's
  only artefact, and the number a reviewer needs — how much leaked — was nowhere.
- **`explain` printed the twelve most *future* rows.** `candidates[-12:]` on a source
  that extends past the as-of instant showed twelve rows all rejected as "had not
  happened yet", none of them the row actually used. It now shows the window around
  the instant, which is where "the value you expected arrives in four hours" lives.
- **`explain` leaked `np.float64(0.0215)` into human output**, and would have raised
  on `--json`.
- **`itertuples` silently renamed every feature column.** `merchant_risk:risk_score`
  is not a valid Python identifier, so attribute lookup by name returned the default
  and materialisation wrote nulls while reporting success.
- **A fifth of all risk scores sat exactly on the clipping floor.** Clipping into
  range is not what a risk score looks like, and it made two merchants in the worked
  example indistinguishable — which is how it was noticed. Squashed through a
  logistic instead.
- **The restatement was unobservable.** With a row every day, the correction to the
  8th can never be the newest knowable row: the 12th and 13th arrive first and
  supersede it. The dataset now gives that merchant an eight-day stall, which is both
  what a stalled job looks like and the only arrangement in which the case can be
  tested.
- **`ruff format --check` and the registry disagreed about durations.**
  `str(timedelta)` renders eight days as "8 days, 0:00:00", which wraps in a table and
  reads nothing like the `8d` in `features.yaml`. A value written one way and
  displayed another is a value people mistype.
- **A module-level `Counter(...)` crashed on a second import.**
  `prometheus_client` raises on a duplicate name, so `importlib.reload` — or the
  ablation tests, which reimport `fstore` to break one property at a time — took the
  process down. A metrics registry does not get to make that trade for its host.
- **`run_eval` was one 136-statement function** with five sections separated by
  comments. That is the shape a gate grows into and the shape nobody reviews; it is
  now five scoring passes over a shared scoreboard.
- **The development signing secret was 21 bytes**, so PyJWT warned on every token in
  every test run — training everyone to ignore a real warning, and setting the
  example that a short HS256 key is acceptable.
- **`serving.get` had grown to fifteen branches** doing three separate things. The
  three policies that matter — fallback, staleness, PII — now live in one method,
  which is where a reader looking for them will go.

[0.1.0]: https://github.com/example/fstore/releases/tag/v0.1.0
