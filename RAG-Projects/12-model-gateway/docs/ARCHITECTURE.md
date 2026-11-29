# Architecture

The README argues that the naive promotion rule is wrong and shows the measurements. This
document is the arithmetic behind the replacement, the alternatives that were rejected and
why, and — at the end — the deployments where this design is the wrong one. It assumes you
have read the README.

---

## 1. Shape

```
                  ┌──────────────────────── HTTP (api/app.py) ─┐
                  │  POST /predict   scope: predict            │
                  │  POST /deploy/*  scope: deploy             │
                  │  POST /replay    scope: admin              │
                  └───────────────┬────────────────────────────┘
                                  │
                         GatewayService (service.py)
                                  │
          ┌───────────────────────┼─────────────────────────────┐
          │                       │                             │
      Router                  Gateway                     DecisionEngine
   (router.py)             (gateway.py)                    (decide.py)
   which variant        serve, shadow, observe,       guardrails, sequential
   for this request     rollback, replay              non-inferiority test
          │                       │                             │
          └────────────── Registry (registry.py) ───────────────┘
                     versions + allow-listed predictors
```

Every entry point — the CLI, the HTTP API, the eval harness, the tests — constructs
`GatewayService` and nothing else. That is not tidiness. A harness that assembles its own
router and its own decision engine is a harness that can report a green gate while the
served path is broken, and the failure is invisible precisely because both halves were
written by the same person on the same afternoon.

### The request path, in order

1. `Router.choose` maps the request to a live variant by hashing a key into `[0, 1)`.
2. The chosen predictor runs. Its latency and outcome are recorded as an `Observation`
   attributed to that variant.
3. Shadows are dispatched — in a worker thread on the sync path, as an asyncio task on the
   async path — and **not awaited**.
4. `assert_no_shadow_leak` checks that the reference about to be returned is not a shadow.
5. Every `evaluate_every` requests, `DecisionEngine.decide` runs on the observations so far.
6. A `ROLLBACK` verdict is applied immediately, from memory.

Steps 3 and 4 are the whole of shadow isolation, and step 4 exists because steps 1–3 are
the kind of code that gets refactored by somebody who does not know why the `await` is
missing.

---

## 2. The decision rule, in full

`DecisionEngine.decide` is five gates in a fixed order. The order is load-bearing: each
gate exists because the one after it cannot be trusted before it has passed.

### Gate 1 — guardrails (absolute, no comparison)

Fire at `guardrail_min_sample` requests (20 by default), compare against fixed thresholds,
and always mean rollback.

Against a *fixed* threshold, not against the baseline: a baseline that is also broken must
not license a broken canary. "The new version fails 30% of requests, but so does the old
one" is not a reason to keep serving it.

An absolute threshold is still a statistic, though, and this is where the first real defect
was. Comparing the **observed** rate against the limit fires on three errors in twenty
requests — which a variant with a true 5% rate produces about one time in thirteen. That
single line was the whole of a 12% false-rollback rate against a nominal 5% alpha, arriving
through the guardrail rather than through the test that had been so carefully corrected.
The fix is that the guardrail fires when the **lower** Wilson bound on the rate clears the
limit:

```python
lower, _ = wilson_bounds(candidate.errors, candidate.requests)
if lower > settings.max_error_rate:
    rollback()
```

Still absolute, still fast (a true 25% rate clears a 10% limit inside a few tens of
requests), and no longer confusing noise for a breach. Measured effect: 11.7% → 0.0%.

The latency guardrail has the same problem in a different shape. A nearest-rank p99 over
twenty samples **is the maximum**, so one slow request trips an absolute p99 limit. So a
breach requires both `p99 > max_p99_ms` and at least `max(guardrail_min_breaches,
ceil(0.01 × requests))` individually slow requests — at least the one per cent the p99 is
supposed to represent. `VariantStats.slow_requests` is counted rather than inferred from
the percentile, because inferring it from the percentile is the bug.

### Gate 2 — the event floor

```python
if min(baseline.errors, candidate.errors) < settings.min_events:
    return HOLD, INSUFFICIENT_EVENTS
```

Every number below is a normal approximation to a binomial, and that approximation needs a
handful of events per arm to mean anything. With one error in each arm the test is
arithmetic on noise.

This gate is not fussiness, it is a compounding-error fix. A zero-error baseline makes
`conservative_rate` small, which *shrinks* the required sample, which lets the test run
sooner — so without the floor the rule reaches its most confident conclusions from its
least informative data. `INSUFFICIENT_EVENTS` is a separate reason from
`INSUFFICIENT_SAMPLE` because the remedies differ: more traffic fixes one, and the other
means the thing being measured is too rare to measure this way at all.

### Gate 3 — the sample requirement, derived

```python
required = required_sample_size(
    conservative_rate(baseline.errors, baseline.requests),  # Wilson UPPER bound
    settings.margin,
    settings.alpha,
    settings.power,
)
```

Not a configured "1000 requests". Detecting a two-point degradation from a 1% error rate
needs 605 requests per arm; from a 20% rate it needs 5,128. A constant is wrong in both
directions at once, and it is wrong invisibly.

Sized from an **upper** bound on the baseline rate rather than the point estimate, because
a run of luck that makes the baseline look cleaner than it is does two things at once: it
shrinks the required sample *and* inflates the apparent difference. The two errors compound
in the same direction.

### Gate 4 — non-inferiority, one-sided

```python
z = (candidate_rate - baseline_rate - margin) / sqrt(pooled_variance)
p = 1 - Φ(z)  # small p  ⇒  worse than the margin allows  ⇒  rollback
```

Note the direction. A small p means the candidate **is** worse than the margin allows, so a
small p means rollback and a large p is what permits promotion. That is the opposite of the
usual superiority test, and getting it backwards produces a gateway that promotes exactly
the regressions it was built to catch — while every test of the arithmetic still passes.

Non-inferiority rather than superiority because a canary usually does not need to be
better. It is a refactor, a dependency bump, a retrain with the same architecture. A
superiority test there concludes nothing, so it gets switched off.

The margin is a named, configured quantity and **not zero**. Zero says no regression however
small is acceptable, which means never promoting anything, which means a human promoting by
hand on a Friday. `configs/base.yaml` sets 2% and the golden set contains a case that
*must* promote a within-margin candidate, so the margin cannot quietly drift to zero.

### Gate 5 — promotion needs an interval, not a failed test

Passing gate 4 means "we did not show it is worse". That is not the same claim as "we showed
it is fine", and with a wide interval it is a very different one. So promotion additionally
requires the one-sided upper confidence bound on the difference to sit inside the margin.

```python
floor = 1.0 / candidate.requests**2  # continuity floor
z = normal_quantile(1 - boundary)
upper = difference + z * sqrt(max(variance, floor))
```

The floor is there because a zero-error variant has zero estimated variance, and an interval
of zero width promotes confidently from no evidence.

This asymmetry — cheap to roll back, expensive to promote — is deliberate and is what
`scripts/ab_demo.py` measures: 20 requests to stop a catastrophe, about 1,650 to act on a
doubling of the error rate, 3,600 to promote a within-margin candidate.

---

## 3. Why Pocock and not Šidák

A gateway evaluates continuously, so it tests the same hypothesis many times. At a nominal
5% per look, twenty looks give a false-positive rate near 65%.

The obvious correction is Šidák (or Bonferroni): test each look at `1 - (1 - α)^(1/k)`.
Both are **wrong here**, and not conservatively wrong — they are corrections for
*independent* tests. Consecutive looks at an accumulating sample are strongly correlated:
the look at n = 300 contains all the data from the look at n = 290. Treating them as
independent over-corrects badly, and the cost lands entirely on the promote side, where the
test is already expensive. A gateway that never promotes gets switched off, which returns
you to somebody promoting by hand.

So `pocock_boundary` solves for the constant per-look boundary numerically. It approximates
the crossing probability of the accumulating statistic, treating consecutive looks as
correlated with `sqrt((k-1)/k)`, and bisects on the per-look level until the overall
crossing probability is the configured alpha:

```
$ mg boundary
alpha 0.05 spread over 40 planned looks
  per-look boundary: 0.004663
  naive alternative: 0.05 at every look, which is not an alpha at all
```

Compare: Šidák over 40 looks gives 0.00128 — roughly three and a half times stricter than
it needs to be, forever.

**What a constant boundary costs.** It spends alpha evenly across looks, so it is
conservative early and therefore slower to promote a genuine improvement than an
O'Brien-Fleming boundary (which spends almost nothing early and most of the alpha at the
end). O'Brien-Fleming is the better choice when the number of looks is known in advance and
the analysis is one-shot at a planned end. A gateway has no planned end — it evaluates
until somebody stops it — so the constant boundary's flat cost is the honest fit.

**How the boundary is validated.** Not by comparing it to a textbook table, which would
test that the table was transcribed. `tests/unit/test_decide.py` simulates streams of
identical arms, runs the sequential rule over them, and asserts the measured false-positive
rate is at or under the nominal alpha. The boundary is checked against the thing it claims
to control.

`Decision.boundary` records the level actually applied, so a decision log can be audited
afterwards. A gateway that tests at 0.05 forty times and writes "p < 0.05" in its log is not
lying about the arithmetic; it is lying about what the arithmetic means.

---

## 4. Routing, and the sticky-assignment confound

`bucket(key, salt)` is SHA-256 over `salt|key`, divided into `[0, 1)`. SHA-256 and not
Python's `hash()`: `hash()` is salted per process, so the same request is assigned
differently after a restart. That breaks stickiness, breaks replay, and breaks them **only
in production**, where processes restart. A test in one process cannot see it, which is why
`tests/integration/test_cli_and_packaging.py` compares assignments across two separate
subprocesses.

| mode | key | consequence |
|---|---|---|
| `per_request` (default) | `request_id` | the arms see statistically identical populations |
| `sticky` | a feature field | one entity always gets the same variant |

`sticky` is needed when a user seeing two model versions would be visibly inconsistent —
alternating fraud decisions on the same account, for instance. The cost is that the
comparison becomes one between two **different sets of users**. With a hundred thousand
entities that is a rounding error. With two hundred, entity-level variation dominates the
effect being measured, and a canary can look worse because it happened to get the whales.
That is a real confound, not a theoretical one, so `per_request` is the default and `sticky`
is a decision somebody makes.

A `sticky` deployment with a missing entity id falls back to the request id **and logs that
it did**. The tempting `features.get(key, "")` would put every anonymous request into one
bucket, which is a cohort nobody declared, and silently.

The salt matters more than it looks. Without it, the same entity lands in the same bucket
for every experiment forever, so one unlucky cohort absorbs every canary a team ever runs,
and their experience is systematically worse than the average the gateway reports.

---

## 5. Shadows

Three properties, each easy to lose in a refactor and invisible when lost:

1. a shadow's result never reaches a caller;
2. a shadow's exception can never fail a request;
3. a shadow's latency is never in the caller's.

The third is the one that gets lost, because `await shadow(...)` looks harmless and the word
"shadow" is still right there in the code. `_shadow_body` catches `Exception` broadly — that
bare except is the *point* of the function, not an oversight — and the isolation cases in the
golden set time **the caller's whole call**, not the served model. An earlier version of the
harness timed the served model, which an inline shadow passes.

Shadow concurrency is bounded (`shadow.max_concurrency`) and over-limit shadows are dropped
and counted, because unbounded shadow fan-out is a way to take down a service with its own
observability. The thread list holding in-flight shadows is per **instance**: it was a class
attribute, which meant every gateway in the process shared one limit, so a harness building
a service per case had shadows silently dropped by a neighbour's in-flight threads.

A shadow gets no weight. `Variant` refuses a weighted shadow, with a message saying why: a
weighted shadow is a canary nobody declared.

---

## 6. Rollback

`last_known_good` is a `Deployment` held **in memory**. Rolling back needs no registry read,
no file, and no network, and `RollbackRecord.used_registry` records that — the gate asserts
it is `False`. "We could not roll back because the bad deploy had taken down the control
plane" is a real outage shape, and the fix is one field.

`last_known_good` is only updated when the *current* deployment has no canary. A deployment
under judgement is by definition not yet known to be good, and recording it as the rollback
target means rolling back to the thing that was breaking.

`promote` **drops** the old baseline rather than demoting it to a canary. A promotion that
left the previous version taking 50% of traffic would be a promotion in name only, and the
next evaluation would start judging the version that just won.

---

## 7. Replay

`Gateway.replay` scores logged requests with a candidate and compares against what was
actually served. It is the only check that finds a model which is **wrong** rather than
broken: `fraud:v4-drifted` never errors, is never slow, and passes every guardrail, so
nothing in the live path notices.

The comparison has to hold the architecture still. `fraud:v4-drifted` is `fraud:v2` shifted
by 0.25, so replaying it against traffic logged by the *rules* baseline also disagrees — and
it disagrees because a threshold rule and a logistic model are different models, which is
not drift. `mg demo` and the integration suite therefore replay the serving version first
and assert 100% agreement: a log that is not reproducible makes every subsequent difference
meaningless.

The request log is a bounded `deque` (50,000). An unbounded request log is an
out-of-memory incident with a delay fuse.

---

## 8. The registry is data; implementations are code

`registry/models.yaml` is configuration. Adding a *model* is a config change; adding a model
**type** is a code change with a review, because `implementation` is resolved through an
allow-list built by the `@predictor` decorator in `predictors.py`:

```python
_, predictor = registry.resolve("fraud:v2")  # looks up the allow-list
```

An `importlib.import_module(spec.implementation)` there would turn a registry write into
arbitrary code execution inside the serving process. `ModelVersion.fingerprint()` hashes the
implementation and parameters — not the description, not the tags, not `created_at` — which
is what makes `fraud:v2-copy` provably the same model as `fraud:v2`, and therefore what makes
an A/A test constructible on purpose.

---

## 9. Where this design stops working

Stated plainly, because a design document that lists only strengths is a sales page.

**The metric is a rate over requests.** Error rate and latency are available at request
time. A ranking model judged on next-day conversion, a pricing model judged on margin, a
recommender judged on retention — none of those are observable when the decision is being
made, and no amount of sequential correction fixes a metric that does not exist yet. This
gateway can only decide on what it can observe now; delayed-feedback promotion needs an
attribution pipeline and an entirely different rule.

**The arms must be exchangeable.** The statistics assume the traffic reaching each variant
differs only by assignment. Under `sticky`, with few entities, that assumption is false (§4).
It is also false during an incident that is itself correlated with the split, and false for
any deployment where a canary is only reachable from one region or one client version.

**One baseline, one comparison at a time.** `Deployment` requires exactly one baseline. A
multi-armed deployment testing four candidates at once needs a multiplicity correction
across arms as well as across looks, and this rule has only the second.

**Promotion is expensive, and that is a real cost.** 3,600 requests to promote a
within-margin candidate is fine at a thousand requests a second and impossible at a hundred
a day. A low-traffic service should widen the margin (a deliberate, named choice) or accept
that automatic promotion is not available to it — not shrink the sample requirement, which
is a way to get the naive rule back wearing better vocabulary.

**Error rate is not the only failure.** A model that returns plausible scores for the wrong
reason has a perfect error rate. Replay catches a *shift*; it does not catch a model that
is right on logged traffic and wrong on the traffic that arrives next week.

**Guardrail thresholds are absolute, so somebody has to choose them.** `max_error_rate:
0.10` is a number in a YAML file. Set it at 0.5 and it never fires; set it at 0.02 on a
service whose true rate is 3% and it rolls back every deployment, including the good ones.
The confidence bound fixes the *noise* problem, not the *wrong threshold* problem.

---

## 10. Reading the code

| File | What lives there |
|---|---|
| `decide.py` | The rule. Read this one first. |
| `gateway.py` | Serving, shadow dispatch and isolation, rollback, replay. |
| `router.py` | Hash assignment, stickiness, salt. |
| `models.py` | The contracts, and the validators that refuse incoherent deployments. |
| `registry.py`, `predictors.py` | Versions as data, implementations behind an allow-list. |
| `settings.py` | Every tunable, each with the reason it is a choice. |
| `eval/harness.py` | The gate: six scoring passes over 33 golden cases. |
| `tests/unit/test_ablations.py` | Breaks one property at a time, asserts the gate notices. |

`docs/OPERATIONS.md` covers choosing the numbers and running the thing.
