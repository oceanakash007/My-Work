# Differential Privacy Budget & Federated Learning Accounting

A FastAPI + Pydantic v2 service over a privacy ledger: **4,500 releases** drawn from 220 source
datasets by 48 analysts through 16 mechanisms, with 36 federated training jobs behind them. It
does the Rényi accounting, checks the calibration and the sensitivity, looks at the cells a
release would actually publish, and watches the budget compose rather than add.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `privacy_ledger.json` (~15 MB): the privacy policy, 16 mechanisms, 220 datasets with their subject counts and budgets, 48 analysts, 36 federated jobs, and 4,500 releases with their mechanisms, noise scales, cohorts and the equivalence classes they would publish. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

A differential privacy deployment fails in one of two ways. Either the accounting is wrong — the
noise does not deliver the epsilon that was claimed, the sensitivity ignored that one person
appears twelve times, delta is larger than one over the number of people in the file — or the
accounting is right and nobody is watching the total.

---

## 1. One accountant, four curves

Rényi differential privacy throughout, because it is the only accountant that composes tightly
across heterogeneous mechanisms and captures what subsampling buys. Each mechanism contributes a
curve over Rényi orders; **curves add**; the sum is converted back once, at the end, at the order
that gives the smallest epsilon.

**Gaussian** — exact, and linear in the order:

```
eps(a) = a * sensitivity^2 / (2 * sigma^2)
```

**Laplace** — exact, in closed form, from its own pure epsilon:

```
eps(a) = log( a/(2a-1) * e^((a-1)e0) + (a-1)/(2a-1) * e^(-a e0) ) / (a - 1)
```

**Any pure mechanism** — the tight bound, which is strictly better than taking `e0` at every
order:

```
eps(a) = log( (sinh(a e0) - sinh((a-1) e0)) / sinh(e0) ) / (a - 1)
```

**Subsampled Gaussian** — the binomial bound, which is the whole reason this accountant exists:

```
eps(a) <= 1/(a-1) * log( 1 + q^2 C(a,2) min(4(e^(eps_G(2))-1), 2 e^(eps_G(2)))
                           + sum_{j=3..a} q^j C(a,j) 2 e^((j-1) eps_G(j)) )
```

Above a cap the plain Gaussian curve is used instead, which is always a valid upper bound because
subsampling can only reduce the divergence — and the bound's own terms overflow long before the
top of a useful grid.

**Conversion** — the improved form, not the classical `eps_RDP + log(1/delta)/(a-1)`:

```
eps(delta) = min over a of [ eps_RDP(a) + log((a-1)/a) - (log delta + log a)/(a-1) ]
```

## 2. The grid is part of the answer

The order grid runs from 2 to 1024, and the service reports the order it settled on. When the best
order is at an **edge** of the grid, it probes outside and says so: if a wider grid would report a
materially smaller epsilon for the same mechanism, that is `RDP_ORDER_GRID_TOO_NARROW`. A
lightly-composed, heavily-noised release has its optimum in the thousands; a long training run has
it in single figures. An accountant with the wrong grid silently overcharges, and nobody notices
because the number it reports is still *sound* — just not tight.

## 3. Calibration judged by the accountant in use

The closed-form Gaussian calibration,

```
sigma = sensitivity * sqrt(2 ln(1.25/delta)) / epsilon
```

is conservative. Noise below it can still deliver the epsilon claimed. So the service publishes
the classical requirement for reference but **raises `NOISE_BELOW_CALIBRATION` on what the curve
actually spends**: a release is under-noised when the accountant makes it cost more than it asked
for, not when it falls short of a bound that was loose to begin with.

## 4. Group privacy, which is where most of it goes wrong

If a subject contributes twelve records, a query's sensitivity is twelve times what a record-level
analysis says. The service reads `max_contributions_per_subject` from the dataset, and where a
release has not scaled for it, accounts the honest figure — so the spend reported is larger than
the one claimed, and the release is flagged. This is quietly the most common real failure, because
the dataset documents it and the query does not.

## 5. What the release would actually publish

Noise on an aggregate is not the whole story if the release also publishes a cross-tabulation.
Each release carries the equivalence classes it would emit, and the service checks all three of
the classical conditions on them:

* **k-anonymity** — the smallest cell against the threshold, which is stricter for health data;
* **l-diversity** — the least diverse cell, because a cell of ten people who all share a diagnosis
  discloses the diagnosis;
* **attribute disclosure** — the largest single-value share in any cell, which catches the case
  l-diversity misses.

## 6. Federated rounds that cannot close

Secure aggregation reveals nothing until a threshold number of clients have reported — and nothing
at all if they never do. With a cohort of *n* and a dropout rate, the chance of never reaching the
threshold *t* is the binomial tail:

```
P(survivors < t) = sum_{k<t} C(n,k) (1-d)^k d^(n-k)
```

Above the policy's tolerance, the round is expected to yield nothing and the budget spent on it is
wasted: `SECURE_AGGREGATION_UNRECOVERABLE`.

## 7. The ledger composes rather than adds

A dataset's spend is the **summed curve converted once**, not the sum of the per-release epsilons.
On every dataset with more than one release, composing beats adding, and the service reports the
saving as a percentage so the difference is visible rather than assumed.

`POST /api/v1/budget/allocate` spends what is left. Each candidate states the relative error it
needs; the service turns that into a noise scale, that into a curve, and then picks greedily by
**utility per marginal epsilon** — recomputed against the running curve at every step, because the
marginal cost of a release *falls* as the ledger fills. Composition is sublinear, so the second
identical query costs less than the first, and a planner that prices each candidate once gets the
ordering wrong. The loop stops when nothing else fits, and every refusal says what it would have
taken the dataset to.

## 8. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator runs the same accountant over the record's own
numbers: the four curves, the conversion, the amplification, the calibration, the group-privacy
scaling, the anonymity of the published cells, the binomial tail and the composed budget.

The service computes its flags independently from the dataset. **The two agree exactly on all
4,500 releases across all 22 flags: nothing predicted is missed, and nothing is raised that was
not predicted.**

The engine never reads either synthetic field.

---

## 9. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes privacy_ledger.json (4,500 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `DP_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-dp-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_ALLOCATION_CANDIDATES` | `60` | Candidates in one allocation |
| `SUBSAMPLED_ORDER_CAP` | `64` | Above this the plain Gaussian curve is used |
| `DATASET_PATH` | `./privacy_ledger.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The order grid, the target delta, the budgets, the anonymity thresholds, the utility ceilings and
the secure-aggregation tolerance live in the dataset, not in the environment, because they are
policy the organisation agrees rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-dp-key-change-me"

# Releases costing more than they claimed
curl -s -H "$KEY" "http://localhost:8000/api/v1/releases/privacy?over_requested=true&sort_by=overspend"

# Where a subject appears many times and nobody accounted for it
curl -s -H "$KEY" "http://localhost:8000/api/v1/releases/privacy?flag=GROUP_PRIVACY_IGNORED"

# Datasets whose budget is spent, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/datasets/ledger?exhausted=true&sort_by=spent"

# What composing bought over adding
curl -s -H "$KEY" "http://localhost:8000/api/v1/datasets/ledger?sort_by=saving&sort_dir=desc"

# Spend what is left of one dataset's budget on the most useful queries that fit
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/budget/allocate -d '{
  "request_id": "b7c4d1e0-3a92-4f55-9e18-6d20a4c7f903",
  "mode": "SIMULATE",
  "allocation_id": "ALLOC-2026-Q4-STATS",
  "allocation_name": "Quarterly public statistics",
  "requested_by": "t.ferreira",
  "dataset_id": "DS-3042",
  "reserve_pct": 20,
  "candidates": [
    {"label": "admissions by region", "query_type": "COUNT", "mechanism_id": "GAUSSIAN",
     "sensitivity": 1, "expected_magnitude": 240000, "target_relative_error": 0.01,
     "utility_weight": 9},
    {"label": "median wait", "query_type": "QUANTILE", "mechanism_id": "PRIVATE_QUANTILE",
     "sensitivity": 1, "expected_magnitude": 45, "target_relative_error": 0.05,
     "utility_weight": 6}
  ]
}'
```

Query parameters for `GET /api/v1/releases/privacy`:

* filters: `dataset_id`, `domain`, `analyst_id`, `mechanism_id`, `query_type`, `flag`, `severity`
  (all repeatable), `amplified`, `over_requested`, `budget_exhausted`, `min_epsilon`,
  `max_epsilon`;
* `sort_by`: `epsilon` (default), `overspend`, `relative_error`, `age` or `release_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `DATASET_NOT_FOUND`, `ANALYST_NOT_FOUND`, `MECHANISM_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `DOMAIN_NOT_FOUND`;
* 409 `ALLOCATION_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_CANDIDATES`;
* 422 `BUDGET_ALREADY_SPENT`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 10. Data lifecycle

* A privacy ledger describes what was asked of whose data. It is itself sensitive: who queried
  which cohort for what purpose is a map of an organisation's interest in its subjects.
* Keep the ledger for at least as long as the data it accounts for, because the budget is a
  lifetime quantity and a reset is a re-identification risk, not an administrative convenience.
* Never store the released answers next to the ledger. The ledger proves the noise was added; the
  answers are the output and belong where the output belongs.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 11. Production hardening

* Enforce the budget at the query interface, not in a review afterwards. An accountant that can
  only tell you the budget was exceeded is a logbook, not a control.
* Pin the delta to the population, not to a constant. One in a million is reckless on a file of
  ten thousand people and timid on a file of a billion, and the right rule — comfortably below one
  over the number of subjects — is a property of the dataset.
* Derive `max_contributions_per_subject` from the data and refuse a query that does not account
  for it. Do not ask the analyst, who will say one.
* Use the analytic Gaussian mechanism rather than the closed-form bound for anything that matters.
  The classical calibration overshoots, and over a long campaign the overshoot is budget you could
  have spent on answers.
* Keep the order grid wide and log the order chosen. A grid tuned for training runs silently
  overcharges one-shot releases by a factor that nobody will ever look for.
* Treat utility as a first-class constraint. A release whose noise is larger than its answer costs
  real budget and tells you nothing, and the only way to stop them is to price them before they
  run.
