# Cloud Cost Anomaly Detection & Rightsizing

A FastAPI + Pydantic v2 FinOps service over a vendor-neutral, multi-account cloud estate: 500
resources across 9 accounts and 6 regions, with 30 days of daily cost and utilisation telemetry.
It classifies waste, detects cost anomalies, and sequences a rightsizing and commitment plan.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `cloud_resources.json`: the billing period and its FOCUS columns, 9 accounts, the service catalogue, 6 regions, 7 instance families with their sizes, the storage types, the commitment terms, the commitments already bought, the tag policy, and the 500 resources with a 30-day daily series each. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. The cost model

Following the FinOps Foundation framework and the **FOCUS** billing-data vocabulary, every
resource reports two numbers that are not the same:

* **BilledCost** — what the invoice says for the window.
* **EffectiveCost** — BilledCost plus the resource's share of the commitments, **amortised daily
  across their term** rather than charged when they were bought.

Compute is priced per vCPU-hour by family and region, so a size's rate is its vCPU units times the
family rate times the region multiplier. Storage is per gibibyte-month plus provisioned IOPS and
throughput.

## 2. Rightsizing: to a percentile, with headroom

```
required capacity = max(cpu p95, memory p95) x (1 + headroom)
a downsize fits   when required x current vCPU / target vCPU <= 100 %
the target        is the smallest size that still fits
saving            = (old rate - new rate) x hours per month x node count
```

Three things are refused rather than recommended:

* **insufficient observation** — fewer days of telemetry than the minimum;
* **a bursty workload** — the 99th percentile is at or above the floor even though the median is
  low. The mean says "oversized"; the peak says "this is what it is for". Cutting it is how a
  FinOps programme loses the engineering team's trust, so these are reported, with the reason,
  and excluded from the saving;
* **anything whose risk is above the plan's ceiling.**

**Measured against the seeded ground truth**: every waste and anomaly class is detected on 100 per
cent of the resources that carry it, nothing is raised that was not seeded, and **not one** of the
seeded bursty resources is recommended for a downsize or a termination. The protection is
deliberately conservative: a handful of resources beyond the seeded ones are also shielded, which
costs a little saving and no trust.

The waste classes are idle resources, oversized instances, overprovisioned storage and IOPS,
unattached volumes, stopped instances still billing for their storage, zombie load balancers with
no targets, and old-generation families whose successor is cheaper per vCPU-hour for the same
shape.

## 3. Anomaly detection, in order of what it explains

A level change makes every day after it look like a spike, so the detectors run in order of how
much they explain, and only the first to fire is reported.

**Step.** The change point is the split that minimises the two-level residual sum of squares. A
CUSUM is then run against the **pre-change** mean — the textbook in-control reference; monitoring
against the whole series' mean alarms on the quiet half of a step and finds the change point in
the wrong place:

```
S = max(0, S + |x - level before| / sd(before) - k),   alarm at h
```

A step is reported when the level moved by at least the threshold, the CUSUM alarmed, and the
two-level model beats a straight line on residual sum of squares. That last test is what keeps a
trend from being mislabelled: a ramp also trips a CUSUM.

**Drift.** The ordinary-least-squares slope with its t-statistic, reported when the trend is both
**significant** and **material** — a tiny slope on a long series can be significant and mean
nothing.

**Spike.** One day against a robust baseline that respects the weekly cycle — weekdays compared
with weekdays, weekends with weekends:

```
modified z = 0.6745 (x - median of same-weekday history) / MAD
```

A z-score alone fires on a quiet series where the deviation is pennies, so the day also has to
move the bill by a material share.

Each finding reports the change point, the excess cost since it, and the resource, service,
account and team it is attributable to.

## 4. Commitments

```
effective rate     = on demand x (1 - discount)
break-even         = the share of the committed hours that must be used for the commitment to win
upfront            = total commitment x upfront share
net present value  = sum over months of saving / (1 + r/12)^month  -  upfront
payback            = upfront / monthly saving
```

The recommendation is made on the **stable baseline net of rightsizing**. The plan computes what
is committable today, subtracts the committable spend that the rightsizing actions are about to
remove, and sizes the commitment against what is left. Buying a three-year commitment for an
instance you are about to delete is the classic way to lock in waste, so the plan says in its own
response that rightsizing runs first, and warns by how much the baseline moves.

Existing commitments are reported with their utilisation and the monthly spend they are wasting;
under-used ones raise a warning, because fixing those comes before buying more.

The model does not price **term risk**: with a certain baseline, the longest term with no upfront
has the best net present value, and that is what it returns. A real programme applies a haircut
for the chance that the baseline does not survive three years; the discount rate is the lever
exposed for that.

## 5. Tagging and showback

Spend is allocated by the `team` tag. Resources missing a required tag are reported, and the
untagged spend is allocated two ways side by side — **proportionally** to each team's tagged spend
and as an **even split** — so the two can be compared before an allocation rule is argued over.

---

## 6. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `CLOUDCOST_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-cloudcost-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `BASELINE_PERCENTILE` | `0.10` | Percentile of recent usage taken as the stable baseline |
| `DISCOUNT_RATE` | `0.09` | Annual cost of capital for the net present value |
| `COMMITMENT_MIN_MONTHLY_SPEND` | `50.0` | Below this an uncovered baseline is not worth committing |
| `MAX_PLAN_ACTIONS` | `500` | Actions in one plan |
| `DATASET_PATH` | `./cloud_resources.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The rightsizing guard rails (headroom, the bursty floor, the idle ceiling, the minimum observation
window) and the anomaly thresholds live in the dataset, not in the environment, because they are
policy the organisation agrees rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-cloudcost-key-change-me"

# The biggest savings available, largest first
curl -s -H "$KEY" "http://localhost:8000/api/v1/resources/analysis?sort_by=saving&min_monthly_saving=100"

# Everything whose cost stepped up and stayed there
curl -s -H "$KEY" "http://localhost:8000/api/v1/resources/analysis?anomaly=STEP"

# What is protected from rightsizing, and why
curl -s -H "$KEY" "http://localhost:8000/api/v1/resources/analysis?flag=BURSTY_DO_NOT_DOWNSIZE"

# Model a low-risk plan and price the commitment that survives it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/commitments/plan -d '{
  "request_id": "2b3c4d5e-6f70-4812-9a3b-4c5d6e7f8091",
  "mode": "MODEL",
  "plan_name": "Q4 optimisation",
  "max_risk": "LOW",
  "min_monthly_saving": "100.00",
  "coverage_target_pct": 75,
  "discount_rate": 0.09
}'
```

Query parameters for `GET /api/v1/resources/analysis`:

* filters: `account_id`, `service`, `region`, `kind`, `environment`, `team`, `flag`, `action` (all
  repeatable), `anomaly`, `risk`, `untagged_only`, `approved`, `min_monthly_saving`,
  `min_monthly_cost`;
* `sort_by`: `saving` (default), `cost`, `utilisation`, `anomaly`, `flags` or `resource_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `ACCOUNT_NOT_FOUND`, `SERVICE_NOT_FOUND`, `REGION_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `RESOURCE_NOT_FOUND`, `COMMITMENT_TERM_NOT_FOUND`, `NO_RESOURCES_IN_SCOPE`;
* 409 `PLAN_ALREADY_APPROVED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_ACTIONS`;
* 422 `INVALID_ACTION`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 7. Data lifecycle

* Billing exports are commercially sensitive and often contain resource names that leak
  architecture. Keep them in the finance boundary, not in a shared analytics bucket.
* Keep the cost data for at least as long as the longest commitment term, because a three-year
  commitment is argued about in year three on year-one evidence.
* Utilisation telemetry is cheap to keep at daily resolution and expensive at per-minute; roll up
  after the window the rightsizing rules need, and keep the percentiles rather than the raw
  series.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 8. Production hardening

* Read the real billing export in FOCUS form rather than a per-vendor schema, and reconcile the
  total against the invoice every period; a FinOps tool that does not tie to the invoice is a
  rumour.
* Take utilisation from the metrics system at the resolution the peak actually happens at. An
  hourly p95 hides a ten-minute saturation, and that is exactly the case the bursty rule exists
  to protect.
* Tie each recommendation to a change ticket and measure the **realised** saving afterwards.
  Identified savings are a claim; realised savings are the number the finance team will hold you
  to.
* Put the guard rails under change control with the engineering teams, and publish the protected
  list: a rightsizing programme is trusted only as long as everyone can see what it refuses to
  touch.
* Price term risk into the commitment recommendation — a haircut on the baseline, or a shorter
  term when the workload's own lifetime is uncertain — rather than taking the largest net present
  value on faith.
