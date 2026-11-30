# Property Assessment Equity & Appeals

A FastAPI + Pydantic v2 service for a fictional county assessor's office. It measures the quality
of a 500-parcel assessment roll with a ratio study built to the **IAAO Standard on Ratio Studies**,
and it decides taxpayer appeals on comparable sales, cost and income.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `assessment_roll.json`: the jurisdiction's assessment date, mill rate, cap and acceptance ranges; 10 market areas; 8 property classes; the sale validity codes; the exemption rules; the adjustment limits; a monthly market-trend index; and the 500 parcels with their characteristics, assessments, sales, income and cost inputs. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. The ratio study

The assessment ratio is the assessed value over the sale price of an **arm's-length** transfer,
time-adjusted to the assessment date on the market area's own monthly trend:

```
time-adjusted price = sale price x (1 + monthly trend) ^ months before the assessment date
ratio               = assessed value / time-adjusted price
```

Each stratum reports the four IAAO statistics:

| Statistic | Formula | What it measures | Accepted |
|---|---|---|---|
| Median ratio | the middle ratio | the **level** of assessment | 0.90 to 1.10 |
| Coefficient of dispersion | `100 × mean absolute deviation from the median / median` | **horizontal** equity: are similar properties treated alike? | by class and market area |
| Price-related differential | `mean ratio / value-weighted mean ratio` | **vertical** equity; above the range is regressive | 0.98 to 1.03 |
| Price-related bias | the slope of `(ratio − median) / median` on `log2(value proxy)` | vertical equity again, as a percentage change per doubling of value | −0.05 to +0.05 |

The dispersion range follows IAAO's own distinction: income-producing property is held to 5 to 15,
vacant land to 5 to 25, and residential to 5 to 15 — tightened to 5 to **10** in a newer,
homogeneous market area, where there is no excuse for scatter. A dispersion *below* the floor is
reported too: assessments cannot track sale prices that closely by honest means.

The value proxy for the bias regression averages the sale price with the assessed value restated
at the median level, so that measurement error in the sale price does not drive the slope on its
own. The bias is only given a verdict when its t-statistic clears the threshold; an insignificant
coefficient is reported as `NOT_SIGNIFICANT` rather than dressed up as a finding.

Every stratum also reports a distribution-free order-statistic confidence interval for the median,
and both the untrimmed and the interquartile-trimmed dispersion, so the reader can see what the
outliers did. Nothing gets a verdict below the minimum sample; the differential has a larger
minimum of its own, because it is unstable on thin samples.

## 2. Sales validation

Only an arm's-length transfer enters the study. Family transfers, foreclosures, short sales,
estate sales, quitclaims, related-party transfers, partial interests, trades and government
conveyances are excluded **before** the statistics run, and each exclusion is reported with its
code, its description and the parcel it came from. The same rule governs an appeal: a
non-arm's-length transfer is rejected as a comparable, with the reason.

## 3. Sales chasing

Reassessing the parcels that sold, and only those, produces a ratio distribution that is far
tighter than the office's own accuracy can explain. The service compares, within each stratum, the
dispersion of the **sold** parcels' ratios around their sale prices with the dispersion of the
**unsold** parcels' assessments around the independent mass-appraisal model:

```
suspected when   sold ratio COD <= 4.0
           and   unsold model COD >= 6.0
           and   sold ratio COD < unsold model COD x 0.5
```

In the bundled roll exactly one stratum trips it: the sold condominiums disperse by 0.4 per cent
around their sale prices while the unsold ones disperse by about 9 per cent around the model. Both
cannot be true.

## 4. The parcel-level checks

| Flag | Raised when |
|---|---|
| `RATIO_HIGH` / `RATIO_LOW` | The parcel's own arm's-length sale puts its ratio outside the band around the target level |
| `SALE_EXCLUDED_FROM_STUDY` | The transfer is not arm's length |
| `NO_VALID_SALE` | Nothing sold in the study period, so no ratio is observable |
| `CLASS_MISMATCH` | The recorded class contradicts the rest of the parcel's own record — vacant land with a building, an income class with no income record, a residential class carrying one |
| `EXEMPTION_INELIGIBLE` | A claimed exemption fails its own rule, which also happens as a **consequence** of a misclassification: a homestead cannot survive the parcel being recorded as industrial |
| `LIVING_AREA_IMPLAUSIBLE` | The recorded area moved from last year's verified measurement by more than the tolerance, with no permitted addition to explain it |
| `ASSESSMENT_CAP_BREACHED` | The taxable value would rise faster than the statutory cap allows |
| `STRATUM_*` | The parcel's own stratum fails the level, dispersion, vertical-equity or sales-chasing test |

**Measured against the seeded ground truth**: every parcel-level defect is found on 100 per cent of
the parcels carrying it, and the study raises no parcel defect that was not seeded. The three
market-wide defects — the regressive stratum, the high-dispersion stratum and the chased stratum —
are each identified, and no sound stratum is accused of chasing.

## 5. Exemptions, the cap and the tax

```
taxable before cap = assessed value - eligible exemptions
cap limit          = prior year taxable value x (1 + cap percentage)     (homesteaded parcels only)
taxable value      = min(taxable before cap, cap limit)
tax                = taxable value / 1000 x mill rate
```

An ineligible exemption reduces nothing: it is reported with the rule it failed and an amount of
zero. Homestead needs owner occupancy and a residential class; the senior freeze adds an age and
an income limit; the veteran exemption needs a service-connected disability rating; agricultural
and institutional exemptions need the matching use.

## 6. Deciding an appeal

```
sales comparison   adjust each comparable to the subject for time, living area, lot area, age,
                   quality, condition, bathrooms, garage stalls and location; reject any
                   comparable outside the net or gross adjustment limit, or older than the sale-age
                   limit, or of a different class, or not arm's length; reconcile the survivors
                   weighted by the inverse of their gross adjustment
cost               replacement cost new x (1 - physical) x (1 - functional) x (1 - external) + land,
                   with physical depreciation on the age-life method
income             net operating income / capitalisation rate, after vacancy, collection loss and
                   the operating expense ratio
reconciliation     residential 0.80 sales and 0.20 cost; income-producing 0.60 income, 0.30 sales
                   and 0.10 cost; vacant land entirely on sales
```

The remedy is **equalisation, not perfection**. A taxpayer is entitled to the median level of
assessment of their own stratum, so the indicated assessment is the reconciled value at that
median ratio, and the change is measured against the jurisdiction's appeal tolerance. At least
three comparables must survive the limits or the appeal is refused with the reason for every
rejection. A reduction that the evidence does not support, or a change inside the tolerance, is
refused rather than rubber-stamped.

`REVIEW` changes nothing; `DECIDE` commits a stipulated value, rebuilds the ratio study on the
changed roll, and is reflected by the equity endpoint afterwards. A second decision on the same
parcel and tax year is refused with 409 `APPEAL_ALREADY_DECIDED`, and `request_id` makes the call
idempotent.

---

## 7. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `ASSESS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-assess-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `CHASE_MAX_SOLD_COD` | `4.0` | Sold dispersion at or below which chasing is suspected |
| `CHASE_MIN_UNSOLD_COD` | `6.0` | Unsold dispersion needed to make the comparison meaningful |
| `CHASE_RATIO_FACTOR` | `0.5` | How much tighter the sold parcels must be |
| `CHASE_MIN_UNSOLD` | `8` | Unsold parcels needed before the test runs |
| `BOOTSTRAP_CONFIDENCE` | `0.95` | Confidence level for the median interval |
| `MAX_COMPARABLES` | `8` | Comparables per appeal |
| `DATASET_PATH` | `./assessment_roll.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-assess-key-change-me"

# Every parcel in a stratum that fails the IAAO tests
curl -s -H "$KEY" "http://localhost:8000/api/v1/parcels/equity?stratum_verdict=NON_COMPLIANT&sort_by=ratio"

# The over-assessed parcels, on the evidence of their own sales
curl -s -H "$KEY" "http://localhost:8000/api/v1/parcels/equity?flag=RATIO_HIGH&sale_status=VALID_SALE"

# Decide an appeal on four comparables
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/appeals/evaluate -d '{
  "request_id": "6d5c4b3a-2e1f-4a9b-8c7d-6e5f4a3b2c1d",
  "mode": "DECIDE",
  "parcel_id": "PAR-100042",
  "appellant": "R. Pembroke",
  "basis": "OVERVALUATION",
  "decision": "REDUCE",
  "comparables": [
    {"parcel_id": "PAR-100104"},
    {"parcel_id": "PAR-100039"},
    {"parcel_id": "PAR-100310"},
    {"parcel_id": "PAR-100370"}
  ]
}'
```

Query parameters for `GET /api/v1/parcels/equity`:

* filters: `neighbourhood`, `property_class`, `flag`, `validity_code` (all repeatable),
  `sale_status`, `stratum_verdict`, `appeal_filed`, `appeal_decided`, `year_built_from`,
  `year_built_to`, `min_assessed_value`, `max_assessed_value`, `min_ratio`, `max_ratio`;
* `sort_by`: `ratio` (default), `assessed_value`, `tax`, `flags`, `model_ratio` or `parcel_id`,
  with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

The summary carries the whole ratio study — every stratum at both the class and the
class-and-market-area level — and is computed over the **filtered** rows.

Errors:

* 404 `NEIGHBOURHOOD_NOT_FOUND`, `PROPERTY_CLASS_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `VALIDITY_CODE_NOT_FOUND`, `PARCEL_NOT_FOUND`, `COMPARABLE_NOT_FOUND`;
* 409 `APPEAL_ALREADY_DECIDED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_COMPARABLES`;
* 422 `INVALID_YEAR_RANGE`, `INVALID_VALUE_RANGE`, `INVALID_RATIO_RANGE`,
  `INSUFFICIENT_COMPARABLES`, `CHANGE_NOT_SUPPORTED`, `REDUCTION_NOT_SUPPORTED`,
  `INCREASE_NOT_SUPPORTED`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 8. Data lifecycle

* The assessment roll is a public record; the sales file behind it often is not, and the owner's
  age and income behind a senior freeze almost never is. Keep the eligibility evidence out of the
  public extract and out of the open-data feed.
* Keep the ratio study, its sample and its exclusions for as long as the appeal and equalisation
  cycle runs. A stratum's median ratio is the remedy a taxpayer is entitled to, so the office has
  to be able to reproduce it years later.
* Keep the sale validation decisions with their reason codes. An excluded sale that should have
  been in the study, or an included one that should not, is the usual ground on which a ratio
  study is attacked.
* `synthetic_scenario`, `synthetic_expected_flags` and `synthetic_true_market_value` exist only in
  the synthetic dataset, for validation. The engine never reads them.

## 9. Production hardening

* Take sales from the recorder's transfer file with a documented validation workflow, and keep the
  validator's identity and reason with each decision; the study is only as good as that file.
* Fit the time adjustment from the sales themselves — a repeat-sales or hedonic index per market
  area — rather than from a fixed monthly rate, and refit it each cycle.
* Run the sold-versus-unsold comparison **before** the roll is certified, not after the appeals
  arrive, and hold the valuation model out of the sale price entirely for a holdout sample so the
  test has something honest to measure.
* Publish the ratio study by stratum with its sample sizes and confidence intervals. An office
  that publishes its own coefficient of dispersion gets argued with less, not more.
* Put the adjustment rates and the acceptance ranges under change control with an effective date,
  and reproduce any past appeal against the rates in force at the time.
