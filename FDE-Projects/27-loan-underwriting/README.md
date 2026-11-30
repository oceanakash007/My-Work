# Consumer Loan & Mortgage Underwriting

A FastAPI + Pydantic v2 underwriting and pricing engine for a four-program consumer lending shop: 30-year and 15-year first-lien fixed-rate mortgages, an auto loan secured by the vehicle, and an unsecured personal installment loan. It develops qualifying income the way agency selling guides do, measures capacity and collateral, applies the ability-to-repay and qualified-mortgage tests, prices the loan, and returns a decision with specific reason codes and a counteroffer.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `loan_applications.json`: 500 applications across the four programs with borrowers, income components, liabilities, collateral, credit attributes, fee sheets, pricing tables and program policy, plus seeded decision ground truth and nine classes of seeded data defects. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Qualifying income

| Income type | Development |
|---|---|
| Salaried base | Face value of the documented monthly salary |
| Hourly, overtime, bonus, commission | Averaged over the documented history (24 months by default); a declining trend uses the lower period |
| Self-employed | Two-year average of net income plus non-cash add-backs (depreciation, depletion, amortisation, business use of home), the lower year when income is declining |
| Rental | Gross rents less the vacancy factor (25 %) |
| Fixed retirement, pension, annuity | Face value once continuance of at least 36 months is documented |

If the caller posts an `income_components` breakdown it is developed component by component; otherwise the file's already-averaged figure is used and the verification requirement becomes a stipulation.

## 2. Capacity, collateral and credit

```
PITIA           principal + interest + taxes + insurance + mortgage insurance + association dues
front-end DTI   PITIA / qualifying monthly income
back-end DTI    (PITIA + all other monthly obligations) / qualifying monthly income
reserves        verified liquid assets after cash to close, expressed in months of PITIA
residual income income - taxes - debt service - maintenance and utilities allowance
payment shock   proposed PITIA / current housing payment
LTV             loan amount / lesser of purchase price and appraised value
CLTV / HCLTV    LTV including subordinate liens / including undrawn lines of credit
```

Mortgage insurance is required above 80 % LTV, with coverage of 12 % to 85 %, 25 % to 90 %, 30 % to 95 % and 35 % above 95 %. Each program carries its own maximum LTV by occupancy and purpose, minimum credit score, allowed terms and post-bankruptcy waiting period (Chapter 7 and Chapter 13 tracked separately from the discharge date).

## 3. Ability to repay and qualified mortgage

* The eight ability-to-repay factors of **12 CFR 1026.43(c)(2)** are evaluated and reported individually, so a decline can point at the factor that failed.
* The **price-based General QM** threshold of **1026.43(e)(2)(vi)**: the APR may exceed the average prime offer rate by no more than 2.25 percentage points, with the wider tiers for small loans (3.50 points under 110,260 and 6.50 points under 66,156).
* The **points-and-fees cap** of **1026.43(e)(3)**, tiered by loan amount (3 % above 130,461, down to 8 % at the floor), with the bona fide discount point exclusion of **1026.32(b)(1)(i)(E)** (up to two points while the undiscounted rate stays within one point of the average prime offer rate).
* Loan terms over 360 months fall outside QM.

The APR is solved from the amortising cash flows including the finance charge, so the QM spread test uses a real APR rather than the note rate. Every threshold above is a `Settings` value and every number in the dataset is illustrative: refresh the thresholds from the current regulation and the published rate tables before any real use.

## 4. Pricing and decision

Pricing is a base rate by program and credit-score band, plus loan-level adjustments by score and LTV band and for cash-out, second-home and investment occupancy, less discount points, converted at the sheet factor and rounded up to the next eighth for mortgages.

| Decision | Meaning |
|---|---|
| `APPROVE` | Clean file inside every policy limit |
| `APPROVE_WITH_CONDITIONS` | Approvable subject to stipulations (verification, documentation, appraisal, payoff) |
| `COUNTER_OFFER` | The request fails a limit but a smaller loan fits: the engine solves for the largest amount that satisfies the policy DTI and LTV caps, rounded down to the counteroffer increment |
| `REFER` | Needs human judgement: missing data, a seeded data defect, or a borderline exception |
| `DECLINE` | A hard policy or regulatory failure |

Every non-approval carries ECOA-style principal reason codes with the evidence behind each one. Data defects are detected and reported rather than silently underwritten: stale verifications beyond 120 days, undisclosed debt (a credit-report payment exceeding the application by more than 100 or 15 %), appraisal variance beyond 10 %, down-payment mismatch, duplicate applications inside 60 days, missing credit score, a term the program does not allow, and inconsistent bankruptcy dates.

**Fair lending.** No protected-class attribute is read by the engine; the dataset does not carry any. Decisions are driven only by income, obligations, collateral, credit attributes and program policy, every decline names its specific principal reasons, and the response carries the adverse-action due date (30 days from application under ECOA). Underwriter overrides are recorded with the engine's original decision preserved alongside the override, so a reviewer can always see what the model said.

`DRY_RUN` mode changes nothing. `COMMIT` records the decision under a lock; a second commit on the same application returns 409. `request_id` makes the call idempotent, and reusing a key with a different payload is a 409.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `MORTGAGE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-mortgage-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `RENTAL_VACANCY_FACTOR_PCT` | `25.0` | Applied to gross rents |
| `VARIABLE_INCOME_MONTHS_REQUIRED` | `24` | History needed to average variable income |
| `OTHER_INCOME_CONTINUANCE_MONTHS` | `36` | Continuance needed for fixed income |
| `DOCUMENT_VALIDITY_DAYS` | `120` | Age at which a verification goes stale |
| `DUPLICATE_WINDOW_DAYS` | `60` | Window for duplicate-application detection |
| `APPRAISAL_VARIANCE_TOLERANCE_PCT` | `10.0` | Price versus appraised value |
| `UNDISCLOSED_DEBT_MIN_DELTA` / `_DELTA_PCT` | `100.00` / `15.0` | Credit report versus application |
| `EFFECTIVE_TAX_RATE_PCT` | `22.0` | Used for residual income |
| `MAINTENANCE_UTILITIES_MONTHLY` | `250.00` | Residual-income allowance |
| `PAYMENT_SHOCK_RATIO` | `2.0` | Proposed over current housing payment |
| `MI_COVERAGE_PCT_TO_85`, `_TO_90`, `_TO_95`, `_ABOVE_95` | `12` / `25` / `30` / `35` | Coverage by LTV band |
| `QM_PRICE_SPREAD_PCT`, `QM_PRICE_SPREAD_SMALL_PCT`, `QM_PRICE_SPREAD_VERY_SMALL_PCT` | `2.25` / `3.50` / `6.50` | APR over the average prime offer rate |
| `QM_POINTS_FEES_TIER1_PCT` through `TIER4_FLAT`, `QM_POINTS_FEES_FLOOR_PCT` | `3.0` down to `8.0` at the floor | Points-and-fees caps by loan size |
| `BONA_FIDE_DISCOUNT_POINTS_MAX` | `2.0` | Excludable discount points |
| `APOR_OVERRIDE_PCT` | unset | Pin the average prime offer rate for testing |
| `COUNTEROFFER_MIN_FRACTION` / `_INCREMENT` | `0.50` / `100` | Smallest counteroffer and rounding |
| `ADVERSE_ACTION_DAYS` | `30` | ECOA notice clock |
| `DATASET_PATH` | `./loan_applications.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-mortgage-key-change-me"

# Pending mortgages above 90 % LTV, worst back-end DTI first
curl -s -H "$KEY" "http://localhost:8000/api/v1/applications/pipeline?status=PENDING&product=MORTGAGE_30Y&min_ltv_pct=90&sort_by=back_dti"

# Everything held up by a data defect
curl -s -H "$KEY" "http://localhost:8000/api/v1/applications/pipeline?data_issue=UNDISCLOSED_DEBT&conditions_outstanding=true"

# Underwrite one file, posting the income breakdown (dry run)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/underwriting/decision -d '{
  "request_id": "7c3f1d20-9b4a-4e61-8f2c-5d6e7a8b9c01",
  "application_id": "APP-000042",
  "mode": "DRY_RUN",
  "income_components": {
    "salaried_base_monthly": "6250.00",
    "bonus_12m_total": "9000.00",
    "bonus_prior_12m_total": "7500.00",
    "rental_gross_monthly": "1800.00"
  }
}'
```

Query parameters for `GET /api/v1/applications/pipeline`:

* filters: `status`, `product`, `loan_purpose`, `occupancy`, `decision`, `score_band`, `min_credit_score`, `max_credit_score`, `min_ltv_pct`, `max_ltv_pct`, `min_back_dti_pct`, `max_back_dti_pct`, `min_age_days`, `max_age_days`, `max_turn_time_days`, `conditions_outstanding`, `has_exception`, `mortgage_insurance_required`, `data_issue`, `reason_code`, `qm_status`, `committed_only`;
* `sort_by`, `page`, `page_size` (up to 200).

Errors: 404 `APPLICATION_NOT_FOUND` or `PRODUCT_NOT_FOUND`; 409 `APPLICATION_ALREADY_DECISIONED`, `APPLICATION_NOT_PENDING` or `IDEMPOTENCY_KEY_REUSED`; 422 `DECISION_NOT_COMMITTABLE`, `OVERRIDE_NOT_PERMITTED`, `OVERRIDE_REDUNDANT`, `INVALID_RANGE` or `VALIDATION_ERROR`.

---

## 6. Data lifecycle

* Loan files are regulated records. ECOA (12 CFR 1002.12) requires 25 months for consumer credit applications, HMDA data has its own retention, and TILA/RESPA closing records are commonly kept five years or more. Keep the decision, its reason codes, the pricing inputs and the exact policy version together, so a decision can be reconstructed years later.
* Adverse-action notices must state the specific principal reasons, not a generic denial. The response's reason codes and evidence are designed to be the source for that notice.
* Credit-report data is protected under the Fair Credit Reporting Act: restrict permissible purpose, never retain the full report in application logs, and keep the credit-score factors separate from pricing exhaust.
* `synthetic_*` fields (the seeded true decision and the seeded data defects) exist only in the synthetic dataset for measuring agreement. The engine never reads them.

## 7. Production hardening

* Replace the static pricing sheet with a rate-sheet feed and lock management (lock expiry, extension fees, renegotiation), and source the average prime offer rate from the published FFIEC tables each week.
* Integrate automated underwriting (an agency AUS or an internal model) and store the findings alongside the manual result, reconciling disagreements rather than overwriting them.
* Verify income and assets through a verification service (payroll data, bank transaction data) instead of a posted income breakdown, and re-verify at closing to catch undisclosed debt.
* Run fair-lending monitoring on top of the stored decisions: disparate-impact testing on outcomes and pricing, exception tracking by underwriter, and periodic review of the override log.
* Persist applications and decisions in PostgreSQL with a policy-version column, and publish decision events so disclosure timing (TRID three-day rules) and adverse-action clocks are driven automatically.
