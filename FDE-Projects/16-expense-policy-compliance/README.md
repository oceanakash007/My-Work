# Employee Expense Policy Compliance

A FastAPI + Pydantic v2 rule engine that audits employee expense reports against a travel and expense (T&E) policy before reimbursement. It catches the problems a finance team actually chases (over-cap hotels, per-diem overruns, missing receipts, bars and casinos, duplicate and shared-meal double claims, split charges, threshold hugging, self-approval) and turns each report into a decision with exact reimbursable, disallowed and held amounts.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `expense_reports.json`: the policy (18 cities with lodging caps and M&IE rates), FX rates, 120 fictional employees and 500 expense reports (about 4,000 lines). About 35 % of reports carry seeded violations as ground truth. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Rules

Each line is converted to USD with the policy FX table before any rule runs.

| Code | Severity | Rule | Effect |
|---|---|---|---|
| `FUTURE_DATED` | CRITICAL | Expense date after the submission date | Disallow the line |
| `BLOCKED_MCC` | CRITICAL | MCC 5813 bars, 5921 liquor stores, 7995 gambling, 7273, 5993 | Disallow the line |
| `DUPLICATE` | CRITICAL | Same merchant (normalised), date, currency and amount already claimed by this employee, in any earlier report or earlier in this report | Disallow the line |
| `SELF_APPROVAL` | CRITICAL | Approver is the claimant | Report rejected |
| `SHARED_MEAL_DUPLICATE` / `CROSS_EMPLOYEE_DUPLICATE` | HIGH | The same charge already claimed by a colleague (subscriptions and mileage are excluded) | Disallow the line |
| `MISSING_RECEIPT` | HIGH | USD amount at or above the receipt threshold (75) with no receipt | Hold the line |
| `SPLIT_TRANSACTION` | HIGH | Two or more charges at one merchant on one day, each under the threshold, together at or above it | Hold the lines if any receipt is missing |
| `LATE_SUBMISSION` | HIGH | More than 60 days after the expense (travel lines count from the trip end date) | Flag. Under an IRS accountable plan the reimbursement becomes taxable wages; reported as `taxable_if_paid_usd` |
| `APPROVER_SUBORDINATE`, `UNKNOWN_APPROVER`, `APPROVER_INACTIVE`, `EMPLOYEE_INACTIVE` | HIGH | Approval-chain integrity | Finance review |
| `LODGING_WITHOUT_TRIP`, `MEALS_WITHOUT_TRIP` | HIGH | Travel spend on a report with no trip | Disallow the line |
| `OVER_LODGING_CAP` | WARN, or HIGH above 150 % of cap | Nightly rate above the city cap plus 10 % tolerance | Disallow the excess |
| `MIE_EXCEEDED` | WARN | A day's travel meals above the city M&IE (75 % on the first and last travel days) | Disallow the excess, largest meal first |
| `CLIENT_MEAL_PER_PERSON` | WARN | Over 120 USD per attendee | Disallow the excess |
| `CABIN_CLASS` | HIGH (WARN for premium economy) | Premium economy needs 4 h or more; business needs 8 h or more, or 6 h or more at grade M1 and above; first class is never allowed | Disallow the estimated difference from economy (fare ÷ 1.6, 3 or 5) |
| `MILEAGE_RATE_EXCEEDED` | WARN | Claimed amount above miles × 0.70 USD | Disallow the excess |
| `OUTSIDE_TRIP_DATES` | WARN | Travel meals outside the trip (treated as personal and disallowed), lodging outside start to end + 1, ground transport outside ±1 day | |
| `WEEKEND_NON_TRAVEL` | WARN | Client meals, supplies, rides or mileage on a weekend outside a trip | Needs a business justification |
| `LATE_BOOKING` | WARN | Flight booked fewer than 7 days (domestic) or 14 days (international) ahead | |
| `THRESHOLD_HUGGING` | WARN | At least 3 unreceipted charges between 90 % and 100 % of the threshold within 90 days, counting the employee's history | |
| `CLIENT_MEAL_NO_GUESTS` | WARN | Client meal with a single attendee | |
| `AIRFARE_WITHOUT_TRIP` | WARN | | |
| `ROUND_AMOUNT` | INFO | Unreceipted multiple of 10 at or above 50 USD | |

### Decisions

| Decision | When |
|---|---|
| `REJECT_ESCALATE` | Any CRITICAL violation |
| `RETURN_TO_EMPLOYEE` | Any held amount (receipt needed) |
| `APPROVE_PARTIAL` | Some amount disallowed |
| `APPROVE_WITH_WARNINGS` | Only WARN or HIGH flags, with nothing disallowed |
| `APPROVE` | Clean, or INFO only |

**Risk score.** Each violation adds a severity weight (CRITICAL 40, HIGH 20, WARN 8, INFO 2), plus 10 when the report total is above 5,000 USD, capped at 100.

**Finance review.** `requires_finance_review` is set when the total is above 5,000 USD, the risk score is 50 or more, or there is any approval-chain issue.

**Line statuses.** Each line ends `APPROVED`, `REDUCED`, `HELD` or `REJECTED`. The report always satisfies `claimed = reimbursable + disallowed + held`.

**History.** Every stored report is audited in submission order at boot, so duplicate and threshold-hugging checks see the full history. `SUBMIT` adds the new report to that history; `PREVIEW` audits without recording anything.

---

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `EXPENSE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-expense-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `FINANCE_REVIEW_AMOUNT_USD` | `5000.00` | |
| `FINANCE_REVIEW_RISK_SCORE` | `50` | |
| `HUGGING_BAND_FRACTION` | `0.9` | Lower edge of the threshold-hugging band |
| `HUGGING_MIN_OCCURRENCES` | `3` | |
| `HUGGING_LOOKBACK_DAYS` | `90` | |
| `GROUND_TRANSPORT_TRIP_SLACK_DAYS` | `1` | |
| `DATASET_PATH` | `./expense_reports.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

Policy values (receipt threshold, mileage rate, caps, cabin rules, blocked MCCs, city table) are stored in the dataset's `policy` section, so finance can version them separately from the code.

The mileage rate of 0.70 USD/mile is the IRS 2025 business rate. Update it each January.

### Examples

```bash
KEY="X-API-Key: dev-expense-key-change-me"

# Highest-risk reports needing finance review
curl -s -H "$KEY" "http://localhost:8000/api/v1/expenses/violations?finance_review_only=true&sort_by=risk"

# Duplicate claims with line detail
curl -s -H "$KEY" "http://localhost:8000/api/v1/expenses/violations?code=DUPLICATE&code=SHARED_MEAL_DUPLICATE&include_lines=true"

# Preview a report before it is filed
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/expenses/audit -d '{
  "idempotency_key": "0b7f5c1e-3a2d-4e8f-9c6b-1d2e3f4a5b6c",
  "mode": "PREVIEW",
  "report": {
    "report_id": "EXP-2026-10-0042",
    "employee_id": "EMP-1001",
    "approver_id": "EMP-1005",
    "submitted_at": "2026-10-10T16:30:00-05:00",
    "purpose": "Customer QBR",
    "trip": {"destination": "Chicago, IL", "start_date": "2026-10-05", "end_date": "2026-10-07", "purpose": "QBR"},
    "lines": [
      {"line_id": "L1", "date": "2026-09-28", "category": "AIRFARE", "merchant": "United Airlines", "mcc": "4511",
       "amount": "412.30", "currency": "USD", "receipt_attached": true, "payment_method": "CORPORATE_CARD",
       "cabin": "ECONOMY", "flight_hours": 2.4, "booked_days_ahead": 7},
      {"line_id": "L2", "date": "2026-10-07", "category": "LODGING", "merchant": "Hyatt Regency", "mcc": "7011",
       "amount": "438.00", "currency": "USD", "receipt_attached": true, "payment_method": "CORPORATE_CARD", "nights": 2},
      {"line_id": "L3", "date": "2026-10-06", "category": "MEALS_TRAVEL", "merchant": "Green Leaf Cafe", "mcc": "5812",
       "amount": "38.60", "currency": "USD", "receipt_attached": false, "payment_method": "PERSONAL"}
    ]
  }
}'
```

Query parameters for `GET /api/v1/expenses/violations`:

* filters: `employee_id`, `department`, `decision` (repeatable), `code` (repeatable), `min_severity` (default `WARN`), `submitted_from`, `submitted_to`, `min_risk`, `finance_review_only`;
* `include_lines`: include per-line results;
* `sort_by`: `risk`, `disallowed`, `claimed` or `submitted_at`;
* paging: `page`, `page_size`.

The summary has counts by decision and violation code, claimed, disallowed and held totals, and the five employees with the most money at risk.

`POST /api/v1/expenses/audit` errors:

* 404 `EMPLOYEE_NOT_FOUND`;
* 422 `UNSUPPORTED_CURRENCY`, `UNKNOWN_CITY` or `SUBMITTED_IN_FUTURE`;
* 409 `REPORT_EXISTS` (on `SUBMIT`) or `IDEMPOTENCY_KEY_REUSED` (the same key with a different payload);
* 422 `VALIDATION_ERROR` for a missing category field (for example lodging without `nights`), duplicate line ids, or a naive `submitted_at`.

---

## 3. Data lifecycle

* Expense reports, receipts and approvals are tax records. In the US, keep them at least 3 years after filing (IRS guidance; 7 years is common practice). Local rules differ elsewhere: for example, 6 years in the UK and 10 years in Germany.
* Attendee names on client meals are personal data of third parties. Collect only what tax substantiation requires (who, business purpose, relationship).
* Card numbers never enter this service. Corporate card feeds should carry only a token and the last four digits.
* `synthetic_violations` exists only in the synthetic dataset, for measuring detection. The engine never reads it.

## 4. Production hardening

* Ingest corporate card transactions directly (Visa VCF or Mastercard CDF feeds) and match them to report lines, so duplicates and personal spend are caught at the transaction level.
* OCR receipts, and compare the receipt total, date and merchant with the claimed line. Hash receipt images to catch the same receipt being reused.
* Load the GSA per-diem API (and the State Department rates for foreign cities) monthly instead of a static city table, keyed by ZIP code and month for seasonal rates.
* Store reports in PostgreSQL with a unique index on `(employee_id, merchant_norm, date, currency, amount)` as a second line of defence against duplicates, and keep audit results as immutable versions.
* Feed confirmed violations back into a supervised anomaly model for patterns the rules miss, such as unusual merchants for a role or mileage inconsistent with calendar locations.
