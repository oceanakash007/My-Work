# Payroll Calculation & Multi-State Withholding

A FastAPI + Pydantic v2 gross-to-net payroll engine for a multi-state employer. It prices each workweek under the FLSA, withholds federal income tax with the Publication 15-T percentage method and the post-2020 Form W-4, applies FICA against the year-to-date wage bases, sources wages to work states by hours worked with reciprocity and resident-state credits, enforces the IRC 402(g), HSA and dependent-care limits, applies garnishments in statutory priority against the Consumer Credit Protection Act disposable-earnings limits, and returns a pay stub in which every intermediate figure is shown. Every monetary value is a `Decimal` rounded half-up to the cent, and every stub reconciles exactly.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `payroll_employees.json`: the `tax_tables` reference section, four pay groups, and 500 employees with W-4 data, deductions, garnishments, year-to-date accumulators and a timecard. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

> **The tax tables in the dataset are illustrative.** They are shaped like the real ones but are not the published figures for any tax year. Refresh federal brackets and the Step 2 deduction amounts from IRS Publication 15-T Worksheet 1A, FICA and FUTA from Publication 15 (Circular E), group-term-life Table I from Publication 15-B, levy exempt amounts from Publication 1494, and every state and local table from that jurisdiction's own withholding guide, every year.

---

## 1. Fair Labor Standards Act: the regular rate of pay

Each workweek is priced on its own (29 CFR 778.104). Holiday and paid-leave hours are excluded from both the numerator and the denominator because they are not hours worked (29 CFR 778.218).

```
hours worked          sum of the hours on every timecard segment in the week
straight-time pay     sum(segment hours x segment pay rate), or the week's share of salary
                      for salaried employees (annual / periods per year / weeks in period)
base numerator        sum(segment hours x FLSA base rate) + piece earnings + commission
                      (+ the minimum-wage top-up for non-tipped employees)
weighted-average      base numerator / hours worked                      (29 CFR 778.115)
regular rate RR       (base numerator + shift differentials
                       + non-discretionary bonus) / hours worked          (29 CFR 778.109)
FLSA premium          0.5 x RR x (overtime hours + double-time hours)     (29 CFR 778.110)
contractual premium   0.5 x weighted-average x overtime hours
                      + 1.0 x weighted-average x double-time hours
premium paid          max(FLSA premium, contractual premium)
```

* A **non-discretionary bonus** (production, attendance, shift-completion) is part of the regular rate and so raises the overtime premium; a **discretionary bonus** passed on the request is not, and is withheld at the supplemental flat rate instead.
* **Shift differentials** are in the regular rate for the hours they cover.
* **Multi-rate weeks** use the weighted-average method: the `flsa_base_rate` of each segment is averaged by hours, and the premium is half that average unless the FLSA half-time figure is higher.
* **Tipped employees** are paid the state cash wage, and the FLSA base rate for the regular rate is the applicable minimum wage, which is the cash wage plus the tip credit claimed (29 CFR 531.60).
* **Minimum-wage top-up.** For every non-exempt employee the engine checks `cash wages + differentials + bonus + piece + commission + reported tips` against `sum(segment hours x that state's minimum wage)`. A shortfall is paid as `minimum_wage_makeup` and flagged `TIP_CREDIT_MAKEUP` (tipped) or `MINIMUM_WAGE_MAKEUP`.
* Reported tips are taxable wages, so they are added to gross and then deducted post-tax as `TIPS_RECEIVED_IN_CASH`, since the employee already holds the money.

## 2. Pre-tax deductions, in order, with the limits enforced

| Order | Code | Reduces FIT | Reduces FICA / FUTA / SUTA | Reduces state wages | Limit |
|---|---|---|---|---|---|
| 1 | `SEC125_MEDICAL` | yes | yes | where the state exempts Section 125 | gross pay |
| 2 | `SEC125_DEPENDENT_CARE` | yes | yes | where the state exempts Section 125 | annual dependent-care FSA limit |
| 3 | `HSA` | yes | yes | where the state exempts HSA deferrals | self-only or family limit, plus the age-55 catch-up |
| 4 | `TRADITIONAL_401K` | yes | **no** | only where the state exempts elective deferrals | IRC 402(g) plus the age-50 catch-up, shared with Roth |

The 402(g) limit is applied to traditional and Roth deferrals together against the year-to-date figures: the traditional deferral is funded first, then Roth with whatever room is left. Being capped sets `DEFERRAL_LIMIT_CAPPED`. Two of the states in the dataset do not exempt elective deferrals when they are made, so their state taxable wages are higher than the federal ones.

**Imputed income.** Employer-provided group-term life above the excludable coverage is imputed with the Publication 15-B Table I rate for the employee's attained age: `(coverage - excludable) / 1000 x Table I rate x 12 / periods per year`. It is in gross and in both the FIT and the FICA bases, and is offset post-tax as `IMPUTED_GTL_OFFSET` because no cash changes hands.

## 3. Federal withholding (Publication 15-T Worksheet 1A)

```
1  annual wage      = period taxable wages x pay periods per year
2                   + Form W-4 Step 4(a) other income
3                   - Form W-4 Step 4(b) deductions
4                   - the Step 2 "unchecked" deduction, unless Step 2(c) is checked
5  adjusted annual  = max(0, lines 1 to 4)
6  tentative annual = percentage-method bracket lookup, using the Step 2 checkbox
                      schedule (every threshold halved) when 2(c) is checked
7                   - Form W-4 Step 3 dependent credits, floored at zero
8  withholding      = line 7 / pay periods per year + Step 4(c) extra withholding
```

| Tax | Rule |
|---|---|
| Social Security | rate x `min(FICA taxable wages, wage base - year-to-date Social Security wages)`; the base is never exceeded |
| Medicare | rate x FICA taxable wages |
| Additional Medicare | rate x the part of year-to-date plus current Medicare wages above the threshold, counting only the part not already taxed |
| Supplemental | the flat rate on a discretionary bonus, or the mandatory top rate once year-to-date supplemental wages pass the threshold |

## 4. Multi-state and local withholding

Wages are sourced to work states by the hours worked in each state in the period. The resident state's taxable wages are apportioned with a largest-remainder split so the parts sum exactly to the whole.

```
for each work state S:
    reciprocity(S, residence) and a nonresident certificate on file  ->  withhold nothing in S
    otherwise                                                        ->  withhold S's tax on S's wages
for each work state S != residence (when the resident state taxes income):
    resident tax on S's wages, less a credit for the tax paid to S, floored at zero
```

`sourcing` on every row and stub is one of:

* `SINGLE_STATE`: one work state, equal to the resident state;
* `MULTI_STATE`: hours in two or more states;
* `RECIPROCITY_RESIDENCE`: one work state, a reciprocity agreement and a certificate on file, so only the resident state withholds;
* `WORK_STATE_WITH_RESIDENT_CREDIT`: one work state, no agreement, so the work state withholds and the resident state takes a credit.

Bracketed states are annualised with the certificate's allowances; flat states apply the rate directly; a state with no income tax withholds nothing. A missing certificate is withheld as single with zero allowances and flagged `MISSING_STATE_CERTIFICATE`. Local wage taxes use the resident or nonresident rate for the hours worked in that jurisdiction, and a resident locality that is not also a work locality gets the resident rate less a credit for the nonresident local tax paid.

## 5. Garnishments (Consumer Credit Protection Act, 15 U.S.C. 1673)

```
disposable earnings = gross - every legally required withholding
                      (FIT, supplemental FIT, OASDI, Medicare, Additional Medicare, state, local)
support cap         = 50 % of disposable when another family is supported, otherwise 60 %,
                      plus 5 points when arrears are 12 weeks or more
creditor cap        = min(25 % of disposable, disposable - 30 x federal minimum wage x weeks)
student-loan cap    = 15 % of disposable (administrative wage garnishment)
levy cap            = disposable - the Publication 1494 exempt amount
                      (filing-status standard + per-dependent amount) / pay periods
```

Orders are applied in statutory priority -- child support, federal tax levy, student loan, creditor -- each against its own cap, against the aggregate Title III cap, and against the cash actually left in the cheque. A federal tax levy is not a Title III garnishment, so it is limited only by the exempt amount and the available cash. Each line reports `requested`, `statutory_limit`, `withheld` and `limited_by` (`ORDER_AMOUNT`, `CCPA_SUPPORT_CAP_*`, `CCPA_25_PERCENT_OR_30X_MINIMUM_WAGE`, `AWG_15_PERCENT`, `IRS_PUB1494_EXEMPT_AMOUNT` or `NET_PAY_AVAILABLE`).

**Net pay floor.** With `ENFORCE_NET_PAY_FLOOR` on, voluntary post-tax deductions and then garnishments are trimmed so the cheque never goes negative, and the stub is flagged `NEGATIVE_NET_RISK`.

## 6. Employer side and the reconciliation identities

```
match                  = min(actual deferral, compensation x match cap %) x match rate
employer OASDI         = rate x the same wages the employee was taxed on
employer Medicare      = rate x FICA taxable wages (no additional rate)
FUTA                   = rate x min(FICA taxable wages, FUTA base - year-to-date FUTA wages)
state unemployment     = per state, rate x min(that state's wages, base - year-to-date)
employer total         = match + OASDI + Medicare + FUTA + SUTA + health premium
total cost             = gross + employer total
```

Every stub satisfies, exactly, to the cent:

```
gross - pre-tax - taxes - post-tax - garnishments = net pay
sum(tax lines)         = FIT + supplemental + OASDI + Medicare + Additional + state + local
employer total         = the sum of its six parts
disposable earnings    = gross - total employee taxes
```

`balanced` on every row and stub is the engine asserting this itself.

## 7. Two-phase run and accumulators

`POST /api/v1/payroll/run` takes `mode`:

* `PREVIEW` changes nothing. Run it as often as you like.
* `COMMIT` recalculates and then advances each employee's year-to-date accumulators (gross, federal taxable, Social Security and Medicare wages, every tax, deferrals, HSA, dependent care, FUTA and per-state SUTA wages, periods paid) under one `threading.RLock()`, all-or-nothing, and records the `(employee, period end)` pair. A second `COMMIT` of the same period for any of those employees is a `409 PERIOD_ALREADY_COMMITTED`.

`request_id` makes the call idempotent: a replay returns the cached response with `idempotent_replay: true`, and the same key with a different payload is a `409 IDEMPOTENCY_KEY_REUSED`.

---

## 8. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `PAYROLL_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-payroll-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_EMPLOYEES_PER_RUN` | `250` | Employees in one `run` call; above it, `413` |
| `OVERTIME_THRESHOLD_HOURS` | `40` | Hours per workweek above which premium hours are expected |
| `WAGE_BASE_WARNING_FRACTION` | `0.90` | Year-to-date share of the Social Security base that raises `APPROACHING_SS_WAGE_BASE` |
| `CCPA_CREDITOR_FRACTION` | `0.25` | Title III creditor-garnishment share of disposable earnings |
| `CCPA_STUDENT_LOAN_FRACTION` | `0.15` | Administrative wage-garnishment share |
| `CCPA_MINIMUM_WAGE_MULTIPLE` | `30` | Weekly hours of federal minimum wage protected from creditor orders |
| `ENFORCE_NET_PAY_FLOOR` | `true` | Trim voluntary post-tax deductions rather than issue a negative cheque |
| `IDEMPOTENCY_CACHE_SIZE` | `50000` | Cached `request_id` responses |
| `DATASET_PATH` | `./payroll_employees.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Generate the dataset on boot if it is missing |

### Examples

```bash
KEY="X-API-Key: dev-payroll-key-change-me"

# Register: everyone working outside their resident state, highest state tax first
curl -s -H "$KEY" "http://localhost:8000/api/v1/payroll/employees?cross_border_only=true&sort_by=state_tax&page_size=20"

# Register: hourly employees whose elective deferral hit the 402(g) limit
curl -s -H "$KEY" "http://localhost:8000/api/v1/payroll/employees?flag=DEFERRAL_LIMIT_CAPPED&pay_basis=HOURLY"

# Preview the weekly pay group
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/payroll/run -d '{
  "request_id": "7c1f3b6e-5d24-4a19-9f0b-2e8d41c67a53",
  "mode": "PREVIEW",
  "pay_group_id": "PG-WEEKLY"
}'

# Commit three employees with a 1,500.00 discretionary bonus at the supplemental flat rate
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/payroll/run -d '{
  "request_id": "9b2d8f41-6c07-4ad3-8e55-1f3a79b0c284",
  "mode": "COMMIT",
  "employee_ids": ["EMP-00001", "EMP-00002", "EMP-00003"],
  "discretionary_bonus": "1500.00",
  "memo": "Q3 spot award"
}'
```

Query parameters for `GET /api/v1/payroll/employees`:

* filters: `employee_id`, `state` (repeatable, matches work or resident state), `work_state` (repeatable), `residence_state`, `pay_group_id` (repeatable), `pay_basis` (repeatable), `flsa_status`, `department` (repeatable), `flag` (repeatable), `flag_free`, `cross_border_only`, `with_garnishment`, `min_gross`;
* `sort_by`: `gross` (the default), `net`, `state_tax`, `employer_cost`, `ytd_gross` or `employee_id`;
* paging: `page`, `page_size` (up to 200).

The response summary carries headcount by work state and pay basis, total gross, employee taxes, net, employer burden and total cost of employment, the number of employees already at the Social Security wage base, the limit-capped counts, every flag count, and `unbalanced_paystubs` (which must always be zero).

Error codes: `401 API_KEY_MISSING` / `API_KEY_INVALID`, `404 EMPLOYEE_NOT_FOUND` / `PAY_GROUP_NOT_FOUND` / `NO_EMPLOYEES`, `409 PERIOD_ALREADY_COMMITTED` / `IDEMPOTENCY_KEY_REUSED`, `413 TOO_MANY_EMPLOYEES`, `422 VALIDATION_ERROR` / `MIXED_PAY_GROUPS`, `429 RATE_LIMITED`.

---

## 9. Data lifecycle

* Payroll records (hours, wages, withholding) must be kept four years after the tax is due or paid under 26 CFR 31.6001-1, and three years under FLSA 29 CFR 516.2 for the payroll register with two years for the time records behind it. Keep the longer period.
* Garnishment orders and the amounts withheld belong with the order, kept for the life of the order plus the limitation period; child-support remittance detail goes to the state disbursement unit, never to the creditor.
* Form W-4 and state certificates are kept for four years after the last return on which they were used, and are personal tax data: restrict them to payroll operations and log every read.
* Social Security numbers are not in this dataset at all, and should not be in a payroll API response. Key on the employee id and expose the last four digits only where a statutory form requires it.
* `synthetic_scenario` exists only in the synthetic dataset so tests can measure whether the engine catches wage-base crossovers, limit hits, reciprocity, tip shortfalls and garnishment caps. The engine never reads it, and the request model rejects it outright.

## 10. Production hardening

* Replace the in-process accumulators with a ledger: an append-only `payroll_transaction` table in PostgreSQL, year-to-date figures derived by a materialised sum per employee and tax year, and the `(employee, period)` commit guard as a unique index so a double commit fails in the database rather than in a lock held by one process.
* Source the tax tables from a versioned, effective-dated table service (one row per jurisdiction per effective date) rather than the dataset, and pin every calculation to the table version it used so a stub can be reproduced years later during an audit.
* Treat the engine as a deterministic function of (employee snapshot, tables version, timecard) and store the snapshot with the stub. Retroactive rate changes then become a replay plus a true-up, not an in-place edit.
* Add the reciprocity and local-tax edge cases a real multi-state employer hits: courtesy withholding, work-from-home days sourced to the residence, per-diem and relocation treatment, state-specific supplemental rates, and the state disability and paid-family-leave taxes (which this engine does not model at all).
* Reconcile every committed run against Form 941, the state returns and the general ledger on the day of the deposit, and alert on any variance greater than a cent per employee; wire the deposit liability into the EFTPS and state payment schedules with their semi-weekly and monthly deposit rules.
