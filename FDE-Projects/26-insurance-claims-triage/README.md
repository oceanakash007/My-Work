# P&C Insurance Claims Triage

A FastAPI + Pydantic v2 first-notice-of-loss (FNOL) triage engine for personal auto and HO-3 homeowners business. For every claim it verifies coverage against the policy as it stood on the loss date, develops the initial estimate into an ultimate severity, computes the payable indemnity net of coinsurance, the per-occurrence deductible and every applicable limit, sets indemnity and expense reserves, scores an explainable table of fraud red flags against an SIU referral threshold, estimates subrogation recovery, and routes the claim to straight-through payment, an adjuster with the right licence and capacity, SIU, or a human-reviewed coverage denial.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `pc_claims.json`: 449 policies, 31 adjusters, 5 catastrophe events, per-state fair-claims rules and 500 FNOL records across 10 states, with labelled fraud, severity and coverage-issue ground truth. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

## 1. Coverage verification

Four tests run in order; the first failure blocks every exposure on the occurrence.

* **Policy on file** — the cited policy number resolves, else `POLICY_NOT_FOUND` (unroutable until the FNOL is matched).
* **Line match** — the policy line equals the claim line, else `LINE_MISMATCH`.
* **In force on the loss date** — `inception <= loss < expiry` and no cancellation on or before the loss, else `NOT_YET_IN_FORCE`, `NOT_IN_FORCE_EXPIRED` or `NOT_IN_FORCE_CANCELLED` (with the reason, e.g. non-payment).
* **Peril not excluded** — `loss_type` is not in the policy's exclusions (HO-3 excludes `FLOOD` and `EARTH_MOVEMENT`), else `PERIL_EXCLUDED`.

Each estimate component is then mapped to the coverage part that would pay it, and any component whose coverage was never purchased is reported on its own line: `VEHICLE` to `COLL`, `COMP` or `UMPD`; `THIRD_PARTY_PROPERTY` to auto `PD`; `BODILY_INJURY` to `BI`, `UM`, `MEDPAY` or `COV_E`; `DWELLING`, `OTHER_STRUCTURES`, `CONTENTS` and `ALE` to Coverage A, B, C and D. The claim is `COVERED` when every exposure maps to a purchased coverage, `PARTIAL` when some do (commonly an injury on a policy carrying no Medical Payments) and `NOT_COVERED` when none do.

## 2. Severity, deductible and reserves

```
developed loss   estimate x development factor (COLLISION 1.15, FIRE 1.25, WATER_DAMAGE / LIABILITY 1.20,
                 WIND_HAIL / UM 1.15, COMP_ANIMAL 1.12, THEFT 1.05, glass and vehicle theft 1.00)
total loss       vehicle estimate >= 75 % of actual cash value -> paid at ACV, not at the repair estimate
injury           per injured person MINOR 6,000 / MODERATE 25,000 / SEVERE 100,000, capped per person at
                 the coverage limit and then at the per-accident limit
coinsurance      f = min(1, Coverage A / (80 % x dwelling replacement cost)), applied to the dwelling only
deductible       one per occurrence, consumed once across the property exposures: the all-other-perils
                 deductible, or the wind/hail percentage of Coverage A in wind-exposed states
payable (part)   min(limit, max(0, developed x f - remaining deductible))
reserve          indemnity = net payable; expense (ALAE) = max(250, 10 % of indemnity), +2,500 on an SIU
                 referral; a no-coverage denial reserves expense only
```

Every exposure splits exactly, to the cent: `developed_loss = uncovered_loss + coinsurance_reduction + deductible_applied + limit_reduction + net_payable`, and the claim totals are the sums of those parts. A payable amount can never exceed the stated limit and the occurrence deductible is never applied twice. Measured against the generator's seeded ultimate loss, the developed severity lands in the correct band for 92 % of claims and within one band for 100 %, with an estimate/ultimate ratio of 1.00 median (p10 0.82, p90 1.26).

## 3. Fraud red flags

Weights follow the NAIC and Coalition Against Insurance Fraud indicator lists; a carrier recalibrates them against its own SIU disposition history. The score is the capped sum, and a score at or above `SIU_REFERRAL_SCORE` (40) means referral.

| Indicator | Points | Fires when |
|---|---|---|
| `LOSS_AFTER_REPORT_DATE` | 40 | The loss date is later than the FNOL report date — physically impossible |
| `SHARED_CONTACT_RING` | 40 | The contact phone or address appears on claims under 2 or more other policies |
| `POLICE_REPORT_PREDATES_LOSS` | 35 | The police report is dated before the loss |
| `THEFT_NO_POLICE_REPORT` | 30 | Vehicle or contents theft with no police report number |
| `CAT_EVENT_MISMATCH` | 30 | The cited CAT code covers other states, another period (3 days' slack) or another peril |
| `LOSS_SOON_AFTER_INCEPTION` | 25 | The loss falls within 30 days of inception |
| `VERY_LATE_REPORTING` | 25 | Reported more than 90 days after the loss |
| `SHARED_CONTACT` | 25 | The contact detail appears on a claim under exactly one other policy |
| `LATE_REPORTING` | 20 | Reported more than 30 days after the loss |
| `FREQUENT_PRIOR_CLAIMS` | 20 | 3 or more prior claims in 36 months plus earlier claims on the policy this year |
| `LOSS_NEAR_LIMIT` | 20 | A component estimate is at least 90 % of the limit that would pay it |
| `NO_PHOTOS_HIGH_ESTIMATE` | 10 | No photographs on an estimate of 5,000 or more |

Each indicator returns the evidence string an SIU analyst needs to act on it, so a referral is explainable and contestable. On the 500-record dataset: **100 % recall (79/79 seeded fraud claims referred)** with **1 false positive in 421 clean claims (0.24 %)** — a legitimate loss 11 days after inception that was also reported 39 days late, a claim a human should look at anyway. All four seeded coverage issues are caught 100 % of the time (11 not-in-force, 10 excluded peril, 3 coverage not purchased, 3 unknown policy) and no clean claim is routed to denial.

## 4. Subrogation and routing

Recovery is pursued on first-party payments only (`COLL`, `COMP`, `UMPD`, `MEDPAY`, `UM`, `COV_A` to `COV_D`), never on a liability claim where the insured is the at-fault party. Fault must be at least `SUBROGATION_MIN_FAULT_PCT` (50 %) and the at-fault party identified; otherwise the reason says why no file is opened.

```
recovery estimate         (net paid + deductible applied) x third-party fault %
insured deductible share  deductible applied x third-party fault %   reimbursed first out of any recovery
```

Paying the insured's deductible share back before the carrier retains anything is the "made whole" rule most states apply to subrogation recoveries. Routing then takes the first matching rule:

1. `POLICY_NOT_FOUND` — no route; the FNOL must be matched to a policy first (the POST returns 404).
2. `DENY_NO_COVERAGE` — coverage verified `NOT_COVERED`. Always `human_review_required`: the engine states a provisional position and a licensed adjuster must issue the written denial citing the policy provision.
3. `SIU_REFERRAL` — fraud score at or above the threshold.
4. `FAST_TRACK_PAY` — covered, no red flags, developed loss at or below 5,000, no injuries, no third-party liability, photographs present, not a total loss.
5. `ASSIGN_ADJUSTER` — everything else; `fast_track.blockers` lists exactly which conditions failed.

Required skills are `SIU` for a referral, `PROPERTY` for homeowners, `AUTO_BI` when anyone is injured and `AUTO_PD` otherwise, plus `CAT` when the claim matches a declared catastrophe event. Selection takes the licensed, non-saturated adjuster with the lowest caseload utilisation, preferring one whose settlement authority covers the reserve; when none has the authority the claim is still assigned and `authority_escalation_required` is set for a manager. Per-state fair-claims deadlines (acknowledge, decide) are reported on every claim.

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `CLAIMS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-claims-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` / `RATE_LIMIT_PER_MINUTE` | `true` / `1200` | Per API key |
| `CORS_ORIGINS` / `IDEMPOTENCY_CACHE_SIZE` | `["*"]` / `50000` | Narrow the origins in production |
| `SIU_REFERRAL_SCORE` / `FAST_TRACK_MAX_SEVERITY` | `40` / `5000.00` | SIU threshold; developed-loss ceiling for straight-through payment |
| `EARLY_LOSS_DAYS` / `LATE_REPORT_DAYS` / `VERY_LATE_REPORT_DAYS` | `30` / `30` / `90` | Days after inception that count as early; report lag counted as late and very late |
| `PRIOR_CLAIMS_THRESHOLD` / `NEAR_LIMIT_FRACTION` | `3` / `0.90` | Claim-frequency and near-limit flag thresholds |
| `SHARED_CONTACT_WINDOW_DAYS` / `NO_PHOTO_ESTIMATE` | `365` / `5000.00` | Contact-matching window; estimate above which missing photos flag |
| `CAT_WINDOW_SLACK_DAYS` / `TOTAL_LOSS_THRESHOLD` | `3` / `0.75` | Slack around a CAT date window; estimate / ACV ratio for a total loss |
| `ALAE_PCT` / `MIN_EXPENSE_RESERVE` / `SIU_EXPENSE_RESERVE` | `0.10` / `250.00` / `2500.00` | Expense reserve as a fraction of indemnity, its floor, and the SIU add-on |
| `SUBROGATION_MIN_FAULT_PCT` | `50` | Third-party fault needed to open a subrogation file |
| `INJURY_MINOR` / `INJURY_MODERATE` / `INJURY_SEVERE` | `6000.00` / `25000.00` / `100000.00` | Per-person injury severity table |
| `DEFAULT_ACKNOWLEDGE_DAYS` / `DEFAULT_DECISION_DAYS` | `15` / `40` | Used when the loss state has no rule on file |
| `DATASET_PATH` / `AUTO_GENERATE_DATASET` | `./pc_claims.json` / `true` | Generate the dataset on boot if it is missing |

```bash
KEY="X-API-Key: dev-claims-key-change-me"

# New claims at or above the SIU threshold, highest score first
curl -s -H "$KEY" "http://localhost:8000/api/v1/claims/queue?status=NEW&min_fraud_score=40&sort_by=fraud_score&page_size=20"

# Preview the engine's recommendation for one claim (no state change)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/claims/adjudicate -d '{
  "idempotency_key": "9f1c2d3e-4a5b-4c6d-8e7f-0a1b2c3d4e5f",
  "claim_id": "CLM-26-000212",
  "mode": "PREVIEW"
}'

# Commit an SIU referral; the engine picks a licensed investigator with capacity
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/claims/adjudicate -d '{
  "idempotency_key": "3b7e5a21-6c8d-4e9f-a0b1-c2d3e4f50617",
  "claim_id": "CLM-26-000212",
  "mode": "COMMIT",
  "route": "SIU_REFERRAL",
  "note": "Theft reported months after the loss with no police report, on a policy weeks old."
}'
```

Query parameters for `GET /api/v1/claims/queue`:

* filters: `status` (repeatable), `line`, `state`, `route` (repeatable), `min_fraud_score`, `max_fraud_score`, `severity_band` (repeatable), `cat_code`, `coverage_status`, `indicator`, `subrogation_only`, `fast_track_eligible`, `adjuster_id`, `reported_from`, `reported_to`, `include_exposures`;
* `sort_by`: `fraud_score` (the default), `reserve`, `severity`, `reported_at` or `decision_due`; paging: `page`, `page_size` (up to 200).

The response `summary` carries counts by route, status, severity band and coverage status, CAT and fraud-indicator histograms, recommended versus committed SIU referrals, outstanding reserve and indemnity totals, fast-track amounts paid, subrogation recovery potential, acknowledgement and decision overdue counts, the mean fraud score and the five busiest adjusters. `POST /api/v1/claims/adjudicate` is idempotent on `idempotency_key`: a replay returns the stored response with `idempotent_replay: true`, and the same key with a different payload is a 409. `PREVIEW` never mutates state; `COMMIT` sets the claim status, increments the adjuster's caseload and writes the adjudication record, all under one lock. Error codes: 401 `API_KEY_MISSING`, `API_KEY_INVALID`; 404 `CLAIM_NOT_FOUND`, `POLICY_NOT_FOUND`, `ADJUSTER_NOT_FOUND`; 409 `CLAIM_ALREADY_ADJUDICATED`, `IDEMPOTENCY_KEY_REUSED`, `NO_ELIGIBLE_ADJUSTER`, `ADJUSTER_AT_CAPACITY`; 422 `ROUTE_NOT_ELIGIBLE`, `ADJUSTER_NOT_ELIGIBLE`, `INVALID_RANGE`, `VALIDATION_ERROR`; 429 `RATE_LIMITED`.

## 6. Data lifecycle

* **Claim files.** Keep the file, the estimate, the photographs and the payment history for the statutory period in the loss state — commonly 5 years after final payment or closure, longer where a minor claimant's limitation period is tolled, and until every subrogation or salvage recovery is closed. Reserve history is actuarial input and belongs in the loss triangles, not the operational store.
* **Prompt pay.** Unfair-claims-practice statutes put hard clocks on acknowledgement, the coverage decision and payment. The per-state table here carries illustrative values (NAIC Unfair Claims Settlement Practices model act; Florida Statutes s. 627.70131; 10 CCR s. 2695.5 and s. 2695.7 in California; Texas Insurance Code ch. 542) — verify the current text for every state you write in before relying on a deadline. An SIU referral does not pause those clocks, and a reservation-of-rights letter is not a decision.
* **SIU confidentiality.** Fraud referrals and investigative files are privileged under state immunity statutes and must not be exposed to the insured, to third-party claimants or in the handling adjuster's ordinary file. Keep them in a separate store with its own access control and audit trail, and honour mandatory reporting to the state fraud bureau and the NICB where it applies.
* **No protected-class data.** Nothing in the engine reads or infers race, ethnicity, religion, national origin, sex, marital status, disability, credit score, income or ZIP-level demographics. Coverage, severity and routing turn only on policy terms, loss facts and claim history, which keeps the service clear of the unfair-discrimination provisions of state insurance codes and keeps a denial defensible on its stated grounds.
* **Synthetic ground truth.** `synthetic_fraud`, `synthetic_fraud_patterns`, `synthetic_true_severity`, `synthetic_true_severity_band` and `synthetic_coverage_issue` exist only in the generated dataset, so recall and false positives can be measured. The engine never reads them, and the POST body model rejects them outright.

## 7. Production hardening

* Replace the flat indicator weights with a model trained on closed SIU dispositions (gradient boosting plus a graph model over shared phones, addresses, VINs, repair shops and medical providers), and keep this rule table as the explanation layer and the override floor — a referral a human cannot read is a referral a regulator will not accept.
* Calibrate the development factors and the injury severity table from the carrier's own paid-loss triangles by state, loss type and accident year, and refresh them at each reserve review instead of shipping constants.
* Move claims, reserves and the adjudication log into PostgreSQL with append-only reserve transactions, so every change in indemnity and expense is attributable, and emit reserve movements to the actuarial warehouse rather than recomputing them on read.
* Put the fair-claims clocks on a real scheduler with escalation: a job that watches `acknowledge_by` and `decide_by`, pages the team lead before the deadline, and records the statutory basis of each extension letter.
* Front the coverage decision with a document pipeline (declarations page, endorsements and the policy form as issued) so the in-force test runs against the versioned policy as of the loss date rather than a current snapshot, and reconcile the deductible and limit the engine used against the printed form before any payment leaves.
