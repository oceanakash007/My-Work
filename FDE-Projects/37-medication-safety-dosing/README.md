# Medication Safety: Renal Dosing & Interaction Screening

A FastAPI + Pydantic v2 prescribing-safety engine for inpatient pharmacy. It screens a new order against the patient it is written for — renal function, dose, interactions, allergies and the burdens that only appear when a regimen is read as a whole — and produces the pharmacist's alert worklist for the whole ward.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> **A prototype on synthetic data, not a medical device.** It does not replace a pharmacist's or prescriber's judgement, and the formulary, interaction pairs and thresholds here are invented for testing.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `patient_prescriptions.json`: a 64-drug fictional formulary with renal bands, dialysis rules and risk attributes, 337 interaction pairs, a cross-reactivity table, 130 patients (including paediatric and dialysis patients) and 500 prescription orders with seeded unsafe scenarios. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Renal function

| Estimate | When it is used |
|---|---|
| **Cockcroft-Gault (1976)** | Adults, for drugs whose labelling is written against creatinine clearance |
| **CKD-EPI 2021 (race-free)** | Reported indexed to 1.73 m², and de-indexed to the patient's own body surface area for drugs labelled in absolute mL/min |
| **Bedside Schwartz (2009)** | Under 18, because neither equation above is validated in children |
| **Assumed clearance** | On dialysis: 5 mL/min for intermittent haemodialysis and peritoneal dialysis (anuric assumption), 25 mL/min for continuous renal replacement therapy. Creatinine between sessions is not a steady state, so creatinine-based estimates are refused outright. |

The dosing weight follows the usual obesity rules: actual body weight below ideal, Devine (1974) ideal body weight within 25 % of ideal, and adjusted weight `IBW + 0.4 × (ABW − IBW)` above that. Body surface area uses Du Bois and Du Bois (1916), cross-checked against Mosteller (1987). The response always names the equation it used, the weight basis, the KDIGO stage, and whether the creatinine is stale (older than 72 hours).

## 2. Dose

* The drug's renal bands give a dose reduction, an interval extension or a contraindication below a threshold.
* Dialysis adds the post-haemodialysis supplemental dose or the continuous renal replacement fraction, and the timing rule (dose after the session) is checked against the next scheduled session.
* The maximum single and daily dose, weight-based paediatric dosing with a hard ceiling at the adult maximum, and snapping to an available strength are all enforced, so a recommended regimen can never exceed its own ceiling. The test proves this across 348 screens.

## 3. Interactions, allergies and cumulative burden

* Every pairwise interaction against the current medication list, with mechanism, severity, onset, documentation quality and management advice.
* Duplicate therapy within a class.
* Allergies with cross-reactivity, separating a true IgE-mediated reaction from an intolerance: a penicillin *rash* reaching a cephalosporin escalates, a penicillin *nausea* does not — but the alert is raised either way, and the cross-reactivity rate is quoted.
* Burdens visible only across the whole regimen: a QT risk score adapted from Tisdale et al. (2013), cumulative serotonergic load, the Anticholinergic Cognitive Burden scale, and nephrotoxic stacking including the renin-angiotensin, diuretic and anti-inflammatory "triple whammy".

## 4. Decision

`ALLOW`, `ALLOW_WITH_MONITORING`, `MODIFY_DOSE` (with a specific dose and interval), `PHARMACIST_REVIEW` or `BLOCK`, each alert carrying its evidence, plus a monitoring plan naming what to measure and when. `DRY_RUN` screens without recording; `COMMIT` records the verification against the order under a lock, refuses an order already committed, and requires an override reason where policy demands one. `request_id` makes the call idempotent.

Measured on the synthetic ward: every seeded unsafe order is escalated (contraindicated interactions and renal contraindications block, dose excesses modify or escalate, QT, serotonin, duplicate and paediatric scenarios reach a pharmacist), no clean order is ever blocked, dialysis patients never receive a creatinine-based estimate, and no recommendation exceeds the drug's own single or daily maximum.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `RXSAFE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-rxsafe-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `PAEDIATRIC_AGE_YEARS` | `18.0` | Below this, Schwartz replaces the adult equations |
| `STALE_CREATININE_HOURS` | `72.0` | When the creatinine stops being trusted |
| `HAEMODIALYSIS_ASSUMED_CLEARANCE_ML_MIN` | `5.0` | Anuric assumption |
| `PERITONEAL_ASSUMED_CLEARANCE_ML_MIN` | `5.0` | |
| `CRRT_ASSUMED_CLEARANCE_ML_MIN` | `25.0` | Effluent-driven |
| `PRE_DIALYSIS_WINDOW_HOURS` | `4.0` | Window in which a dose should wait for the session |
| `QT_MODERATE_SCORE` / `QT_HIGH_SCORE` | `7` / `11` | Tisdale-style risk bands |
| `SEROTONIN_ALERT_SCORE` / `_MAJOR_SCORE` | `3` / `5` | |
| `ANTICHOLINERGIC_ALERT_SCORE` / `_MAJOR_SCORE` | `3` / `5` | Anticholinergic Cognitive Burden |
| `NEPHROTOXIN_ALERT_COUNT` / `_MAJOR_COUNT` | `2` / `3` | Stacking thresholds |
| `PAEDIATRIC_DOSE_TOLERANCE` | `1.25` | Allowed overshoot on a weight-based dose |
| `HYPERKALAEMIA_MMOL_L` / `LOW_ALBUMIN_G_DL` | `5.0` / `3.0` | Lab triggers |
| `ELDERLY_AGE_YEARS` | `65.0` | |
| `ALERT_BURDEN_THRESHOLD` | `5` | Alert-fatigue flag on the worklist |
| `MAX_REGIMEN_SIZE` | `40` | |
| `DATASET_PATH` | `./patient_prescriptions.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-rxsafe-key-change-me"

# The pharmacist worklist for one ward, most severe first
curl -s -H "$KEY" "http://localhost:8000/api/v1/patients/alerts?unit=ICU&severity=MAJOR&sort_by=severity"

# Everything blocked on renal grounds for dialysis patients
curl -s -H "$KEY" "http://localhost:8000/api/v1/patients/alerts?alert_type=RENAL_CONTRAINDICATED&dialysis=true"

# Screen a new order before it is signed
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/prescriptions/check -d '{
  "request_id": "1f2e3d4c-5b6a-4798-8c9d-0e1f2a3b4c5d",
  "patient_id": "PT-00021",
  "drug_id": "DRG-001",
  "dose_mg": 10,
  "frequency_per_day": 1,
  "route": "PO",
  "indication": "Hypertension",
  "mode": "DRY_RUN"
}'
```

Query parameters for `GET /api/v1/patients/alerts`: `unit`, `ward`, `severity`, `alert_type`, `drug_id`, `renal_band`, `dialysis`, `paediatric`, `pregnancy`, `acknowledged`, `min_alerts`, `include_discharged`, `sort_by`, `page`, `page_size`.

Errors: 404 `PATIENT_NOT_FOUND`, `DRUG_NOT_FOUND`, `ORDER_NOT_FOUND` or `UNIT_NOT_FOUND`; 409 `ORDER_ALREADY_COMMITTED`, `BLOCKED_ORDER`, `OVERRIDE_REQUIRED`, `PATIENT_NOT_ACTIVE` or `IDEMPOTENCY_KEY_REUSED`; 413 `REGIMEN_TOO_LARGE`; 422 `ORDER_PATIENT_MISMATCH`, `ROUTE_NOT_LICENSED` or `VALIDATION_ERROR`.

---

## 6. Data lifecycle

* Medication orders, verifications and overrides are part of the medical record. US hospitals keep them under state retention law (commonly 6 to 10 years, longer for minors), and any override of a safety alert must be attributable to a named pharmacist with its reason.
* Alert outcomes are the raw material for fixing alert fatigue: record which alerts were accepted, overridden and why, and retire rules that are overridden almost every time.
* Allergy records are clinical history, not free text to be discarded. The reaction type drives the decision, so it must be captured properly at the point of documentation.
* `synthetic_scenario` exists only in the synthetic dataset for measuring detection. The engine never reads it.

## 7. Production hardening

* Replace the invented formulary and interaction table with a licensed knowledge base (First Databank, Medi-Span, Lexicomp or the national equivalent) and track its version with every decision, so an alert can be reproduced later.
* Pull labs, weights and dialysis schedules from the electronic record in real time, and re-screen automatically when a creatinine or weight changes rather than only at order entry.
* Add indication-aware dosing, renal replacement dosing by effluent rate rather than a single assumed clearance, and therapeutic drug monitoring for narrow-therapeutic-index drugs (vancomycin area-under-curve dosing, aminoglycoside levels).
* Tune alerts against real override data, and route only the alerts that change prescribing to the prescriber; send the rest to the pharmacist worklist.
* Validate the whole chain as clinical decision support under the applicable regulation, with change control, clinical sign-off per rule set and an audit trail of every alert raised, shown and dismissed.
