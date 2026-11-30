# Emergency Department Triage & Bed Flow

A FastAPI + Pydantic v2 decision-support service for the front door of an emergency department. It assigns an Emergency Severity Index level from vital signs, chief complaint, predicted resources and high-risk features; screens the time-critical pathways; places the patient in a zone and a bed that honours isolation capability and the shift's nurse-to-patient ratios; and forecasts the wait, the risk of leaving without being seen, the probability of admission and the boarding time.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

**Clinical note.** This is a decision-support prototype running on synthetic data. It is **not a medical device**, it has no regulatory clearance, and it **never replaces a triage nurse's judgement**. Every output is an advisory input to a human decision, and a nurse may always raise acuity.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `ed_census.json`: a fictional 60-bed department (Fernhollow General Hospital), its shifts, staffing and beds, plus 500 ED visits over 48 hours from a minute-by-minute flow simulation with 2,400+ vital-sign sets. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

## 1. Acuity: Emergency Severity Index v4

The four ESI v4 decision points (Gilboy, Tanabe, Travers, Rosenau; AHRQ ESI Implementation Handbook) are evaluated in order; the first to fire wins.

| Point | Question and criteria | Result |
|---|---|---|
| **A** | Immediate life-saving intervention? AVPU of `P` or `U`; SpO2 below 90 %; respiratory rate below `0.4 x` or at/above `1.6 x` the age-band ceiling (`< 8` or `>= 32` in an adult); age-adjusted hypotension **with** shock physiology (heart rate above the danger zone, altered AVPU, or SpO2 below 92 %); or a life-saving trigger flag (`MAJOR_HEMORRHAGE`, `ACTIVE_SEIZURE`, `SEVERE_RESPIRATORY_DISTRESS`, `EMERGENT_MEDICATION_REQUIRED`). | ESI 1 |
| **B** | A patient who should not wait? A high-risk flag (`CHEST_PAIN_SUSPECTED_ACS`, `STROKE_SYMPTOMS`, `SUICIDAL_OR_HOMICIDAL`, `ECTOPIC_RISK`, `HIGH_RISK_MECHANISM`, `IMMUNOCOMPROMISED_FEVER`, `SUDDEN_SEVERE_HEADACHE`); new lethargy (`AVPU = V`) or new confusion; a febrile infant under three months (>= 38.0 °C); or pain at/above `SEVERE_PAIN_ESI2_THRESHOLD` **in a visceral, vascular or traumatic presentation** (abdominal, chest, genitourinary, obstetric, major trauma, dyspnoea). Headache severity is deliberately not a pain-score upgrade — the `SUDDEN_SEVERE_HEADACHE` flag carries that signal, which keeps recurrent migraine at ESI 3 as the handbook intends. | ESI 2 |
| **C** | How many resources? One point each for labs, IV fluids, IV/IM/nebulised medication and specialty consultation; one for the "ECG or plain film" line; one for the "CT / MRI / ultrasound / angiography" line; one for a simple and two for a complex procedure. History, examination, oral medication and point-of-care testing are not resources. | 0 → ESI 5, 1 → ESI 4, 2+ → D |
| **D** | Vital signs in the ESI v4 age-band danger zone? `HR > 180 / 160 / 140 / 100` and `RR > 50 / 40 / 30 / 20` for under 3 months, 3 months to 3 years, 3 to 8 years and over 8 years; `SpO2 < 92 %` at every age. The PALS systolic hypotension floor used at point A is `60` under one month, `70` under one year, `70 + 2 x age` to ten years, then `90`. | yes → ESI 2, no → ESI 3 |

A nurse may pass `override_esi` with an `override_reason` to **raise** acuity; a downgrade is refused with `ESI_DOWNGRADE_NOT_ALLOWED`.

## 2. Time-critical pathways

| Pathway | Trigger | Target |
|---|---|---|
| `SEPSIS` / `SEPTIC_SHOCK` | Suspected infection plus SIRS >= 2 (Bone 1992; paediatric cut-offs from the danger zone) **or** qSOFA >= 2 (Sepsis-3, JAMA 2016: RR >= 22, SBP <= 100, altered mentation). Shock adds age-adjusted hypotension with qSOFA >= 2. | Surviving Sepsis Campaign 2021 Hour-1 bundle; 0 min for shock |
| `STROKE` | `STROKE_SYMPTOMS`. `last_known_well_at` classifies the window: <= 4.5 h IV thrombolysis, <= 24 h extended thrombectomy (DAWN / DEFUSE-3), otherwise outside reperfusion. | Door-to-CT 25 min, door-to-needle 60 min (AHA/ASA Target: Stroke) |
| `STEMI_ACS` | `CHEST_PAIN_SUSPECTED_ACS`, a chest-pain presentation, or an anginal equivalent (age >= 50, ECG expected, weakness / dyspnoea / abdominal pain). `prehospital_ecg_stemi` escalates to activation. | ECG within 10 min; door-to-balloon 90 min (ACC/AHA) |
| `TRAUMA_TEAM` | Major trauma or `MAJOR_HEMORRHAGE` / `HIGH_RISK_MECHANISM`. Level 1 on ACS-COT field-triage step 1 physiology (hypotension, RR < 10 or > 29, altered consciousness, ventilatory need) or major haemorrhage; level 2 on anatomy or mechanism alone. | 0 min (level 1), 15 min (level 2) |
| `ANAPHYLAXIS`, `STATUS_EPILEPTICUS`, `AIRWAY_RESPIRATORY_FAILURE`, `BEHAVIORAL_SAFETY`, `FEBRILE_INFANT` | Allergic presentation with airway or circulatory compromise; `ACTIVE_SEIZURE`; any point-A airway or oxygenation criterion; psychiatric presentation or `SUICIDAL_OR_HOMICIDAL`; under three months with temperature >= 38.0 °C. | IM adrenaline now; benzodiazepine within 5 min (NCS/AES); 0 min; 0-30 min; 30 min (AAP 2021 guideline) |

The dataset carries no NIHSS and no large-vessel-occlusion screen, so stroke severity is scored only when the caller supplies `nihss_total`; otherwise the response says so in `warnings`. Each alert returns the criteria that fired, the clock target and the standing actions.

## 3. Deterioration

Every vital-sign set is rescored. Adults aged 16 and over get **NEWS2** (Royal College of Physicians 2017, SpO2 Scale 1) across respiratory rate, oxygen saturation, air-or-oxygen, systolic pressure, pulse, consciousness and temperature. NEWS2 is not validated in children, so under-16s get a paediatric danger-zone deviation score instead (two points per breached parameter). An escalation alert is raised when the score rises by `NEWS2_ESCALATION_DELTA` or more, when a high-band score is still climbing, or when re-triage on the latest vitals yields a more acute ESI level than triage did.

## 4. Flow, waits and crowding

```
reassessment interval   CTAS re-evaluation standard: ESI 1 continuous, then 15 / 30 / 60 / 120 min
first-provider target   Manchester Triage System: 0 / 10 / 60 / 120 / 240 min
zone order              ESI 1 -> RESUS; child -> PEDS; behavioural -> BEHAVIORAL; 2 -> ACUTE, RESUS;
                        3 -> ACUTE, HALLWAY; 4-5 -> FAST_TRACK, ACUTE, HALLWAY
hallway rule            stable adults only (ESI >= 3), never with isolation precautions
ratio rule              load + weight <= nurses_on_shift x max_patients_per_nurse (an ESI 1 nursed
                        outside RESUS costs two slots at 1:2, and is never ratio-blocked)
isolation rule          the bed must list the precaution; the eligible bed with the fewest
                        capabilities wins, keeping AIIR rooms free for airborne cases
predicted wait          (queue_ahead + 1) x median_LOS(ESI) / occupied_eligible_beds + turnaround
LWBS risk               h(w) = lambda_esi x (1 + w/90) per minute; risk = 1 - exp(-integral of h
                        over the horizon), lambda_esi fitted below
admission probability   hierarchical empirical rate ESI -> +age band -> +arrival mode, each level
                        smoothed toward its parent with m = 15 pseudo-counts
boarding forecast       median and p90 of observed admit-decision-to-departure, split BEHAVIORAL
                        vs MEDICAL (psychiatric boarding runs far longer)
NEDOCS (Weiss 2004)     -20 + 85.8 x (patients/beds) + 600 x (admits/inpatient beds) + 13.4 x
                        respirators + 0.93 x longest admit h + 5.64 x last placement h, cap 0-200
```

`lambda_esi` is the maximum-likelihood hazard over the window's own waiting exposure, shrunk toward the pooled hazard with a gamma prior, then forced monotone non-decreasing in the ESI level by one backward isotonic pass — the acute levels are roomed at once and carry almost no waiting exposure to estimate from. NEDOCS bands: `NOT_BUSY` (<= 20), `BUSY` (<= 60), `EXTREMELY_BUSY` (<= 100), `OVERCROWDED` (<= 140), `SEVERELY_OVERCROWDED` (<= 180), `DANGEROUSLY_OVERCROWDED` (above). The "respirators" term has no counterpart in the dataset, so it is approximated by ESI 1 patients on supplemental oxygen; the inpatient denominator is the `HOSPITAL_INPATIENT_BEDS` setting.

**Placement.** `RESUSCITATION_BAY`, `ACUTE_BED`, `PEDIATRIC_BED`, `BEHAVIORAL_SAFE_ROOM`, `FAST_TRACK_VERTICAL`, `HALLWAY_SPACE`, `WAITING_ROOM`, or `SURGE_IMMEDIATE` when an ESI 1 patient arrives with no open space. `zones_considered` shows why each zone was accepted or rejected (`ZONE_UNSTAFFED_ON_NIGHT_SHIFT`, `NURSE_RATIO_FULL`, `NO_BED_AVAILABLE`, `NO_AIRBORNE_CAPABLE_BED_AVAILABLE`, `HALLWAY_NOT_PERMITTED_FOR_THIS_PATIENT`), so a hold in the waiting room is always explained by a physical or a staffing constraint. `mode=DRY_RUN` computes everything and mutates nothing. `mode=COMMIT` registers the encounter and, under an `RLock`, marks the chosen bed `OCCUPIED` with the visit as its occupant; the census reflects it immediately. `request_id` makes the call idempotent: the same key replays the cached response with `idempotent_replay=true`, the same key with a different body returns 409 `IDEMPOTENCY_KEY_REUSED`, and committing a visit that is no longer `WAITING` returns 409 `VISIT_NOT_WAITING`.

## 5. Measured quality and known limits

Against the generator's expert-review labels (`synthetic_true_esi`, 500 visits, default seed): **94.0 % exact agreement, 100 % within one level, 16/16 ESI 1 recall, 137/142 (96.5 %) ESI 1-2 recall** and 96.9 % fast-track safety (true ESI 4-5 never sent above level 4). Every residual disagreement is accounted for:

* 12 visits whose expected resources were mis-estimated at triage move by exactly one level — the correct behaviour of decision point C on the documentation it was given — and tachycardia from anxiety is upgraded at point D in 8 more; the handbook lets the nurse decline that upgrade, which this service cannot infer from structured fields;
* occult ACS presenting as fatigue, and elderly abdominal pain with a bland examination, are the classic ESI 2 under-triages (5 visits). They raise an `ATYPICAL_PRESENTATION_REVIEW` advisory rather than a silent level change.

Deterioration detection, against `synthetic_deteriorates`: **89-92 % recall at a false-alarm rate under 1.5 %** (the range is the snapshot time, which decides how many post-onset vital-sign sets exist to compare).

## 6. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `EDFLOW_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-edflow-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `SEVERE_PAIN_ESI2_THRESHOLD` | `8` | Pain score that upgrades a visceral/vascular presentation to ESI 2 |
| `FEBRILE_INFANT_TEMP_C` | `38.0` | Fever threshold for the under-three-month pathway |
| `NEWS2_ESCALATION_DELTA` | `2` | Point rise that raises an escalation alert |
| `NEWS2_HIGH_BAND` | `7` | NEWS2 score treated as the high-risk band |
| `BED_TURNAROUND_MINUTES` | `25.0` | Cleaning time added to the predicted wait |
| `LWBS_HORIZON_MINUTES` | `60` | Horizon for the left-without-being-seen risk |
| `ADMISSION_RATE_SMOOTHING` | `15.0` | Pseudo-counts shrinking each admission cell toward its parent |
| `MAX_PREDICTED_WAIT_MINUTES` | `1440` | Cap on the predicted wait |
| `HOSPITAL_INPATIENT_BEDS` | `240` | NEDOCS denominator for boarded admissions |
| `STROKE_THROMBOLYSIS_WINDOW_MINUTES` / `STROKE_THROMBECTOMY_WINDOW_MINUTES` | `270` / `1440` | 4.5 hours and 24 hours |
| `MAX_VITAL_SETS_PER_REQUEST` | `24` | Vital-sign sets accepted per triage call |
| `DATASET_PATH` / `AUTO_GENERATE_DATASET` | `./ed_census.json` / `true` | Dataset location, and whether to generate it on boot if it is missing |

```bash
KEY="X-API-Key: dev-edflow-key-change-me"

# Waiting patients most at risk of walking out, then boarders longest first
curl -s -H "$KEY" "http://localhost:8000/api/v1/ed/census?status=WAITING&sort_by=lwbs_risk&page_size=10"
curl -s -H "$KEY" "http://localhost:8000/api/v1/ed/census?boarding_only=true&sort_by=boarding"

# Dry-run triage: 71-year-old brought in by EMS with fever and new confusion
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/ed/triage -d '{
  "request_id": "0f1d2c3b-4a59-4687-9b0c-1d2e3f4a5b6c", "mode": "DRY_RUN", "arrival_mode": "EMS",
  "age_years": 71, "sex": "F", "pregnant": false, "pain_score": 3, "isolation": "NONE",
  "chief_complaint_category": "FEVER_INFECTION", "triage_flags": [],
  "chief_complaint": "Fever and chills, confused since this morning",
  "expected_resources": {"labs": true, "ecg": false, "imaging": ["XRAY"], "iv_fluids": true,
                         "iv_im_neb_meds": true, "specialty_consult": false, "procedure": "NONE"},
  "vitals": [{"hr": 118, "rr": 24, "spo2": 93, "sbp": 96, "temp_c": 39.1, "avpu": "A",
              "new_confusion": true, "on_supplemental_o2": false}]}'
# Commit the placement of a patient who is already waiting (re-triage)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/ed/triage -d '{
  "request_id": "7c8d9e0f-1a2b-4c3d-8e4f-5a6b7c8d9e0f", "mode": "COMMIT", "visit_id": "EDV-240137",
  "arrival_mode": "WALK_IN", "age_years": 34, "sex": "M", "pain_score": 5,
  "chief_complaint_category": "MUSCULOSKELETAL", "chief_complaint": "Twisted ankle playing basketball",
  "expected_resources": {"labs": false, "imaging": ["XRAY"], "procedure": "NONE"},
  "vitals": [{"hr": 82, "rr": 16, "spo2": 98, "sbp": 128, "temp_c": 36.8, "avpu": "A"}]}'
```

Query parameters for `GET /api/v1/ed/census`:

* filters: `status` (repeatable, defaults to `WAITING`/`IN_BED`/`BOARDING`), `include_departed`, `zone`, `triage_esi`, `age_band`, `isolation`, `chief_complaint_category`, `arrival_mode`, `pathway`, `boarding_only`, `escalation_only`, `reassessment_overdue`, `min_wait_minutes`, `min_lwbs_risk`; `sort_by`: `acuity` (the default), `wait`, `lwbs_risk`, `arrival`, `boarding`, `early_warning`; paging: `page`, `page_size` (max 200).

The response `summary` carries the census by zone and by ESI level, bed status and per-zone availability by isolation capability, the left-without-being-seen picture, arrival-hour analytics in hospital-local time, CMS-style flow metrics (median door-to-provider, median length of stay by disposition, boarding over four hours), escalation counts and the NEDOCS block. Error codes: `API_KEY_MISSING` / `API_KEY_INVALID` (401), `VISIT_NOT_FOUND` (404), `VISIT_NOT_WAITING` / `BED_ALREADY_OCCUPIED` / `IDEMPOTENCY_KEY_REUSED` (409), `ARRIVAL_IN_FUTURE` / `ESI_DOWNGRADE_NOT_ALLOWED` / `VALIDATION_ERROR` (422), `RATE_LIMITED` (429).

## 7. Data lifecycle

* Patients are identified only by a pseudonymous `patient_token` — no names, addresses or medical record numbers anywhere. Keep the token-to-MRN map in a separate store with its own access log, because acuity plus chief complaint plus arrival time is re-identifying in a small department.
* Vital-sign sets, triage flags and ESI assignments are part of the medical record. Retain them for the jurisdiction's record period (commonly 7 years for adults, to age 21 for minors), not for the dashboard's lifetime, and purge the in-memory census on restart.
* Behavioural-health and substance-use encounters attract extra protection (in the United States, 42 CFR Part 2 for substance-use treatment records), so keep `BEHAVIORAL` occupancy out of any department-wide display. Flow metrics are reportable quality measures — CMS OP-18, ED-1 and ED-2, and NQF 0497 for boarding — so keep the derivations and the raw timestamps auditable, not only the aggregates.
* The `synthetic_true_esi`, `synthetic_deteriorates` and `synthetic_scenario` fields exist only in the synthetic dataset so agreement and deterioration recall can be measured. The engine declares them on the dataset model and never reads them; the request model rejects any unknown field.

## 8. Production hardening

* Replace the structured-flag high-risk rules with a model over the triage narrative (a clinical-text classifier on chief complaint plus nursing note), because the under-triages this engine makes are exactly the presentations where the words carry the risk and the fields do not.
* Stream the ADT, vitals and order feeds (HL7 v2 ADT/ORU, or FHIR `Encounter`, `Observation` and `Location` subscriptions) instead of loading a snapshot, and make bed assignment the system of record's write rather than this service's in-memory state.
* Hold the department state in PostgreSQL and lock the bed row for update before assigning it, so two triage stations cannot race for the same bay across replicas; the in-process `RLock` only protects one worker.
* Calibrate the wait, admission and boarding models per site and monitor them for drift, with a reliability curve by ESI level and a monthly review of over- and under-triage against chart review. Publish the confusion matrix to the ED quality committee rather than hiding it behind one accuracy number.
* Put the pathway layer behind a versioned, clinically governed rule set with an effective date, an owner and an audit trail, so a protocol change (a new sepsis bundle, a wider thrombectomy window) is a reviewed release and every historical decision can be replayed against the rules that were live at the time.
