# Clinical Trial Patient Matching

A FastAPI + Pydantic v2 prescreening engine for clinical research recruitment. It evaluates de-identified patient charts against structured trial eligibility criteria one criterion at a time, returns MET / NOT_MET / UNKNOWN with a plain-language reason for each, ranks the surviving patient-trial pairs by how well they fit and how far the patient would have to travel, and issues prescreen referrals that reserve a screening slot at a specific site. It is decision support for research staff: nothing here is an enrolment decision, and every match must be confirmed by the site investigator at a consented screening visit.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `trial_prescreen.json`: 40 residence areas, 30 fictional trials (20 oncology, 10 cardiometabolic) with 7-16 structured criteria and 2-4 sites each, and 500 de-identified synthetic patients with diagnoses, stage, ECOG, dated labs, biomarkers and therapy lines. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Criteria engine

Every criterion is a structured object, not free text, and resolves to one of three states. A value that exists but is older than the criterion's own recency window is **never** used silently: it becomes UNKNOWN with the retest instruction.

| Type | Logic |
|---|---|
| `AGE` | Recorded age against `min_value`/`max_value`. 90 means "90 or older" (HIPAA Safe Harbor top-coding), so an upper bound at or above 90 cannot be confirmed and is UNKNOWN. |
| `SEX` | Recorded sex in the criterion's allowed set. |
| `DIAGNOSIS`, `DIAGNOSIS_ABSENT` | ICD-10-CM prefix match with the decimal point stripped, so `C34` matches `C34.11` and `I50.2` matches `I50.22`. With `within_days` the onset date must fall inside the window (for example "MI within 90 days"); a matching code recorded with no onset date is UNKNOWN, not a free pass. |
| `STAGE` | AJCC 8th-edition stage groups. `III` matches `IIIA`/`IIIB`/`IIIC`; `IIIB` matches only `IIIB`. No stage on file is UNKNOWN. |
| `ECOG` | Latest performance status must be at or below `max_value` **and** assessed within `max_age_days` (30 days in these protocols), otherwise UNKNOWN with the assessment date. |
| `LAB` | Newest result for the analyte, with an absolute floor/ceiling and/or a multiple of the *reporting laboratory's own* ULN. ALT and AST carry a liver-metastasis allowance (`uln_multiple_liver_mets`, typically 5x instead of 2.5x ULN) that applies when C78.7 is coded. Outside `max_age_days` is UNKNOWN. |
| `EGFR` | Derived from the newest creatinine with the CKD-EPI 2021 race-free equation, never from a stored eGFR. |
| `BIOMARKER` | Result in an allowed set (`EGFR` EX19DEL/L858R, `HER2` IHC 3+ or IHC 2+/ISH+, `MSI` MSI-H) or a numeric threshold (PD-L1 TPS >= 50 %). Not tested is UNKNOWN. |
| `PRIOR_LINES` | Count of distinct line numbers in the METASTATIC setting. The recorded count is a lower bound, so when `outside_records_pending` is set a patient who currently satisfies a ceiling is UNKNOWN rather than MET. |
| `PRIOR_DRUG_CLASS`, `PRIOR_DRUG_CLASS_ABSENT` | Drug class present or absent, optionally ended within N days; an ongoing therapy always counts as inside the window. A *required* class that is absent, or an *excluded* class that is absent, is UNKNOWN while outside records are pending. |
| `WASHOUT` | Days since the end of the last non-chronic systemic therapy. Any ongoing systemic therapy is NOT_MET. Androgen deprivation is a continued backbone in mCRPC protocols and is exempt. |
| `PREGNANCY` | PREGNANT or LACTATING is NOT_MET; undocumented is UNKNOWN (pregnancy test at screening). |

```
CKD-EPI 2021 (Inker et al., NEJM 2021), race-free creatinine equation, mL/min/1.73 m2
eGFR = 142 x min(Scr/k, 1)^a x max(Scr/k, 1)^-1.200 x 0.9938^age x (1.012 if female)
       k = 0.7 (female) / 0.9 (male);  a = -0.241 (female) / -0.302 (male)
```

## 2. Decision rules

```
category        INELIGIBLE            any criterion NOT_MET
                POTENTIALLY_ELIGIBLE  nothing NOT_MET, at least one UNKNOWN
                ELIGIBLE              every criterion MET
criteria_score  100 x (w_MET + unknown_credit x w_UNKNOWN) / w_total     weights: 3 diagnosis and
                                                                         biomarker, 2 stage, lines and
                                                                         drug class, 1 everything else
distance d      haversine great-circle km, residence-area centroid to site
logistics_score 100 x (1 - 0.5 x d / max_travel_km) for the nearest OPEN site with a free slot
                inside the patient's travel preference, else 0
match_score     (1 - logistics_weight) x criteria_score + logistics_weight x logistics_score,
                multiplied by ineligible_score_factor when the category is INELIGIBLE
```

The UNKNOWN credit is the point of the design: an INELIGIBLE pair is closed, but a POTENTIALLY_ELIGIBLE pair is a worklist entry whose `unknown` array says exactly which test to order, and the `top_unknown_data` summary ranks those gaps across the whole cohort so a coordinator can batch the orders.

`referable` requires all three of: category is not INELIGIBLE, the trial status is RECRUITING, and at least one site is OPEN with a free slot inside the patient's travel limit.

**Referrals.** `POST /api/v1/referrals` with `mode=PREVIEW` returns a `DRAFT` with no referral id and mutates nothing. `mode=COMMIT` issues `REF-<hex>`, moves the state to `SENT_TO_SITE`, decrements that site's `slots_remaining` under the engine's `RLock`, and is immediately visible in the matches listing. Gates, in order: unknown patient, trial or site-not-on-this-trial (404), trial not recruiting (409), consent declined (422), patient ineligible (422, with the failing criteria), an active referral already exists for this patient and trial (409), site closed (409), site full (409, with the open alternatives), and COMMIT without `CONSENTED_TO_CONTACT` (422). `idempotency_key` makes the call replayable; the cached response comes back with `idempotent_replay: true`, and the same key with a different body is a 409.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `TRIALS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-trials-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `CORS_ORIGINS` | `["*"]` | Narrow this to the CTMS origin |
| `IDEMPOTENCY_CACHE_SIZE` | `50000` | Cached referral responses |
| `EVALUATION_DATE` | unset | Screen as of this date; the default is the dataset's extract date, so recency windows stay reproducible |
| `UNKNOWN_CREDIT` | `0.5` | Credit given to an UNKNOWN criterion in `criteria_score` (0 to 1) |
| `LOGISTICS_WEIGHT` | `0.15` | Weight of travel in `match_score` (0 to 0.5) |
| `INELIGIBLE_SCORE_FACTOR` | `0.4` | Damping applied to an INELIGIBLE pair's score |
| `COMMIT_REQUIRES_CONSENT` | `true` | COMMIT needs `consent_status=CONSENTED_TO_CONTACT` |
| `DATASET_PATH` | `./trial_prescreen.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Generate the dataset on boot if it is missing |
| `APP_VERSION`, `LOG_LEVEL` | `1.0.0`, `INFO` | |

### Examples

```bash
KEY="X-API-Key: dev-trials-key-change-me"

# Referable patients for one trial, best fit first
curl -s -H "$KEY" "http://localhost:8000/api/v1/patients/matches?trial_id=NCT-FICT-0001&referable_only=true&sort_by=score"

# The pending-data worklist for EGFR-mutant patients, fewest open questions first
curl -s -H "$KEY" "http://localhost:8000/api/v1/patients/matches?category=POTENTIALLY_ELIGIBLE&biomarker=EGFR:EX19DEL&sort_by=unknowns&include_criteria=true&page_size=25"

# Preview a referral: no state changes, returns the outstanding screening items
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/referrals -d '{
  "idempotency_key": "7c1f93a2-5e64-4d0b-9b8a-1d2e3f4a5b6c",
  "mode": "PREVIEW",
  "patient_id": "PT-A8012F0C97",
  "trial_id": "NCT-FICT-0001",
  "site_id": "SITE-DEN-01",
  "consent_status": "VERBAL_INTEREST",
  "referred_by_role": "RESEARCH_COORDINATOR",
  "notes": "Discussed at thoracic tumour board; patient interested in a trial."
}'

# Commit it once the patient has agreed to be contacted: reserves one screening slot
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/referrals -d '{
  "idempotency_key": "9ab4c0de-2f71-4a35-8c19-6b5d4e3f2a10",
  "mode": "COMMIT",
  "patient_id": "PT-A8012F0C97",
  "trial_id": "NCT-FICT-0001",
  "site_id": "SITE-DEN-01",
  "consent_status": "CONSENTED_TO_CONTACT",
  "referred_by_role": "PRINCIPAL_INVESTIGATOR",
  "notes": "Consented to contact; EGFR result and repeat chemistry panel ordered."
}'
```

Query parameters for `GET /api/v1/patients/matches`:

* filters: `trial_id`, `patient_id`, `category` (repeatable), `min_score`, `site` (patient must be within travel range of it), `biomarker` (`NAME` or `NAME:RESULT`), `therapeutic_area`, `referable_only`, `target_population_only` (default `true`, so the 15 000 pairs collapse to the patients whose disease the trial is actually studying);
* `sort_by`: `score` (the default), `distance`, `unknowns`, `patient_id` or `trial_id`; `include_criteria=true` returns every criterion result, not just `failing` and `unknown`;
* paging: `page`, `page_size` (up to 200).

The response summary carries counts by category, the referable count, a per-trial block (categories, open slots, recruitment remaining, referrals committed), the ten most common failing criteria with their text, and the ten most common missing data elements.

Error codes: `API_KEY_MISSING` / `API_KEY_INVALID` (401); `TRIAL_NOT_FOUND`, `PATIENT_NOT_FOUND`, `SITE_NOT_FOUND` (404); `TRIAL_NOT_RECRUITING`, `DUPLICATE_REFERRAL`, `SITE_CLOSED`, `SITE_FULL`, `IDEMPOTENCY_KEY_REUSED` (409); `CONSENT_DECLINED`, `CONSENT_REQUIRED`, `PATIENT_INELIGIBLE`, `NOTES_CONTAIN_IDENTIFIERS`, `INVALID_BIOMARKER_FILTER`, `VALIDATION_ERROR` (422); `RATE_LIMITED` (429).

---

## 4. Data lifecycle

* **De-identification.** The patient records are de-identified to the HIPAA Safe Harbor standard (45 CFR 164.514(b)(2)): no names, no addresses, no dates of birth, no record numbers; ages are top-coded at 90; residence is a coarse area centroid, and any such area covering fewer than 20 000 people must be pooled with its neighbours before this service sees it. The only dates are lab collection, ECOG assessment, therapy and onset dates, which the criteria need for their recency windows and which carry no identifier on their own.
* **Lawful basis for prescreening.** Screening charts without individual authorization needs either an IRB-approved waiver of authorization (45 CFR 164.512(i)(1)(i), with the Common Rule criteria at 45 CFR 46.111) or a reviews-preparatory-to-research representation (164.512(i)(1)(ii)). The engine therefore produces a *referral*, not a contact: the patient is approached by the treating team or under an IRB-approved recruitment script, which is what `consent_status` tracks, and `COMMIT` is blocked until `CONSENTED_TO_CONTACT`.
* **Minimum necessary.** Only the criteria-relevant elements are extracted (164.502(b)). The free-text `notes` field is screened for direct identifiers (email, phone, SSN, MRN, DOB) and rejected with 422 rather than stored.
* **Audit and retention.** A committed referral is part of the site's screening log: it records the actor, the UTC timestamp, the request id, the category, the match score and the outstanding items at the time of referral. Keep it under 21 CFR Part 11 §11.10(e) as an audit-trailed record, for the 21 CFR 312.62(c) term — two years after the IND is discontinued or the marketing application is approved — and keep screen-failure prescreens too, because the CONSORT flow diagram and ICH E6(R3) essential records both require the denominator.
* **Ground truth.** `synthetic_cohort`, `synthetic_eligible_trials` and `synthetic_data_issues` exist only in the synthetic dataset so tests can measure recall against the patient's *true* clinical state. The engine never reads them, and they are rejected if they appear in a request body.

## 5. Production hardening

* Read the chart from FHIR R4 or an OMOP CDM instance instead of a JSON extract, and bind every criterion to a terminology: LOINC for analytes, RxNorm or ATC for drug classes, SNOMED CT plus ICD-10-CM for conditions, so criteria are not prefix-matched against one hospital's local codes.
* Version the criterion sets. Parse protocol eligibility text into these structures with a clinician review queue, store the version a patient was screened against, and re-screen the affected cohort when a protocol amendment lands.
* Make evaluation incremental and event-driven. The 500 x 30 cross join on boot is fine for a demo; in production, recompute a patient's criteria when a new lab, stage or therapy arrives, cache per-criterion results keyed by the data version, and keep the cohort counts in a materialised view.
* Move slot reservation into PostgreSQL with a `SELECT FOR UPDATE` lock on the site row and a unique index on `(patient_id, trial_id)`, so two coordinators cannot oversubscribe a site across replicas, and publish committed referrals to the CTMS as FHIR `ResearchSubject` with retries.
* Treat the identifier regex as a tripwire, not a control: add a trained de-identification model over any free text, and log every read of a patient record with the accessing user for the HIPAA accounting of disclosures.
* Monitor equity in the funnel. Break eligible, referred and enrolled counts down by age, sex, rurality and travel distance: eGFR floors, ECOG windows and 30-day lab recency rules systematically shed older, rural and sicker patients, and when the travel term is the binding constraint the answer is a satellite or decentralised visit schedule, not a better score.
