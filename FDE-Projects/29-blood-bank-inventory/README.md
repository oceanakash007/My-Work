# Hospital Blood Bank Inventory & Crossmatch

A FastAPI + Pydantic v2 transfusion-service engine over an inventory of red cells, apheresis platelets, plasma and cryoprecipitate. It recomputes every unit's dating from its own collection, irradiation, thaw and wash times, selects units that are compatible in the right direction for the component, honours antibody history and special requirements, offers electronic crossmatch only when the standards allow it, and reserves units under a lock so two patients can never be given the same bag.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> **This is a prototype on synthetic data. It is not a licensed blood establishment computer software system.** A real deployment needs FDA clearance, full validation, and the transfusion service's own medical director sign-off.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `blood_bank_inventory.json`: 500 units with ISBT-style donation identification numbers, extended phenotypes, attributes and storage history; 96 patients with groups, antibody screens, diagnoses and samples; and the hospital's par levels, demand history, massive-transfusion packs, maximum surgical blood order schedule and supplier terms. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Dating periods

Expiry is recomputed from the unit's timestamps rather than trusted from the label, and the binding rule is reported per unit (`expiry_rule`):

| Component | Period |
|---|---|
| Red cells in an additive solution | 42 days from collection |
| Red cells in CPDA-1 | 35 days from collection |
| Apheresis platelets | 5 days, or 7 with an FDA-cleared bacterial-risk-control strategy |
| Frozen plasma | 1 year |
| Thawed plasma | 24 hours as fresh frozen plasma, 5 days once relabelled |
| Thawed cryoprecipitate | 6 hours |
| Washed or otherwise open-system components | 24 hours |
| Irradiated red cells | 28 days from irradiation **or** the original expiry, whichever is sooner |

The periods follow FDA 21 CFR 610.53 and the AABB *Standards for Blood Banks and Transfusion Services* with the AABB Circular of Information. On the synthetic inventory, all 103 irradiated red cell units date correctly to the earlier of the two rules, and no unit is ever dated past its own label.

## 2. Compatibility

Red cells travel donor antigen to recipient antibody; plasma, platelets and cryoprecipitate travel the opposite way.

| Recipient | Compatible red cells | Compatible plasma |
|---|---|---|
| O | O | O, A, B, AB |
| A | O, A | A, AB |
| B | O, B | B, AB |
| AB | O, A, B, AB | AB |

* **RhD** is enforced for cellular components only. A D-positive red cell unit is never issued to a D-negative recipient outside an attested emergency release, and never to a recipient of childbearing potential.
* **Platelets** that are plasma-ABO-incompatible are issued only when the donor is tested low-titre anti-A,B or the unit is plasma-reduced.
* **Cryoprecipitate** ABO exceptions apply only above the configured weight.

## 3. Antibodies and special requirements

Antigen-negative units are selected for every clinically significant alloantibody on record, current or historic — AABB Standard 5.14 honours antibody history even after the antibody has evanesced. Requirements are then derived from the patient and unioned with whatever is already on file:

| Requirement | Derived from |
|---|---|
| `IRRADIATED` | Immunocompromise, HSCT, purine-analogue therapy, directed donation from a relative, intrauterine and neonatal exchange |
| `CMV_NEGATIVE` | Seronegative recipient in a risk group; satisfied by a seronegative donor, or by leucoreduction when the policy accepts it |
| `WASHED` | IgA deficiency with anti-IgA, repeated severe allergic reactions |
| `LEUCOCYTE_REDUCED` | Febrile non-haemolytic reaction history |
| `HAEMOGLOBIN_S_NEGATIVE` | Neonatal exchange and sickle programmes |
| `PHENOTYPE_MATCHED_CEK` | Prophylactic C, E and K matching for chronically transfused patients |
| Fresher units | Neonatal exchange (5 days) and top-up (7 days) |

## 4. Issue policy and crossmatch

```
compatible pool -> autologous and directed units first
                -> first-expiring-first-out within the pool
                -> scarcity penalty keeps O-negative red cells for O-negative recipients
                -> maximum surgical blood order schedule check for the named procedure
                -> massive-transfusion packs assembled from the pack definition
```

**Electronic crossmatch** is offered only with a negative antibody screen, no history of a clinically significant antibody, two concordant ABO determinations and receipt-confirmed donor units; otherwise an immediate-spin or full antiglobulin crossmatch is required. Sample validity is 72 hours after transfusion or pregnancy in the last three months, and 14 days otherwise; an expired sample is refused rather than worked around.

**Emergency release** of uncrossmatched group O units requires a physician attestation recorded with the order (FDA 21 CFR 606.151(e)), including explicit acknowledgement that the units are uncrossmatched.

Every response lists the selected units with the reason each was chosen, the rejected units with the reason and a count by rejection cause, any ABO substitution flagged for blood-bank approval, and the shortfall per component when the pool cannot fill the order.

`DRY_RUN` changes nothing. `COMMIT` reserves the units under a lock; a unit already reserved or issued for someone else is never selected, and a commit that loses the race returns 409 `UNITS_UNAVAILABLE_AT_COMMIT`.

**Verified on the synthetic dataset.** Across all 96 patients and 180 selected units: no ABO violation in either direction, no RhD violation, never an antigen-positive unit for a patient with that antibody, never an expired unit, never a unit already committed to someone else, and no irradiation, CMV, washed or haemoglobin-S requirement violated. Across 41 consecutive commits allocating 89 units, no unit was ever allocated twice.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (dating is anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `BLOODBANK_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-bloodbank-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `EXPIRY_WARNING_HOURS` | `72` | Outdate-risk window |
| `DEMAND_EWMA_ALPHA` | `0.12` | Smoothing on the demand forecast |
| `SURPLUS_DAYS_OF_SUPPLY` / `CRITICAL_DAYS_OF_SUPPLY` | `9.0` / `3.0` | Supply-status bands |
| `O_NEGATIVE_TARGET_FRACTION` | `0.12` | Share of red cells held as O-negative |
| `RESERVATION_HOURS` | `72` | How long a reservation holds a unit |
| `SAMPLE_VALIDITY_HOURS_RECENT_EXPOSURE` | `72` | Transfused or pregnant in the last 3 months |
| `SAMPLE_VALIDITY_HOURS_DEFAULT` | `336` | 14 days |
| `NEONATAL_AGE_DAYS` | `120` | Neonatal policy cut-off |
| `NEONATAL_EXCHANGE_MAX_UNIT_AGE_DAYS` / `_TOP_UP_` | `5` / `7` | Fresher-unit rules |
| `CMV_SAFE_ACCEPTS_LEUCOREDUCTION` | `true` | Whether leucoreduction satisfies CMV-safety |
| `CMV_SERONEGATIVE_REQUIRED_FOR_NEONATES` | `true` | |
| `CRYO_ABO_EXCEPTION_MIN_WEIGHT_KG` | `20.0` | |
| `MAX_UNITS_PER_ORDER` | `40` | |
| `DATASET_PATH` | `./blood_bank_inventory.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-bloodbank-key-change-me"

# O-negative red cells that can be issued, soonest to outdate first
curl -s -H "$KEY" "http://localhost:8000/api/v1/inventory/units?component_class=RED_CELLS&abo=O&rh_d=NEG&issuable_only=true&sort_by=expiry"

# K-negative and Fya-negative units for a patient with those antibodies
curl -s -H "$KEY" "http://localhost:8000/api/v1/inventory/units?antigen_negative=K&antigen_negative=Fya"

# Fill a routine two-unit red cell order (dry run)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/orders/crossmatch -d '{
  "request_id": "d4c3b2a1-0f9e-4d8c-7b6a-5e4f3a2b1c09",
  "patient_id": "PT-0001",
  "order_type": "ROUTINE",
  "component_class": "RED_CELLS",
  "units_requested": 2,
  "indication": "SYMPTOMATIC_ANAEMIA",
  "mode": "DRY_RUN"
}'

# Activate a massive transfusion pack (requires the attestation)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/orders/crossmatch -d '{
  "request_id": "9e8d7c6b-5a4f-4e3d-8c2b-1a0f9e8d7c6b",
  "patient_id": "PT-0017",
  "order_type": "MTP",
  "mtp_pack_id": "MTP-PACK-1",
  "emergency_attestation": {
    "physician_id": "DR-0001",
    "physician_name": "Dr Avery Lane",
    "clinical_justification": "Massive haemorrhage protocol activated in theatre.",
    "acknowledged_uncrossmatched": true
  },
  "mode": "DRY_RUN"
}'
```

Query parameters for `GET /api/v1/inventory/units`: `component_class`, `component`, `abo`, `rh_d`, `status`, `storage_site`, `antigen_negative` (repeatable), `cmv_negative`, `irradiated`, `leucocyte_reduced`, `washed`, `haemoglobin_s_negative`, `issuable_only`, `expiring_within_hours`, `min_days_to_expiry`, `sort_by`, `sort_dir`, `page`, `page_size`.

The summary reports issuable units by component and group, days of supply against the forecast demand and par level, supply status, outdate risk by units and value, and a suggested supplier order.

Errors: 404 `PATIENT_NOT_FOUND`, `PROCEDURE_NOT_FOUND` or `MTP_PACK_NOT_FOUND`; 409 `DUPLICATE_ACTIVE_ORDER`, `UNITS_UNAVAILABLE_AT_COMMIT` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_UNITS`; 422 `SAMPLE_EXPIRED`, `MSBOS_EXCEEDED`, `UNKNOWN_ANTIGEN` or `VALIDATION_ERROR`.

---

## 6. Data lifecycle

* Transfusion records tie a donor unit to a recipient and must be traceable both ways. FDA 21 CFR 606.160(d) requires records to be kept for at least 10 years after processing, and indefinitely where a lookback may be needed; AABB standards expect the recipient's transfusion history to be retrievable for the patient's lifetime.
* Antibody identification and special requirements must survive the episode: they drive selection on every future admission, which is why antibody history is honoured even when the current screen is negative.
* Donor identity is confidential. The service works from the donation identification number and the unit's attributes, never from donor demographics, and directed-donor relationships are recorded only because they change the irradiation requirement.
* `synthetic_scenario` exists only in the synthetic dataset for measuring detection. The engine never reads it.

## 7. Production hardening

* Interface the laboratory information system and the analysers so ABO/Rh determinations, antibody screens and crossmatch results arrive as results, not as data entry, and enforce the two-determination rule on real historical records.
* Add positive patient identification at issue and at the bedside (barcode or RFID verification of the unit against the wristband), and record the transfusion reaction workflow with reporting to haemovigilance.
* Drive inventory from the refrigerator and freezer monitoring systems so temperature excursions quarantine units automatically, and model the 30-minute rule for units out of controlled storage.
* Replace the rule-based par levels with a forecast per group and component (day of week, scheduled surgical case mix, trauma volume) and optimise ordering against outdate cost and supplier lead time.
* Validate the whole chain under 21 CFR Part 11 and Part 606, with change control, audit trails and an annual review of the selection rules by the transfusion committee.
