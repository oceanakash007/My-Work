# Pharma Cold-Chain Excursion Monitoring (MKT)

A FastAPI + Pydantic v2 service that reviews temperature data-logger records from pharmaceutical shipments and proposes a disposition in line with Good Distribution Practice (EU GDP Guidelines 2013/C 343/01, WHO TRS 961 Annex 9) and USP <1079> / <1079.2>. It covers:

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

* **data integrity** checks on the logger record;
* **excursion detection** with leg-level root cause;
* **mean kinetic temperature (MKT)**;
* **stability-budget accounting** per lot;
* a proposed **disposition**, recorded with a hash-chained audit trail.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `cold_chain_shipments.json`: 9 product classes (refrigerated vaccines, biologics and insulin; frozen and ultra-cold mRNA; CRT tablets and an ophthalmic), 60 lots, qualified packaging, 8 lanes with leg timelines, and 500 shipments with compact 10-minute logger records (about 110,000 readings). Excursion and logger-fault scenarios are seeded as ground truth. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

> The product stability budgets and allowance windows in the dataset are **illustrative**. In production they must come from each product's registered stability data and the marketing authorisation holder's excursion guidance.

---

## 1. Assessment pipeline

### Data integrity

Any of these blocks release and sends the shipment to quarantine (apart from removed spikes, which are informational):

| Flag | Rule |
|---|---|
| `LATE_START` / `EARLY_STOP` | The logger record starts more than 15 min after pack-out, or ends more than 15 min (plus one interval) before delivery. |
| `DATA_GAP` | Any run of missing samples longer than 30 min. |
| `SENSOR_FLATLINE` | Identical readings for 6 h or more. |
| `CALIBRATION_EXPIRED` | Logger calibration was due before delivery. |
| `SPIKE_REMOVED` | Isolated sample more than 8 °C away from both neighbours while the neighbours agree (within 2 °C). The sample is removed and flagged; this does not block release. |
| `PACKAGING_NOT_QUALIFIED_FOR_PRODUCT` | The shipper is qualified for a different temperature category. |

### Excursions

* An excursion is a run of samples outside the **labelled range**, merged across a single in-range sample.
* Each excursion reports its start and end, duration, minimum and maximum, degree-minutes beyond the limit, and the **leg** with the largest overlap (pack-out, truck, airport handling, flight, hub tarmac, customs, ferry or last mile).
* **CRITICAL** excursions are not covered by stability data:
  * any reading at or below 0 °C for a freeze-sensitive product;
  * any temperature below the allowance-low limit;
  * any temperature above the allowance-high limit (for example above 25 °C for a 2–8 °C vaccine, above −5 °C for a frozen mRNA product, or above 40 °C for CRT).
* **BUDGETED** excursions are within the allowance window. Their minutes are charged against the lot's **remaining stability budget**, which is shared by every shipment of the lot. Historical shipments are applied in delivery order at boot.
* For CRT products the in-range band is the USP permitted 15–30 °C, with spikes up to 40 °C allowed within a 24-hour budget. Label storage (20–25 °C) is then enforced through the MKT limit of 25 °C.

### Mean kinetic temperature

```
Tk = (ΔH / R) / −ln( (1/n) Σ exp(−ΔH / (R · Tᵢ)) )      (temperatures in kelvin)
```

* ΔH is the product's activation energy. The USP default is 83.144 kJ/mol, which gives ΔH/R = 10,000 K; some biologics use a product-specific value.
* MKT is always at or above the arithmetic mean: half the time at 20 °C and half at 30 °C gives an MKT of 26.3 °C, against a mean of 25 °C.
* An MKT above the product's limit flags `MKT_EXCEEDED`.

### Disposition

| Disposition | When |
|---|---|
| `REJECT` | Any CRITICAL excursion, or a budget overrun on products where that is automatic (frozen and ultra-cold in this dataset) |
| `QUARANTINE` | Budget exceeded, MKT above the limit, any blocking data-integrity flag, or a packaging qualification mismatch. QA must review a stability assessment before release. |
| `RELEASE_WITH_DEVIATION` | Budgeted excursions only. A deviation record is required, and the lot budget is reduced. |
| `RELEASE` | Every valid reading in range and data integrity demonstrated |

**Root-cause hints.** These name the leg with the most excursion time and add a targeted recommendation:

* hub tarmac or airport handling: ramp-handling time and thermal covers;
* last mile: vehicle pre-conditioning and door-open time;
* customs: pre-clearance or a bonded cold room.

`PACKAGING_QUALIFICATION_EXCEEDED` flags transits longer than the shipper's qualified duration.

### Validation against seeded scenarios

| Scenario | Outcome |
|---|---|
| Logger gaps, late starts, flatlines | Quarantined (two short flatlines are below the detection threshold) |
| Freezing and heat spikes | Mostly rejected |
| Minor excursions | Released with deviation, or quarantined when the lot budget is already low |
| Clean shipments | 253 of 258 released; the rest show real data issues, such as an expired calibration |

## 2. Audit trail

* `RECORD` mode stores the assessment, reduces the lot budget (rejected shipments consume none) and appends an audit record.
* Each audit record holds a SHA-256 over the canonical assessment, the actor, the timestamp and the **previous record's hash**, forming a tamper-evident chain. The chain head is shown in `/health`.
* Each assessment carries `data_sha256` over the raw logger record, so the evidence behind a disposition can be proven unchanged later.
* `idempotency_key` replays are exact. Reusing a key with a different payload returns 409 `IDEMPOTENCY_KEY_REUSED`. A shipment can be recorded only once (409 `SHIPMENT_ALREADY_RECORDED`).

The service **proposes** a disposition. Under GDP, the final release decision belongs to the Responsible Person or QA. Integrate an electronic signature step (21 CFR Part 11 / EU GMP Annex 11) before acting on a disposition.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `COLDCHAIN_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-coldchain-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `COVERAGE_TOLERANCE_MINUTES` | `15` | Allowed delay at logger start and stop |
| `MAX_GAP_MINUTES` | `30` | |
| `FLATLINE_MINUTES` | `360` | |
| `SPIKE_DELTA_C` | `8.0` | |
| `LOT_LOW_BUDGET_FRACTION` | `0.2` | Lots below this share of budget are listed in the summary |
| `DATASET_PATH` | `./cold_chain_shipments.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-coldchain-key-change-me"

# Quarantined and rejected shipments, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/shipments/excursions?disposition=QUARANTINE&disposition=REJECT"

# Freezing or overheating events at the hub tarmac
curl -s -H "$KEY" "http://localhost:8000/api/v1/shipments/excursions?critical_only=true&leg=TARMAC_HUB"

# Assess a logger upload (PREVIEW); use "mode": "RECORD" to commit it to the audit trail
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/shipments/assess -d '{
  "idempotency_key": "8c7b6a5d-4e3f-4a2b-9c1d-0e9f8a7b6c5d",
  "mode": "PREVIEW",
  "shipment": {
    "shipment_id": "SHP-2026-10-0042",
    "lot_id": "LOT-VAX-FLU-2600",
    "product_code": "VAX-FLU",
    "quantity_units": 500,
    "lane_id": "LANE-DC-CLINIC",
    "carrier": "Carrier Delta Cold",
    "packaging_id": "PSV-48",
    "pack_time_utc": "2026-10-09T12:00:00Z",
    "delivery_time_utc": "2026-10-09T13:00:00Z",
    "legs": [{"leg": "PACK_OUT", "start_utc": "2026-10-09T12:00:00Z", "end_utc": "2026-10-09T12:20:00Z"},
             {"leg": "LAST_MILE", "start_utc": "2026-10-09T12:20:00Z", "end_utc": "2026-10-09T13:00:00Z"}],
    "logger": {"logger_id": "DL-1234567", "calibration_due": "2027-03-01", "start_utc": "2026-10-09T12:00:00Z",
               "interval_minutes": 10, "values_c": [4.8, 4.9, 5.1, 5.6, 6.4, 7.2, 6.9]}
  }
}'
```

Query parameters for `GET /api/v1/shipments/excursions`:

* filters: `disposition` (repeatable), `product_code`, `lot_id`, `lane_id`, `carrier`, `leg`, `flag`, `critical_only`, `delivered_from`, `delivered_to`;
* `sort_by`: `severity`, `delivery`, `tor` (time out of range) or `mkt_margin`;
* paging: `page`, `page_size`.

The summary includes:

* counts by disposition;
* excursion minutes by leg;
* excursion rates by lane and by carrier;
* the lots with the least stability budget left;
* units rejected and units quarantined.

`POST /api/v1/shipments/assess` errors:

* 404 `LOT_NOT_FOUND`, `PRODUCT_NOT_FOUND`, `PACKAGING_NOT_FOUND` or `LANE_NOT_FOUND`;
* 422 `LOT_PRODUCT_MISMATCH` or `FIELD_NOT_ALLOWED`;
* 422 `VALIDATION_ERROR` for a reading outside −120 to 80 °C, a naive timestamp, or delivery before pack-out.

---

## 4. Data lifecycle

* Temperature records and deviation investigations are GDP records. EU GDP 4.2.5 requires keeping them for at least 5 years, or longer where national law requires it. Many companies also keep them for at least one year past batch expiry. In the US, DSCSA transaction records must be kept for 6 years.
* Audit records are append-only. Corrections are new records that reference the original, never edits.
* Logger IDs and calibration certificates must be traceable to national standards (ISO/IEC 17025-accredited calibration).
* `synthetic_scenario` exists only in the synthetic dataset, for validation. Uploads that include it are rejected.

## 5. Production hardening

* Ingest real-time logger data (cellular or Bluetooth loggers) for in-transit alarms, so a shipment can be intercepted before an excursion becomes critical.
* Store lots, assessments and the audit chain in a validated database with backups. Run computerised system validation (GAMP 5: IQ/OQ/PQ) and periodic chain verification.
* Model stability budgets per temperature band (for example 8–15 °C and 15–25 °C with different allowances), with product-specific Arrhenius kinetics, instead of a single minutes budget.
* Use lane risk assessment with seasonal ambient profiles (ISTA 7D / 7E) to choose packaging, and feed lane excursion rates back into carrier quality agreements.
* Integrate with the QMS (deviation, CAPA) and the ERP (inventory status changes on quarantine or reject), with electronic signatures for the Responsible Person's decision.
