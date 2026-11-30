# Livestock Health & Heat Detection

A FastAPI + Pydantic v2 service for a dairy herd fitted with sensors:

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

* activity collars;
* rumination sensors;
* reticulorumen temperature boluses;
* in-line milk meters that measure yield and electrical conductivity.

It finds cows in heat and gives each an insemination window in farm-local time. It flags sick cows before clinical signs are obvious and tracks the reproductive pipeline. It also plans inseminations: semen type, sire selection under an inbreeding limit, and the expected value of each straw.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `dairy_herd_sensors.json`: a fictional Wisconsin dairy with hourly barn climate, a 22-bull fictional AI sire catalogue, and 500 cows with 10 days of sensor series plus reproductive and pedigree records. About 45 % of cows carry a seeded condition as ground truth. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for farm-local times. |

---

## 1. Detection logic

Every comparison is against the cow's **own** baseline (days 1 to 8 of the window). Herd averages hide individual variation.

| Alert | Rule | Action |
|---|---|---|
| `HEAT` | At least 2 consecutive 2-hour activity blocks in the last 24 h at 1.8× or more of the baseline for the same time of day, with z ≥ 2.5. Onset is the first such block; a 5–25 % dip in rumination raises confidence. | Inseminate from onset + 8 h to onset + 18 h (optimum + 12 h) |
| `RETURN_HEAT` | Heat 17 to 25 days after an insemination | The cow is open; re-inseminate |
| `HEAT_IN_PREGNANT_COW` | Heat in a cow recorded pregnant or dry | Recheck pregnancy (possible embryonic loss); do not inseminate on activity alone |
| `HEAT_BEFORE_VWP` | Heat before the voluntary waiting period (50 days) | Record it as a sign of cyclicity; do not breed |
| `MASTITIS` | Milk conductivity up 15 % or more on the baseline, usually with a yield drop. URGENT when the cow also has a fever. | Foremilk check, California Mastitis Test, culture |
| `METRITIS` | At most 14 days in milk with a fever of 39.5 °C or more (URGENT at 40 °C or more) | Veterinary exam |
| `KETOSIS_RISK` | 3 to 30 days in milk, rumination down 25 % or more, milk down 8 % or more, no fever | Blood BHB test (1.2 mmol/L or more is subclinical ketosis) |
| `FEVER` | New temperature spike not explained by other alerts | Clinical exam |
| `RUMINATION_DROP` | Rumination down 30 % or more without heat | Check intake, manure, displaced abomasum |
| `LAMENESS` | Daily steps at 75 % of baseline or less and lying time up 1.5 h/day or more over 4 days | Locomotion score, hoof trimmer |
| `HEAT_STRESS` | Barn THI ≥ 72 in the last 3 days, rumen temperature averaging 39.4 °C or more (no day under 39.3 °C), no infection alert | Cooled pen; expect lower conception for 2–3 weeks |
| `NOT_SEEN_IN_HEAT` | Open, past VWP + 30 days, no heat in 30 days | Repro exam or an Ovsynch timed-AI protocol |
| `PREG_CHECK_DUE` | Bred 28 to 45 days ago, no return heat | Ultrasound or PAG test |

THI uses the NRC (1971) formula `(1.8T + 32) − (0.55 − 0.0055·RH)(1.8T − 26)`. Thresholds:

| THI | Heat-stress level |
|---|---|
| 68 | Mild; conception and milk losses start |
| 72 | Moderate |
| 80 | Severe |

The alert summary includes a herd climate block: current and 24-hour maximum THI, and the hours spent at 68 or above and at 72 or above.

**Validation on the synthetic herd.**

* Recall:
  * 100 % for estrus, return heat, mastitis, ketosis and metritis;
  * 96 % for lameness;
  * 91 % for heat stress;
  * 83 % for silent heat.
* Onset times are within one 2-hour block.
* No health or heat alerts fired on the 276 cows with no seeded condition.

## 2. Breeding plans

```
eligibility  not pregnant/dry/do-not-breed; past VWP (unless allowed); heifers 13 months or older;
             no high/urgent mastitis, metritis, fever or ketosis alert; not already inseminated in the last 3 days
timing       HEAT_DETECTED: hours since onset at planned_time
               < 8 h  -> BREED_AT onset + 12 h       8-18 h -> OPTIMAL (1.0)
               18-24 h -> LATE (0.75)                > 24 h -> VERY_LATE (0.4)
             TIMED_AI: protocol factor 0.85, no heat required
P(conception) = base(heifer 0.58, first lactation 0.42, later 0.35) × timing × heat strength (peak ≥ 3× 1.08, < 2.2× 0.92)
              × DIM < 70 (0.9) × THI ≥ 72 in 24 h (0.85) × 3+ inseminations this lactation (0.85) × sexed (0.85)
semen        genomic NM$ percentile ≤ 25 (cows)                      -> BEEF (beef-on-dairy)
             heifers or percentile ≥ 60, when P(conventional) ≥ 0.35  -> SEXED
             otherwise                                                -> CONVENTIONAL
sire filter  same dairy breed (Angus for beef); straws in the tank (tracked within the request);
             expected calf inbreeding F ≤ 6.25 %: 25 % sire × daughter, 12.5 % grandsire or half-sib, 6.25 % half-uncle,
             3 % background; heifers: sire calving ease ≤ 2.5 %
rank         dairy: NM$ + 25 × DPR − 1000 × F;  beef: easiest calving, then straw cost
value        P × calf value (sexed 90 % heifers; conventional 50/50; beef-cross calf) − straw cost
```

Outcomes: `BREED_NOW`, `BREED_AT`, `NO_HEAT_DETECTED`, `INELIGIBLE`, `DEFER_HEALTH` or `NO_SEMEN_AVAILABLE`.

Each plan includes:

* the chosen sire and up to 3 alternatives;
* counts of excluded sires by reason (breed, straws, inbreeding, calving ease);
* the expected calf value and the net value.

`COMMIT` records the insemination, sets the cow to `BRED`, logs the heat and decrements the semen tank. `request_id` makes the call idempotent.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `HERD_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-herd-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `HEAT_RATIO_THRESHOLD` | `1.8` | Activity multiple of the same-time-of-day baseline |
| `HEAT_Z_THRESHOLD` | `2.5` | |
| `HEAT_MIN_BLOCKS` | `2` | Consecutive 2-hour blocks |
| `AI_WINDOW_START_H` / `AI_WINDOW_END_H` | `8` / `18` | Hours after onset |
| `MASTITIS_CONDUCTIVITY_RISE` | `0.15` | |
| `KETOSIS_RUMINATION_DROP` | `0.25` | |
| `FEVER_C` | `39.5` | Bolus temperature |
| `THI_HEAT_STRESS` | `72` | |
| `MAX_INBREEDING` | `0.0625` | |
| `DATASET_PATH` | `./dairy_herd_sensors.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

Detection runs relative to the end of the sensor data (`sensor_data_through` in `/health`), so results stay consistent if the data is a few hours old. `/health` reports `data_age_hours`.

### Examples

```bash
KEY="X-API-Key: dev-herd-key-change-me"

# This morning's heat list, ordered by when the AI window closes
curl -s -H "$KEY" "http://localhost:8000/api/v1/herd/alerts?category=HEAT&sort_by=ai_window"

# Urgent and high health alerts in the fresh pen
curl -s -H "$KEY" "http://localhost:8000/api/v1/herd/alerts?category=HEALTH&pen=PEN-FRESH&min_severity=HIGH"

# Plan breeding for every cow in heat (PLAN shows sires and value; COMMIT records it)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/breeding/inseminations -d '{
  "request_id": "a3f0c2d1-7e6b-4c5a-9d8e-1f2a3b4c5d6e",
  "all_in_heat": true,
  "protocol": "HEAT_DETECTED",
  "technician": "Tech-A",
  "mode": "PLAN"
}'
```

Query parameters for `GET /api/v1/herd/alerts`:

* filters: `type` (repeatable), `category` (`HEAT`, `HEALTH` or `REPRO`), `pen`, `cow_id`, `min_severity`, `min_confidence`;
* `sort_by`: `severity`, `confidence`, `cow_id` or `ai_window`;
* paging: `page`, `page_size`.

Errors:

* 404 `COW_NOT_FOUND`;
* 422 `PLANNED_TIME_OUT_OF_RANGE` (more than 24 h before or 48 h after the sensor data);
* 422 `VALIDATION_ERROR` (naive `planned_time`, missing scope).

---

## 4. Data lifecycle

* Animal IDs follow ISO 11784 (15 digits, country code 840 for the US). Treatment records must be kept for drug-residue compliance: FDA extralabel-use rules require at least 2 years in the US, and EU rules require 5 years.
* Insemination, calving and pedigree records are the herd's genetic history. Keep them for the animal's life plus the life of its direct daughters.
* Sensor series can be rolled up to daily values after 60 days. Raw 2-hour activity is needed only for heat detection and recent baselines.
* `synthetic_condition` and `synthetic_heat_onset_utc` exist only in the synthetic dataset, for validation. The engine never reads them.

## 5. Production hardening

* Ingest collar and parlour data from the vendor APIs (for example DeLaval, Lely, GEA, Afimilk, SCR/Allflex, smaXtec) and milk-meter data per milking rather than per day. Use per-quarter conductivity for mastitis when the milking system provides it.
* Replace the pedigree kinship approximation with genomic relationships (GRM) from the herd's genotypes and the breed association's evaluations (CDCB NM$ in the US).
* Learn per-cow detection thresholds and conception models from the herd's own insemination outcomes (logistic regression with random cow and technician effects).
* Integrate the herd management system (DairyComp 305, PCDART or a similar system) as the source of truth for events, and write inseminations and treatments back to it.
* Send alerts to the herdsperson's phone. Escalate URGENT health alerts if nobody acknowledges them within 30 minutes.
