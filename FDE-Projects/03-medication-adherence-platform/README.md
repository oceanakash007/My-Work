# Visual Pill Recognition & Medication Adherence Verification Platform

A FastAPI + Pydantic v2 gateway. Edge devices (smart pillboxes with a camera, or a phone app) send on-device pill recognition results to it. The gateway checks them against the prescribed regimen, records adherence in a tamper-evident log, and routes escalating alerts to caregivers when a dose is wrong or missed.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> **Clinical safety notice.** This is reference software running on synthetic data. It is **not** a cleared medical device. Before any clinical use you would need regulatory classification (FDA SaMD / EU MDR Rule 11), clinical validation of the recognition model, an ISO 14971 hazard analysis, IEC 62304 lifecycle controls, and sign-off from a clinical safety officer. Pill appearances in the dataset are fictional and must never be used to identify a real medication.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `patient_medication_schedules.json`: 500 synthetic, de-identified schedules for about 110 patients. |
| `app.py` | Gateway API, verification engine, missed-dose sweeper, alert router and audit chain. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. System pipeline

```
┌──────────────── EDGE (pillbox / phone) ────────────────┐      ┌──────────────── CLOUD GATEWAY (app.py) ────────────────┐
│ Lid-open sensor ─► compartment_index                   │      │ 1 Auth (X-API-Key, constant time) + rate limit         │
│ Camera frame ─► on-device detector (TFLite/CoreML)     │      │ 2 Pydantic v2 validation (strict, extra=forbid)        │
│   per pill: shape, dominant colours (hex), L×W×T mm,   │ TLS  │ 3 Ownership: schedule ↔ patient ↔ pillbox device       │
│   imprint OCR, confidence                              │─────►│ 4 Inline missed-dose sweep for this patient            │
│ Frame hashed (SHA-256), image stays on device          │      │ 5 Dose-instance resolution (cron, patient TZ)          │
│ Outbox with verification_id (UUIDv4) for retries       │      │ 6 Appearance matching (ΔE*ab, shape, size, imprint)    │
└────────────────────────────────────────────────────────┘      │ 7 Decision ladder ─► outcome + adherence status        │
                                                                │ 8 Alert engine ─► escalation plan + routing tokens     │
┌──────────── BACKGROUND SWEEPER (every 60 s) ───────────┐      │ 9 Hash-chained audit entry                             │
│ for each active schedule:                              │      │10 Idempotency cache (replay on retry)                  │
│   window closed AND no check-in ─► MISSED_DOSE alert   │─────►└────────────────────────┬───────────────────────────────┘
└────────────────────────────────────────────────────────┘                               │ CaregiverAlert (routing tokens)
                                                                                         ▼
                                                     ┌───── Notification service (SMS / push / voice / email) ─────┐
                                                     │ L1 PRIMARY now · L2 SECONDARY +15–30 min · L3 CARE TEAM      │
                                                     │ P1: primary + secondary at once, timers halved               │
                                                     └──────────────────────────────────────────────────────────────┘
```

### 1.1 Dose-instance model

Each schedule has a 5-field cron string (for example `0 8,20 * * *` for twice daily, or `0 8 * * 3` for weekly methotrexate). The cron is evaluated in the patient's IANA time zone. Every firing becomes a **dose instance** with a stable ID: `DI-sha256(schedule_id|UTC minute)`.

```
          grace_before                         grace_after
   ◄──────────────────────►◄─────────────────────────────────────►
───┼───────────────────────┼──────────────┼──────────────────────┼──────► time
 opens               scheduled_for    +15 min                 closes
 UPCOMING   │   DUE_NOW    │ OVERDUE_IN_GRACE (ON_TIME → LATE)   │ MISSED (sweeper alert)
```

Time-critical drugs (for example carbidopa/levodopa for Parkinson's) get a ±15 minute window. High-alert drugs (anticoagulants, methotrexate) have `grace_after` capped at 60 minutes.

### 1.2 Appearance matching

| Signal | Method | Weight |
|---|---|---|
| Shape | Exact match = 1.0; known confusable pairs get partial credit (oblong↔capsule-shaped 0.8, oval↔oblong 0.6) | 0.30 |
| Colour | sRGB → CIE L\*a\*b\* (D65). For each expected colour region, ΔE\*ab to the nearest detected colour; the worst region is used. Passes when ΔE ≤ 18. | 0.35 |
| Size | Length and width within max(0.8 mm, 10%); thickness within max(0.6 mm, 15%) | 0.25 |
| Imprint | Alphanumeric normalisation, then Levenshtein distance ≤ 1 | 0.10 (weights renormalised if no OCR) |

A detection is classified as follows:

* **UNCERTAIN** if its confidence is below 0.60.
* **FOREIGN** if an imprint was read at confidence ≥ 0.85 and is 3 or more edits away from the expected imprint.
* **MATCH** if the score is ≥ 0.80, the colour passes and the shape score is ≥ 0.5.
* **FOREIGN** in every other case.

### 1.3 Decision ladder (patient-safety order)

| # | Condition | Outcome | Adherence | Alert |
|---|---|---|---|---|
| 1 | Wrong compartment opened | `WRONG_COMPARTMENT` | REJECTED | P2, or P1 if the opened compartment holds a high-alert drug |
| 2 | No dose due nearby | `NO_DOSE_DUE` | REJECTED | P1 `OFF_SCHEDULE_DOSE_ATTEMPT` for high-alert or weekly drugs (prevents daily methotrexate) |
| 3 | Dose already taken | `DUPLICATE_DOSE_ATTEMPT` | REJECTED | P1 for critical drugs, otherwise P2 |
| 4 | Before the window opens | `EARLY_ATTEMPT` | REJECTED | P1 only if a foreign pill is present |
| 5 | Nothing detected | `NO_PILLS_DETECTED` | PENDING_RETRY | none |
| 6 | Any foreign pill | `WRONG_MEDICATION` | NOT_TAKEN | **P1** |
| 7 | Not enough matches and uncertain detections remain | `LOW_CONFIDENCE_RETAKE` | PENDING_RETRY | `REPEATED_LOW_CONFIDENCE` after 3 retries |
| 8 | Matched count ≠ prescribed count | `WRONG_DOSE_COUNT` | NOT_TAKEN | P1 if too many (overdose risk), P2 if too few |
| 9 | All match | `VERIFIED_TAKEN` or `VERIFIED_TAKEN_LATE` | TAKEN or TAKEN_LATE | `LATE_DOSE_TAKEN` if late or previously marked missed; `REFILL_REQUIRED` when stock falls to the threshold |

### 1.4 Failover alert logic

* **Mismatch path.** Steps 1–8 of the ladder raise alerts in the same request, and the response returns them in `alerts_raised`.
* **Silent path.** If a window expires with no check-in, the background sweeper (and an inline per-patient sweep on every call) records `MISSED` and raises a `MISSED_DOSE` alert. The alert is P1 for high-alert and time-critical drugs, and P2 otherwise.
* **Escalation plan.** Every alert carries `escalation[]`. Each step lists `notify_role`, `caregiver_id`, `channel`, `routing_token`, a fallback channel and token, and `notify_at`. P1 alerts notify the primary and secondary caregivers at the same moment and halve the escalation timers. `ack_deadline` is 10, 30 or 120 minutes for P1, P2 and P3.
* **Deduplication.** Each alert has `dedup_key = sha256(type|schedule|dose_instance)`, so retries never page a caregiver twice.

---

## 2. Data compliance guidelines (HIPAA / GDPR)

### 2.1 Privacy patterns built into the code

| Pattern | Where |
|---|---|
| **Data minimisation at the edge.** Images never leave the device. Only geometric and colour features plus `image_sha256` are sent. | `AdherenceVerificationRequest` |
| **De-identification.** Patients are pseudonymous IDs (`PT-` + 10 hex characters) with an age band and time zone only. There are no names, dates of birth or addresses (in the spirit of HIPAA Safe Harbor §164.514(b)). | Dataset and models |
| **Pseudonymised logs.** Patient IDs are salted-hashed (`phi_hash`) before logging. Request bodies are never logged. Validation errors do not echo submitted values. | `phi_hash`, `validation_exc` |
| **Audit controls (§164.312(b)).** An append-only, SHA-256 hash-chained audit log, with chain verification exposed on `/health`. | `AuditLog` |
| **Integrity (§164.312(c)).** Idempotent verification IDs, strict schemas, and ownership checks between patient, schedule and device. | `verify` |
| **Transmission security (§164.312(e)).** HSTS, `Cache-Control: no-store` and `Pragma: no-cache` on every response. TLS is terminated at the ingress. | Middleware |
| **Minimum necessary in notifications.** Alert parameters contain the drug, time and counts, never the patient's identity or other conditions. `phi_minimized=true`. | `AlertEngine` |
| **Consent flags.** `consent_telemetry` and `consent_caregiver_sharing` are stored per patient. Check them in the notification service before sending. | Dataset |

### 2.2 Operational requirements before going live

1. **BAAs** with your cloud provider, notification vendors (SMS, voice, push) and log processor.
2. **Encryption.** AES-256 at rest with KMS-managed keys; TLS 1.2+ (1.3 preferred) in transit; mTLS between the gateway and the notification service.
3. **Access control.** Replace static API keys with OAuth 2.0 / OIDC. Edge devices use device-bound certificates (mTLS); caregivers and clinicians use SMART-on-FHIR scopes.
4. **GDPR.** The lawful basis is Art. 9(2)(h) (health care), with explicit consent for caregiver sharing. Run a DPIA. Support data subject rights (access, export as FHIR `MedicationAdministration`, erasure balanced against medical record retention). Keep EU residents' data in EU regions.
5. **Retention.** Keep adherence records and audit logs for the retention period your jurisdiction requires (HIPAA documentation rules call for 6 years; medical records laws vary). Purge idempotency caches and the in-memory ledger according to policy.
6. **Breach response.** Monitor `audit_chain_valid`. Ship audit entries to WORM storage (S3 Object Lock, Azure immutable blobs).

---

## 3. Architectural wiring schema

```
                    ┌─────────────┐   mTLS    ┌────────────────────┐
  Pillbox / phone ──►  API GW/WAF ├──────────►│ Gateway (this app) │──┐
                    └─────────────┘           │  N stateless pods  │  │ alerts (outbox)
                                              └───────┬────────────┘  ▼
                                                      │        ┌──────────────┐   ┌─────────────────┐
                    ┌──────────────────────┐          │        │ Kafka/SQS     ├──►│ Notification svc│──► SMS/Push/Voice
                    │ PostgreSQL (RLS by   │◄─────────┤        │ alert topic   │   │ (routing tokens) │
                    │ tenant) – schedules, │          │        └──────────────┘   └─────────────────┘
                    │ adherence, alerts    │          │
                    └──────────────────────┘          ▼
                    ┌──────────────────────┐   ┌──────────────┐     ┌───────────────────────────┐
                    │ Redis – idempotency, │   │ Audit stream │────►│ WORM store / SIEM          │
                    │ sweep leader lock    │   │ (hash chain) │     └───────────────────────────┘
                    └──────────────────────┘   └──────────────┘
  EHR (FHIR R4) ──► MedicationRequest sync ──► schedules      adherence ──► MedicationAdministration
```

The reference implementation keeps everything in memory so it runs immediately. The classes map one-to-one onto the production stores: `ScheduleRepository` → PostgreSQL, `LedgerState` → PostgreSQL plus Redis, `AuditLog` → append-only table plus WORM export, and `AlertEngine.raise_alert` → a transactional outbox.

---

## 4. Installation parameters

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500                 # optional; generated on first boot if missing
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1  # see §5 before raising workers
```

| Variable (prefix `MEDADH_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-medadh-key-change-me"]` | A JSON list. Must be replaced. |
| `SCHEDULES_PATH` | `./patient_medication_schedules.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Set to `false` in production. |
| `MIN_DETECTION_CONFIDENCE` | `0.60` | Below this, a detection is UNCERTAIN. |
| `MATCH_SCORE_THRESHOLD` | `0.80` | |
| `COLOR_DELTA_E_TOLERANCE` | `18.0` | ΔE\*ab; tune to the camera and lighting. |
| `SIZE_TOLERANCE_RATIO` / `SIZE_TOLERANCE_FLOOR_MM` | `0.10` / `0.8` | |
| `MAX_LOW_CONFIDENCE_RETRIES` | `3` | |
| `SWEEP_INTERVAL_SECONDS` | `60` | |
| `MISSED_LOOKBACK_MINUTES` | `120` | How far back the sweeper looks (also bounds start-up flooding). |
| `MAX_DUE_WINDOW_HOURS` | `168` | |
| `ACK_DEADLINE_MINUTES_P1/P2/P3` | `10/30/120` | |
| `CORS_ORIGINS` | `[]` | Disabled by default; this API is meant for devices, not browsers. |

### Example: doses due in the next 2 hours for one patient

```bash
curl -s -H "X-API-Key: dev-medadh-key-change-me" \
  "http://localhost:8000/api/v1/schedules/due?patient_id=PT-XXXXXXXXXX&window_start=2026-10-04T06:00:00%2B05:30&window_end=2026-10-04T08:00:00%2B05:30"
```

Filters: `status` (repeatable), `pillbox_device_id`, `high_alert_only`, `time_critical_only`, `page`, `page_size`.

### Example: verification payload

```json
{
  "verification_id": "6a0f1c1e-3c39-4f53-8c43-4b7b8f8a1d2e",
  "schedule_id": "SCH-00004",
  "patient_id": "PT-CF80BF8BA2",
  "pillbox_device_id": "PBX-379459",
  "compartment_index": 4,
  "captured_at": "2026-10-05T08:05:00+11:00",
  "model": {"name": "pillnet-edge", "version": "3.2.1"},
  "image_sha256": "9f2c4b1e5d7a8c3f0e6b2d9a1c4e7f8b3a5d6c9e2f1b4a7d8c0e3f6a9b2c5d8e",
  "detections": [
    {"shape": "TRIANGLE", "colors_hex": ["#F0CF4F"], "length_mm": 6.9, "width_mm": 6.7,
     "thickness_mm": 5.1, "imprint_text": "ME593", "confidence": 0.94}
  ]
}
```

The response contains `outcome`, `adherence_status`, `instruction_to_patient` (shown on the device), `timing`, a per-detection `match` breakdown, `alerts_raised`, `missed_dose_alerts`, `inventory` and `audit_hash`.

---

## 5. System scaling architecture

| Concern | Reference behaviour | Production pattern |
|---|---|---|
| Concurrency | Each verification's decision ladder runs under one re-entrant lock, so a dose cannot be recorded as TAKEN twice. | `SELECT * FROM <table> WHERE id = :id FOR UPDATE` on the dose-instance row, or a unique constraint on `(dose_instance_id, status='TAKEN')`. |
| Sweeper | One asyncio task per process | Run exactly one sweeper per tenant shard by electing a leader (Redis `SET NX PX` or a Postgres advisory lock). Index `next_deadline_at` so each sweep is an index scan. |
| Multiple workers | Use `--workers 1` (state lives in memory) | Move state to Postgres and Redis, then scale pods horizontally behind the gateway. |
| Fan-out | Alerts are returned inline | Transactional outbox → Kafka topic `caregiver-alerts`, partitioned by `patient_id`, with at-least-once delivery and consumer-side deduplication on `dedup_key`. |
| Cron expansion | O(days × times) per schedule per query | Pre-materialise dose instances 48 hours ahead in a `dose_instances` table, refreshed nightly and on schedule changes. |
| Multi-tenancy | Not applicable | Row-level security by `tenant_id`, per-tenant KMS keys, regional data residency. |
| Availability target | Not applicable | 99.95% for the verify endpoint. The edge device caches the next 48 hours of due doses and the last result, so offline verification keeps working and syncs later. |
