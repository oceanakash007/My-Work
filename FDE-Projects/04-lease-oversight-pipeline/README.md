# Automated Lease Document Parsing & Notification Management Pipeline

This engine watches every corporate lease for notice deadlines. Executed lease PDFs go through an asynchronous parsing pipeline that turns them into structured contract records. The engine (`app.py`) computes business-day-adjusted notice deadlines, escalated rent, and exposure to auto-renewal, missed-notice penalties and holdover. It then runs a multi-stage escalation ladder (90/60/30 days by default) and emits prioritised, de-duplicated communication actions.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `corporate_lease_inventory.json`: 500 leases plus document-extraction metadata, generated from a fixed seed. |
| `app.py` | FastAPI risk dashboard and alert-processing engine. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Asynchronous document parsing architecture

The service in this repo consumes the **output** of the parsing pipeline. Each record's `document` block holds the provenance: `source_file`, `sha256`, `extraction_engine`, `overall_confidence`, `low_confidence_fields`, `clauses_extracted`, `parsed_at` and `human_verified`. The production pipeline that produces those records looks like this:

```
 ┌──────────┐  PUT   ┌─────────────┐ event  ┌──────────────┐        ┌───────────────────────────┐
 │ CLM / DMS│──────► │ Object store │──────► │ Ingest queue  │──────► │ Worker pool (autoscaled)   │
 │ e-sign   │ (PDF)  │ (WORM, KMS)  │ (SQS/  │ (DLQ after 5) │        │ 1 sha256 + dedupe          │
 └──────────┘        └─────────────┘  Kafka) └──────────────┘        │ 2 OCR (layout-aware)       │
                                                                     │ 3 Clause segmentation      │
                                                                     │ 4 Field extraction         │
                                                                     │   (rules + ML/LLM, each    │
                                                                     │    field has a confidence) │
                                                                     │ 5 Schema validation        │
                                                                     │   (the Lease Pydantic model)│
                                                                     └─────────────┬─────────────┘
                                                                                   │
                         confidence ≥ 0.85 and all key clauses found               │  otherwise
                    ┌──────────────────────────────────────────────┐               ▼
                    │ Contract store (PostgreSQL)                  │◄──── Human review queue
                    │ leases, document provenance, alert state     │      (lease admin verifies,
                    └───────────────────────┬──────────────────────┘       sets human_verified)
                                            │
                         ┌──────────────────▼─────────────────┐   daily 06:00 local + on demand
                         │ Lease Oversight Engine (app.py)    │◄─────────── Scheduler (cron)
                         │ GET  /leases/risk-dashboard        │
                         │ POST /leases/process-alert         │──► Outbox ──► Email / chat / pager
                         └────────────────────────────────────┘
```

**Design rules**

* **Idempotent ingest.** A document's identity is its SHA-256 hash. Re-uploading the same file is a no-op; a new version creates a new revision.
* **At-least-once workers.** Each stage writes its results under a `(sha256, stage)` key, so retries never duplicate work. A message goes to the dead-letter queue after 5 failed attempts.
* **Confidence gating.** The engine never silently trusts a low-confidence extraction. `requires_document_review` is set when overall confidence is below `LEASE_REVIEW_CONFIDENCE_THRESHOLD`, when any key field has low confidence, when the `NOTICE` clause is missing, or when `auto_renew=true` but no `AUTO_RENEWAL` clause was extracted. For leases inside the escalation horizon, `process-alert` adds a `DOCUMENT_REVIEW_REQUIRED` action.

---

## 2. Notification priority escalation

### 2.1 Key dates

```
commencement ─────────────── term ─────────────── expiration
                                     ◄── notice_period_days ──►
                          notice_deadline (moved to the PRECEDING business day
                          if it lands on a weekend or a LEASE_HOLIDAYS date)
        ◄─90d─►◄─60d─►◄─30d─►│
   WATCH   WARNING   CRITICAL │ PENALTY_ZONE (deadline passed, notice not served) │ HOLDOVER (past expiration)
```

Stages are counted back from the **notice deadline**, not from expiration. A lease that needs 180 days' notice and expires in 200 days is therefore 20 days from its deadline: that is CRITICAL.

### 2.2 Risk tiers

| Tier | Rule |
|---|---|
| `CLOSED` | Status is `TERMINATED` or `EXPIRED` |
| `HOLDOVER` | Past the expiration date while not closed |
| `NOTICE_SENT` | A notice is on record (resolved) |
| `PENALTY_ZONE` | Deadline passed with no notice. The lease auto-renews, or a missed-notice penalty applies. |
| `CRITICAL` | ≤ `LEASE_CRITICAL_THRESHOLD_DAYS` (30) days to the deadline |
| `WARNING` | ≤ `LEASE_WARNING_THRESHOLD_DAYS` (60) days |
| `WATCH` | ≤ the first value in the contract's own `alert_escalation_days` list |
| `SAFE` | Anything else |

### 2.3 Escalation ladder

| Priority | Trigger | Channels | To | Cc |
|---|---|---|---|---|
| `P3_NORMAL` | A stage above 60 days (for example 90 or 120) is reached | Email | Primary POC | — |
| `P2_HIGH` | The 60-day stage, or document review needed | Email | Primary + secondary POC | — |
| `P1_URGENT` | A stage at 30 days or less | Email + chat webhook | Primary + secondary POC | Legal counsel |
| `P0_IMMEDIATE` | Penalty zone or holdover | Email + chat + pager | Primary + secondary POC | Legal, finance approver, executive list |

**State machine guarantees**

* **Exactly-once per stage per renewal cycle.** Dispatched stages are stored under `contract_id | expiration_date`. When a lease renews and its expiration moves, the ladder re-arms by itself.
* **Catch-up consolidation.** If the engine first sees a lease 20 days before its deadline, it sends **one** P1 action with `skipped_stages=[90, 60]` instead of three emails at once.
* **Concurrency safety.** Runs are serialised under a lock, so two schedulers firing at the same moment cannot double-dispatch.
* **Dry runs.** `dry_run=true` returns the exact actions without changing any state. Use it for previews and change approvals.
* **Holdover cadence.** One P0 holdover action per calendar month.

### 2.4 Exposure model

| Field | Formula |
|---|---|
| `current_monthly_cost` | `base × (1 + pct)^(whole years since commencement)`. FIXED_PCT uses the contract rate; CPI_CAPPED uses `min(LEASE_CPI_ASSUMPTION_PCT, cap)`. |
| `auto_renewal_commitment` | `monthly × renewal_term_months` (when a renewal is still available) |
| `missed_notice_penalty` | `monthly × missed_notice_penalty_months` |
| `holdover_monthly_cost` | `monthly × holdover_rate_multiplier` |
| `early_termination_fee` | `remaining_obligation × early_termination_fee_pct` |
| `exposure_at_risk` | Holdover: the monthly premium. Auto-renew: the renewal commitment. Otherwise: penalty + holdover premium. |

All money is `Decimal`, rounded half-up to the cent, and serialised as JSON strings.

---

## 3. Configuration run-book

### 3.1 Install and run

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500        # optional; generated on first boot when missing
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 3.2 Environment variables (prefix `LEASE_`)

| Variable | Default | Notes |
|---|---|---|
| `API_KEYS` | `["dev-lease-key-change-me"]` | A JSON list. Must be replaced. |
| `INVENTORY_PATH` | `./corporate_lease_inventory.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Set to `false` in production. |
| `CRITICAL_THRESHOLD_DAYS` / `WARNING_THRESHOLD_DAYS` | `30` / `60` | Critical must be lower than warning (validated at boot). |
| `CPI_ASSUMPTION_PCT` | `3.20` | Used for CPI_CAPPED escalation. |
| `HOLIDAYS` | `[]` | e.g. `["2026-11-26","2026-12-25"]` |
| `EXECUTIVE_ESCALATION_EMAILS` | CFO office and GC | Cc'd on every P0 action |
| `REVIEW_CONFIDENCE_THRESHOLD` | `0.85` | |
| `MAX_CONTRACTS_PER_RUN` | `5000` | Larger runs return 413. |
| `RATE_LIMIT_PER_MINUTE` | `300` | |

### 3.3 Daily operation

1. **06:00 local:** the scheduler calls `POST /process-alert` with `{"as_of": "<now with offset>", "requested_by": "scheduler@corp.example"}`.
2. The outbox worker delivers each action, keyed by its `idempotency_key` so retries are safe.
3. Lease administrators work from `GET /risk-dashboard?risk_tier=CRITICAL&risk_tier=PENALTY_ZONE&sort_by=severity`.
4. When a notice is served, the contract system sets `notice_window.notice_sent_date` and `status=NOTICE_SENT`. The lease drops out of the ladder.
5. To simulate the future (for example, quarter-end planning), POST with a future `as_of` and `dry_run=true`.

### 3.4 Examples

```bash
KEY="X-API-Key: dev-lease-key-change-me"

# Chronological timeline for the next 120 days, real estate only, auto-renewing leases
curl -s -H "$KEY" "http://localhost:8000/api/v1/leases/risk-dashboard?horizon_days=120&asset_category=REAL_ESTATE&auto_renew=true"

# Everything already in a penalty zone or holdover, largest exposure first
curl -s -H "$KEY" "http://localhost:8000/api/v1/leases/risk-dashboard?risk_tier=PENALTY_ZONE&risk_tier=HOLDOVER&sort_by=exposure"

# Preview today's alert run
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/leases/process-alert \
  -d '{"as_of":"2026-10-04T06:00:00+05:30","requested_by":"lease.ops@corp.example","dry_run":true}'
```

Dashboard filters: `as_of`, `horizon_days`, `risk_tier`, `contract_status` and `asset_category` (all repeatable), `lessee`, `lessor`, `auto_renew`, `requires_review`, `min_exposure`, `include_closed`, `sort_by` (`chronological` | `exposure` | `severity`), `page` and `page_size`. Leases in `PENALTY_ZONE` or `HOLDOVER` always appear, whatever the horizon.

---

## 4. System data layout

```
Lease
├── contract_id            LSE-{RE|HE|IT}-{commencement year}-{seq}
├── lessee                 entity_name, legal_entity_identifier (ISO 17442-shaped), business_unit, cost_center
├── lessor                 entity_name, vendor_id
├── asset                  category (REAL_ESTATE|HEAVY_INDUSTRIAL_GEAR|IT_FLEET), description, location, asset_tag
├── dates                  contract_execution_date ≤ commencement_date < expiration_date, term_months
├── renewal                auto_renew, renewal_term_months, max_renewals, renewals_exercised
├── notice_window          notice_period_days, notice_method, business_day_adjustment, notice_sent_date
├── penalties              missed_notice_penalty_months, early_termination_fee_pct, holdover_rate_multiplier
├── financials             base_monthly_cost, escalation_type, annual_escalation_pct, escalation_cap_pct, deposit
├── alert_escalation_days  strictly descending, e.g. [90, 60, 30] or [120, 90, 60, 30]
├── contacts               primary / secondary POC, legal counsel, finance approver (EmailStr-validated)
├── status                 ACTIVE | IN_RENEWAL_NEGOTIATION | NOTICE_SENT | HOLDOVER | EXPIRED | TERMINATED
└── document               provenance plus extraction confidence (see §1)
```

Suggested relational mapping: `leases` (one row per contract revision), `lease_documents` (by SHA-256), `alert_dispatch(contract_id, cycle_expiration, token, dispatched_at, run_id)` with a unique key on `(contract_id, cycle_expiration, token)`, and `actions_outbox`.

---

## 5. Hardening for enterprise cloud environments

* **Identity.** Replace API keys with OIDC (Entra ID or Okta) client credentials for the scheduler and user tokens for the dashboard. Enforce row-level security by business unit.
* **Secrets.** Load API keys, SMTP credentials and webhook URLs from a vault (AWS Secrets Manager, Azure Key Vault), never from images.
* **Exactly-once dispatch at scale.** Persist dispatched tokens with the unique constraint above and insert into the outbox in the same transaction. The in-memory lock in this reference service becomes a database transaction or advisory lock.
* **Time correctness.** Every evaluation is pinned to an explicit `as_of` with a timezone offset (naive timestamps are rejected). Holidays are configuration. The business-day rule is per contract (`PRECEDING` or `NONE`).
* **Data protection.** Lease PDFs live in WORM object storage encrypted with KMS. The API returns only derived fields and the document hash, never document contents.
* **Resilience.** The engine is stateless apart from dispatch state, so it can run as N replicas behind a load balancer with health checks on `/health`. The alert job is a singleton, protected by a leader lock.
* **Observability.** Every response carries `X-Request-ID` and `X-Process-Time-Ms`. Run logs record `run_id`, actor hash, `as_of`, the number of contracts evaluated, actions and suppressed duplicates. Alert on `PENALTY_ZONE` count > 0 and on scheduler runs that are missed (no run for over 26 hours).
* **Change control.** Escalation thresholds and executive lists are versioned configuration, and changes are previewed with `dry_run=true` before rollout.
