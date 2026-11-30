# Subscription Leak Tracker

A FastAPI + Pydantic v2 microservice that turns raw bank and card transactions into a clean subscription inventory. It flags the ways recurring charges leak money: unrequested new charges, silent price hikes, free trials that converted to paid, paid-but-unused services, duplicate services, upcoming annual renewals and charges made after a cancellation.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `subscription_ledger.json`: a fictional merchant catalog plus 500 subscriptions for about 140 users, each with full charge history and noisy card descriptors. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Detection pipeline

```
Bank feed / Open Banking (Plaid, TrueLayer, Account Aggregator) ──► POST /api/v1/transactions/scan
   │
   ├─ 1 Validate: ids, amounts (Decimal, 2 dp), dates ≤ as_of; drop refunds (amount ≤ 0) and duplicate ids
   ├─ 2 Normalise descriptors
   │     "PAYPAL *STREAMFLIX 866-579-7172 CA"  →  "STREAMFLIX"
   │     strips processor prefixes (PAYPAL *, SQ *, GOOGLE *, APPLE.COM/BILL, ACH, POS), phone numbers,
   │     store numbers (#2231), tokens containing digits, .COM/.NET, trailing state codes
   ├─ 3 Resolve merchant: catalog index (full key, first word, first two words) else normalised string
   ├─ 4 Cadence: median interval of paid charges → WEEKLY 7d | MONTHLY 30.4d | QUARTERLY 91.3d | ANNUAL 365.25d
   │     regularity = share of intervals within tolerance (±2 / ±4 / ±10 / ±15 days)
   ├─ 5 Confidence = regularity × (1 − min(CV of amounts, 1)) × √min(1, n/4)  (+0.15 for catalog merchants)
   ├─ 6 Flags & alerts (below), duplicate-category analysis, savings totals
   └─ 7 Merge with the user's known subscriptions (KNOWN_SUBSCRIPTION vs NEW_SUBSCRIPTION)
```

### Alerts raised by `/transactions/scan`

| Code | Severity | Trigger |
|---|---|---|
| `CHARGED_AFTER_CANCELLATION` | CRITICAL | A known subscription was cancelled, but there are charges after `cancelled_at`. Dispute with the card issuer. |
| `PRICE_INCREASE` | WARNING | The latest charge is more than 5% above the median of earlier paid charges. The annual impact is calculated. |
| `TRIAL_CONVERTED_TO_PAID` | WARNING | A trial charge of $1.00 or less was followed by a full charge 3–35 days later |
| `PAYING_BUT_UNUSED` | WARNING | A known subscription has not been used for 45 days or more |
| `ANNUAL_RENEWAL_DUE` | WARNING | An annual charge is expected within 28 days. `action_by` is the renewal date minus the notice days minus 1. |
| `NEW_RECURRING_CHARGE` | INFO | Recurring, not in the inventory, and first seen within 60 days |
| `DUPLICATE_SERVICES` | INFO | Two or more active services in one category. The alert shows the saving from keeping only the cheapest. |

### Inventory flags and waste score (`GET /subscriptions`)

The inventory flags are `UNUSED`, `PRICE_INCREASE`, `DUPLICATE_CATEGORY`, `RENEWAL_DUE_SOON`, `TRIAL_ENDING`, `CONVERTED_FROM_TRIAL` and `CHARGED_AFTER_CANCELLATION`.

The waste score runs from 0 to 100 and is the sum of:

* unused for 90 days or more: 50 (unused for 45 days or more: 35);
* a duplicate in the same category: 20;
* a price increase: 15;
* an annual renewal due soon: 15;
* zero sessions in the last 30 days: 10.

Monthly cost is normalised as `price × 30.4375 / cadence_days`. Every amount is `Decimal`, serialised as a string.

---

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py            # optional; generated on first boot if missing
uvicorn app:app --port 8000            # Swagger UI at /docs
```

| Variable (prefix `SUBS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-subs-key-change-me"]` | A JSON list. Replace it before deploying. |
| `DATASET_PATH` | `./subscription_ledger.json` | |
| `UNUSED_AFTER_DAYS` | `45` | |
| `RENEWAL_WARNING_DAYS` | `14` | The scan window for annual renewals is twice this value |
| `PRICE_INCREASE_THRESHOLD_PCT` | `5.0` | |
| `MIN_RECURRING_CONFIDENCE` | `0.55` | |
| `TRIAL_MAX_AMOUNT` | `1.00` | Authorisation-sized charges are treated as trials |
| `MAX_TRANSACTIONS_PER_SCAN` | `5000` | Larger batches return 413 |

### Examples

```bash
KEY="X-API-Key: dev-subs-key-change-me"
# Highest-waste subscriptions across all users
curl -s -H "$KEY" "http://localhost:8000/api/v1/subscriptions?min_waste_score=35&sort_by=waste_score"
# A user's annual renewals in the next two weeks
curl -s -H "$KEY" "http://localhost:8000/api/v1/subscriptions?user_id=USR-XXXXXXXX&cadence=ANNUAL&renewing_within_days=14"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/transactions/scan -d '{
  "scan_id": "5d0f8a52-31c4-4d2b-9a77-0c2e1b8f4a10",
  "user_id": "USR-XXXXXXXX",
  "transactions": [
    {"transaction_id": "t1", "posted_date": "2026-07-03", "amount": "15.49", "descriptor": "STREAMFLIX.COM"},
    {"transaction_id": "t2", "posted_date": "2026-08-03", "amount": "15.49", "descriptor": "PAYPAL *STREAMFLIX"},
    {"transaction_id": "t3", "posted_date": "2026-09-03", "amount": "17.99", "descriptor": "STREAMFLIX 866-579-7172 CA"}
  ]
}'
```

---

## 3. Data lifecycle and privacy

* **Transactions are processed, not stored.** A scan's raw transactions exist only for the length of the request. Only the derived result is cached, keyed by `scan_id`, for idempotent retries.
* **Inventory** records are kept until the account closes. Charge history is trimmed to 24 months.
* **Regulations.** Card and account data fall under GLBA in the US, PSD2 and GDPR in the EU, and the RBI Account Aggregator framework in India. Use read-only, consented data-access tokens. Never store PANs; only the last four digits are kept.
* **Pseudonymity.** User IDs are pseudonymous, and request bodies are never logged.

---

## 4. Production hardening

* **Descriptor intelligence.** Enrich normalisation with network-provided merchant IDs and MCC codes. Keep a crowd-sourced descriptor-to-merchant map, reviewed by humans.
* **Scale.** Scans are O(n log n) in the number of transactions. Partition by user and run nightly incremental scans on new transactions only, carrying forward each merchant's interval state.
* **Actions.** Integrate cancellation deep links and card-issuer controls (virtual card lock, merchant block) so users can act on an alert in one tap.
* **Quality.** The dataset's `synthetic_scenario` field gives labelled cases for regression-testing precision and recall whenever the heuristics change.
