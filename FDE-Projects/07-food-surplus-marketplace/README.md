# Urban Food Surplus Redistribution Marketplace

A hyper-local B2B2C marketplace backend. Bakeries, restaurants, grocers, cafes and caterers post surplus food that is close to expiry. Nearby consumers buy it at dynamic, time-decaying discounts, and verified non-profits collect it free using signed driver authorisations. The service guarantees no overselling under concurrent claims, enforces food-safety pickup windows, and schedules reminders plus a no-show release so food is collected before it spoils.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `food_surplus_marketplace.json`: 500 listings across Bengaluru (INR), London (GBP) and Toronto (CAD), plus vendor and charity registries. |
| `app.py` | FastAPI offers and claim service with an asynchronous alert dispatcher. |
| `requirements.txt` | Pinned dependency manifest. |

---

## 1. Hyper-local supply chain engine

```
 VENDOR (POS / app)                         MARKETPLACE (app.py)                                CLAIMANTS
 ──────────────────                         ────────────────────                                ─────────
 list surplus ─► listing                    ┌──────────────────────────────────────┐
  package, allergens, storage,              │ Offer engine                         │ ◄── GET /offers (lat, lon, radius,
  prepared_at, expires_at,                  │  bbox prefilter → haversine          │       category, expiry window,
  pickup window, stock, prices,             │  dynamic price by minutes-to-expiry  │       dietary, allergens, tier)
  charity window, authorised NPOs           │  eligibility per claimant tier       │
                                            └──────────────────┬───────────────────┘
                                                               │
                                            ┌──────────────────▼───────────────────┐
                                            │ Claim engine (per-listing lock)      │ ◄── POST /claim
                                            │  idempotency → tier rules → HMAC     │       consumer: account + payment token
                                            │  driver auth → stock CAS → price →   │       NPO: org + driver + signature
                                            │  deadline → lock token + QR → alerts │
                                            └──────────────────┬───────────────────┘
                                                               │ schedule
                                            ┌──────────────────▼───────────────────┐
 vendor webhook  ◄──────────────────────────│ Alert scheduler (min-heap)           │──────────► push / SMS to claimant
                                            │ dispatcher every 5 s                 │
                                            │ NO_SHOW_RELEASE → stock back if safe │
                                            └──────────────────────────────────────┘
```

### 1.1 Freshness and food-safety model

| Field | Meaning |
|---|---|
| `prepared_at` | When the food was cooked or packed |
| `expires_at` | Hard limit. Nothing may be claimed after it. |
| `safety_margin_minutes` | 15 for HOT_HELD and CHILLED, 5 for AMBIENT |
| `pickup_window_end` | `expires_at − safety_margin`. Pickup deadlines can never go past this. |
| Countdown | `minutes_to_expiry` is recomputed on every request |

Urgency on offers: **CRITICAL** at 30 minutes or less, **HIGH** at 60 minutes or less, **NORMAL** otherwise.

### 1.2 Dynamic pricing matrix

```
regular_price ──► discount_price (50–70 % off) ──► ≤120 min tier ──► ≤60 min tier ──► ≤30 min tier
                                                                                      (never < price_floor = 10 % of regular)
charity_price = 0.00 for verified non-profits
```

The tier is chosen at claim time and returned as `price_tier`. The effective discount percentage is shown on every offer.

---

## 2. Real-time geolocated matching logic

* **Spatial filter.** A bounding-box prefilter (Δlat = r / 111.32 km, Δlon corrected by cos(lat)) followed by exact haversine distance. Radius defaults to `FOODMKT_DEFAULT_RADIUS_KM` (5 km) when a location is given.
* **Expiry window.** Use `min_minutes_to_expiry` (skip items too close to spoiling to reach in time) and `max_minutes_to_expiry` (show only last-call deals).
* **Diet and safety.** `dietary` requires every listed tag; `exclude_allergens` removes any listing containing one of them.
* **Tier-aware results.** With `claimant_type=CONSUMER` or `NON_PROFIT`, only listings that type can claim **right now** are returned. `include_unavailable=true` also shows blocked listings with the reason (for example `CHARITY_EXCLUSIVE_UNTIL_20:29Z`).
* **Sorting.** `distance`, `expiry` (soonest first; the default, so food that is about to be wasted surfaces first), `price`, `discount`.

```bash
KEY="X-API-Key: dev-foodmkt-key-change-me"
curl -s -H "$KEY" "http://localhost:8000/api/v1/marketplace/offers?lat=51.5072&lon=-0.1276&radius_km=4&category=BAKERY&category=CAFE&max_minutes_to_expiry=120&claimant_type=CONSUMER&exclude_allergens=NUTS&sort_by=distance"
```

---

## 3. Multi-tier participant access rules

| Rule | Consumer | Non-profit |
|---|---|---|
| Identity | `account_id` (`acct_` + 6-32 alphanumerics) | `org_id` + `driver_id` + HMAC signature |
| Verification | A payment token (`tok_` + 8-64 alphanumerics) is required when the total is above 0 | The org must be `verified`, listed in the listing's `authorized_org_ids`, and the driver must belong to the org |
| Charity-exclusive window | Blocked until `charity_exclusive_until` (`403 CHARITY_EXCLUSIVE_WINDOW`, with the opening time) | Allowed |
| Quantity | At most `max_units_per_consumer_claim` (2), unless `allow_partial=true` | Bulk; can take the remaining stock with `allow_partial=true` |
| Concurrent claims | `FOODMKT_MAX_ACTIVE_CLAIMS_PER_CONSUMER_LISTING` (1) | Not limited |
| Service area | `FOODMKT_CONSUMER_MAX_DISTANCE_KM` (25 km) when lat/lon are supplied | Not limited |
| Pickup hold | `min(pickup_window_end, now + 60 min)` | `pickup_window_end` |
| Price | The dynamic tier price | `charity_price` (0.00) |

**Driver authorisation signature**

```
signature = HMAC-SHA256(FOODMKT_SIGNING_SECRET, "{listing_id}|{org_id}|{driver_id}|{valid_until ISO-8601 Z}")
```

The server recomputes the signature and compares it in constant time. It is bound to one listing, organisation, driver and expiry, so it can't be replayed elsewhere. In production, issue signatures from the partner portal and rotate the secret through a KMS.

---

## 4. Race-condition-safe stock deduction

* **Per-listing mutex.** Each listing has its own lock. Claims on different listings never contend; claims on the same listing are serialised.
* **Compare-and-decrement.** Inside the lock, the listing is re-read, `available_units ≥ quantity` is checked, and then available goes down, reserved goes up and `inventory_version` goes up by 1, all in one step. The version is returned so clients can detect stale views.
* **Idempotency.** `claim_request_id` (a UUID chosen by the client) maps to the original response. Network retries never double-reserve.
* **Verified behaviour.** In testing, 40 concurrent claims for 1 unit each against a listing with 7 units produced exactly 7 successes and 33 `409 INSUFFICIENT_STOCK` responses. Final available stock was 0 and nothing was oversold.

**Production mapping:** a single-statement conditional update gives the same guarantee across replicas:

```sql
UPDATE listings SET available_units = available_units - :q, reserved_units = reserved_units + :q,
       inventory_version = inventory_version + 1
 WHERE listing_id = :id AND available_units >= :q AND status = 'ACTIVE' AND now() < pickup_window_end
RETURNING available_units, inventory_version;
```

Zero rows returned means sold out or expired.

### Pickup lock token

Each claim returns:

* a `lock_token` (only its SHA-256 is stored server-side);
* a 6-digit `pickup_code` for the counter;
* a signed `qr_payload` (`base64url(json).hmac`) that the vendor app scans offline, checking the claim, listing, quantity and expiry;
* the `pickup_deadline`.

---

## 5. Automated alerts before spoilage

| Alert | When | Audience / channel |
|---|---|---|
| `VENDOR_NEW_CLAIM` | Immediately | Vendor, webhook |
| `PICKUP_REMINDER` | Deadline minus each value in `FOODMKT_REMINDER_OFFSETS_MINUTES` (30 and 10) | Claimant, push |
| `SPOILAGE_WARNING` | `expires_at − (safety margin + 10 min)`, if that falls before the deadline | Claimant, SMS |
| `NO_SHOW_RELEASE` | At the deadline | System. Reserved units go back on sale if the pickup window is still open; otherwise they are written off as spoiled. |

Reminders are skipped once a claim is no longer `RESERVED`. The dispatcher runs every `FOODMKT_DISPATCHER_INTERVAL_SECONDS` in a worker thread, so it never blocks the event loop. Plug FCM, APNs or an SMS gateway into `Marketplace.dispatch_due`.

---

## 6. Build guide

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500        # optional; auto-generated on first boot
uvicorn app:app --host 0.0.0.0 --port 8000
```

If you change `FOODMKT_SIGNING_SECRET`, regenerate the dataset with the same secret (`python dataset_generator.py --signing-secret "$FOODMKT_SIGNING_SECRET"`) so the stored driver signatures still validate.

| Variable (prefix `FOODMKT_`) | Default | Notes |
|---|---|---|
| `API_KEYS` | `["dev-foodmkt-key-change-me"]` | A JSON list |
| `SIGNING_SECRET` | demo value | **Must** be replaced; at least 16 characters |
| `DATA_PATH` | `./food_surplus_marketplace.json` | |
| `CONSUMER_HOLD_MINUTES` | `60` | |
| `CONSUMER_MAX_DISTANCE_KM` | `25` | |
| `MAX_ACTIVE_CLAIMS_PER_CONSUMER_LISTING` | `1` | |
| `REMINDER_OFFSETS_MINUTES` | `[30, 10]` | |
| `DISPATCHER_INTERVAL_SECONDS` | `5` | |
| `DEFAULT_RADIUS_KM` | `5` | |

### Example: non-profit claim

```bash
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/marketplace/claim -d '{
  "claim_request_id": "5b7c1d1e-7a3f-4e0e-8a1c-0f2b9d3e4a55",
  "listing_id": "LST-BLR-00008",
  "claimant": {"type": "NON_PROFIT", "org_id": "NPO-BLR-15EF24", "driver_id": "DRV-15EF24-01",
               "authorization_signature": "<64-hex from the listing>", "signature_valid_until": "<valid_until>"},
  "quantity": 20,
  "allow_partial": true
}'
```

---

## 7. Horizontal scaling strategy

| Layer | Strategy |
|---|---|
| API | Stateless FastAPI pods behind an L7 load balancer, autoscaled on p95 latency and requests per second |
| Inventory | PostgreSQL with the conditional `UPDATE` above. Partition `listings` by city, and index `(city, status, expires_at)`. |
| Geo search | PostGIS `geography(Point)` with a GiST index, or Redis `GEOSEARCH` for hot listings; geohash-6 cells for cache keys. Offers are cached for 5–10 s per (cell, filter hash), because prices change by the minute. |
| Claims burst | During dinner-time flash sales, put claims for hot listings into a queue (Kafka partitioned by `listing_id`) so each listing is handled by one consumer: serial per listing, parallel across listings. |
| Alerts | Persist the schedule to a table (`send_at` index) or to delay queues (SQS delay or Redis ZSET). Run one dispatcher per shard, chosen by leader election. |
| Idempotency | Redis `SET claim:{id} NX EX 86400` stores the response hash |
| Multi-region | Cities are independent markets, so pin each city to its home region. Cross-region traffic is analytics only. |

---

## 8. Security and compliance notes

* **Payments.** Only tokenised references (`tok_` + 8-64 alphanumerics) are accepted, so card data never reaches this service (keeps it out of PCI DSS scope). Capture happens at pickup.
* **Driver signatures and QR payloads** use HMAC-SHA256 with constant-time comparison.
* **Allergens** are carried through to every offer. The consumer app must show them before a claim is confirmed (EU FIC / UK Natasha's Law style labelling for prepacked-for-direct-sale food).
* **Food-safety certificate IDs** are stored per vendor. Block listing creation when a certificate has lapsed (vendor onboarding service).
