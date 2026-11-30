# Airline Disruption Re-accommodation

A FastAPI + Pydantic v2 engine for an airline's irregular-operations (IRROPS) day. It applies the day's cancellations and delays to the schedule, finds the bookings whose itinerary is actually broken, ranks the affected passengers, searches the remaining network for re-protection inside real seat inventory and minimum connecting times, and prices each option: EU Regulation 261/2004 compensation, care and downgrade reimbursement, US DOT refund eligibility and 14 CFR part 250 denied-boarding exposure.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `irrops_day.json`: 18 airports, ~324 flights over two operating days, ~34 disruptions, the compensation rule tables, and 500 PNRs (~1 060 passengers) with seeded ground truth. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Impact detection

Each flight is loaded with its disruption applied: a cancellation keeps the schedule times and the status `CANCELLED`; a delay takes the new departure, and the new arrival when the notice carries one. A notice without an ETA is estimated as `new departure + scheduled block time` and flagged `eta_estimated`, because that is all the desk knows at the time. The dataset's seeded `MISCONNECT_INTL_MCT` cases, where the gap clears the domestic MCT but not the international one, must fall out of the MCT rule alone.

```
connection ok   arrival(inbound) + MCT <= departure(outbound)
MCT             the hub's domestic value when origin(inbound), hub and destination(outbound) share
                one customs/immigration area (US, SCHENGEN, IE); its international value otherwise
status          CANCELLED_SEGMENT any segment cancelled | MISCONNECT first connection failing the
                MCT test | DELAYED every connection still legal | UNAFFECTED no disruption
```

## 2. Passenger priority

The queue is ordered by score, then by fare per passenger, then by PNR for determinism.


| Component | Points | Note |
|---|---|---|
| `UMNR` (unaccompanied minor) | 2000 | Dominates every other component |
| Assistance SSR (`WCHR`, `WCHC`, `BLND`, `DPNA`) | 800 | Above any combination of the rows below |
| Loyalty tier | 400 / 300 / 150 / 0 | `PLATINUM` / `GOLD` / `SILVER` / `NONE` |
| Onward international connection | 200 | More than one segment and a border crossing |
| Family or linked party | 100 | |
| Cabin bought | 75 / 40 / 0 | J / W / Y |

Parties linked across PNRs move together on one itinerary or stay together unprotected; a selected PNR pulls in the other impacted PNRs of its party.

## 3. Re-accommodation search

```
replan from     the origin when the notice precedes the first open departure (announced +
                MIN_NOTICE_MINUTES), otherwise the connecting airport
search window   SEARCH_WINDOW_HOURS from the ready time (same-day and next-day)
stops           max(MAX_STOPS, remaining original segments), capped for UMNR; via hubs only
connections     MCT + 30 min for UMNR, + 15 min for assistance SSRs; layover <= 8 h, relaxed to
                23 h only when nothing else fits (the hotel is then priced)
seats / cabin   capacity - seats_sold per cabin per party member; the best cabin at or below the
                one bought, a lower one only with allow_downgrade
score           max(0, arrival delay) + 45 x stops + 180 x cabin steps below the cabin bought
```

Allocation runs in two passes under one lock. A protected party's abandoned seats are released back into inventory first (cancelled segments release nothing), so the seats freed by the top of the queue become available further down; everyone still unprotected is retried in a second pass. A commit is all-or-nothing and can never leave a cabin oversold.

## 4. Compensation, refunds and care

**EU 261/2004** (bands, thresholds, windows and percentages all read from `compensation_rules` in the dataset):

| Journey great-circle distance | Article 7 | Article 6 care / 7(2) threshold | Article 10 |
|---|---|---|---|
| up to 1 500 km | EUR 250 | 120 min | 30 % |
| 1 500-3 500 km, or intra-EU over 1 500 km | EUR 400 | 180 min | 50 % |
| over 3 500 km | EUR 600 | 240 min | 75 % |

* Scope: the journey departs an EU airport (an EU operating carrier would also bring EU arrivals into scope; this carrier is not one). Extraordinary circumstances (weather, ATC) remove compensation but not the duty to reroute and to provide care (McDonagh, C-12/11).
* Cancellation: nothing is owed with 14 days' notice, or when the reroute departs no more than the Article 5 window early and arrives inside its later-arrival limit; otherwise the full amount.
* Delay: owed from an arrival delay of 180 minutes (Sturgeon, C-402/07). Article 7(2) halves the amount only when the carrier reroutes and the new arrival stays inside the band threshold above.
* Article 10(2) downgrade reimbursement = `fare x segment km / journey km x band %`, for any cabin below the one bought, including one the aircraft cannot offer.

**US DOT.** A refund becomes due on cancellation, when no alternative is found, or on a significant change: a departure or arrival moved by 3 h (domestic) or 6 h (international), an added connection, or a downgrade. The estimate prorates the fare over the unflown distance. A refund and a reroute are alternatives, so the refund is excluded from an option's total cost unless the passenger is left unprotected.

**14 CFR 250.5 involuntary denied boarding**, by the arrival delay of the alternate transportation, on the unflown portion of the fare per passenger: nothing within 1 h (250.5(a)(1)); 200 % capped at USD 775 for 1-2 h domestic or 1-4 h international; 400 % capped at USD 1 550 beyond that. Part 250 applies to **oversales**, not to cancellations or delays, so the figure is reported as `denied_boarding` exposure for comparison and is never added to an option's total.

**Duty of care** (Articles 8 and 9) is priced from the waiting windows -- the ground wait before the new departure plus any layover over `MAX_CONNECTION_HOURS`: one meal voucher per `MEAL_INTERVAL_MINUTES` once the band threshold is passed, a hotel night for every night mark the wait covers, `ceil(pax / 2)` rooms, two ground-transport trips per night in `ceil(pax / 4)` vehicles, and a communications allowance. Option costs are converted to EUR with `EUR_PER_USD` so that reroute options can be compared on one number.

> **The compensation tables in this service are illustrative.** The EU 261 bands, thresholds and percentages in `irrops_day.json`, and the part 250 percentages and dollar caps in the settings, must be refreshed from the current regulation text (and the DOT's inflation-adjusted caps) before any production use, along with the airport minimum connecting times, which here are made up.

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `IRROPS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-irrops-key-change-me"]` | JSON list; replace before deploying |
| `REQUIRE_API_KEY` / `RATE_LIMIT_PER_MINUTE` | `true` / `1200` | Per API key |
| `CORS_ORIGINS` / `IDEMPOTENCY_CACHE_SIZE` | `["*"]` / `50000` | Cached plan responses |
| `LOG_LEVEL` / `APP_VERSION` / `APP_NAME` | `INFO` / `1.0.0` / the title | |
| `DATASET_PATH` / `AUTO_GENERATE_DATASET` | `./irrops_day.json` / `true` | Generate the dataset on boot if it is missing |
| `MIN_NOTICE_MINUTES` / `ALLOW_EARLIER_DEPARTURE_MINUTES` | `45` / `120` | Notice before a replacement departure; how far early a reroute may leave |
| `SEARCH_WINDOW_HOURS` / `MAX_STOPS` / `UMNR_MAX_STOPS` | `36` / `1` / `1` | Search horizon from the ready time; connections allowed (2 max) and the cap for minors |
| `MAX_CONNECTION_HOURS` / `RELAXED_CONNECTION_HOURS` | `8.0` / `23.0` | Layover ceiling; the overnight one is used only when nothing else fits |
| `STOP_PENALTY_MINUTES` / `DOWNGRADE_PENALTY_MINUTES` | `45` / `180` | Score penalty per extra stop and per cabin step down |
| `UMNR_EXTRA_CONNECTION_MINUTES` / `PRM_EXTRA_CONNECTION_MINUTES` | `30` / `15` | Added to the MCT for minors and assistance SSRs |
| `ALTERNATIVES_PER_PNR` / `ALTERNATIVES_PAGE_SIZE_LIMIT` | `3` / `50` | Options per PNR, and the page cap when they are requested |
| `HOME_CARRIER` / `ALLOW_INTERLINE` | `XZ` / `true` | A flight number with another prefix is interline; the shipped dataset is single-carrier |
| `MAX_PLAN_PNRS` / `CARE_CURRENCY` / `EUR_PER_USD` | `400` / `USD` / `0.92` | PNRs per plan (413 above it); care is priced in one currency at an illustrative rate |
| `MEAL_VOUCHER_COST` / `MEAL_INTERVAL_MINUTES` / `MAX_MEAL_VOUCHERS` | `18.00` / `240` / `4` | One voucher per interval past the band threshold |
| `HOTEL_NIGHT_COST` / `PAX_PER_ROOM` / `NIGHT_HOUR_UTC` | `185.00` / `2` / `2` | The night mark that makes a wait an overnight |
| `GROUND_TRANSPORT_COST` / `PAX_PER_VEHICLE` / `COMMUNICATIONS_ALLOWANCE` | `42.00` / `4` / `6.00` | Per trip, two trips per night; Article 9(2) per PNR |
| `STRANDED_CARE_MINUTES` / `DBC_EXEMPT_HOURS` | `720` / `1.0` | Care assumed with no alternative yet; 250.5(a)(1) exemption |
| `DBC_DOMESTIC_TIER2_HOURS` / `DBC_INTERNATIONAL_TIER2_HOURS` | `2.0` / `4.0` | Tier boundaries |
| `DBC_TIER1_PCT` / `DBC_TIER2_PCT` / `DBC_TIER1_CAP_USD` / `DBC_TIER2_CAP_USD` | `200` / `400` / `775.00` / `1550.00` | Percent of the unflown fare, and its cap; refresh from the current CFR |

### Examples

```bash
KEY="X-API-Key: dev-irrops-key-change-me"   # a flight id is <number>-<operating day>; see /health
# The re-accommodation queue: everyone who needs rebooking, highest priority first
curl -s -H "$KEY" "http://localhost:8000/api/v1/disruptions/passengers?needs_rebooking=true&sort_by=priority&page_size=25"
# Assistance and minors on one cancelled flight, with three priced options each
curl -s -H "$KEY" "http://localhost:8000/api/v1/disruptions/passengers?flight_id=XZ2-2026-10-11&ssr=UMNR&ssr=WCHR&ssr=WCHC&include_alternatives=true&page_size=10"
# Dry run for a whole flight; the same body with "mode": "COMMIT" consumes the seats
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/reaccommodation/plan -d '{
  "idempotency_key": "6f1c9d4a-2b8e-4f77-9a31-0c5d7e4b1a92",
  "mode": "PREVIEW",
  "flight_ids": ["XZ2-2026-10-11"],
  "allow_downgrade": true,
  "max_stops": 1
}'

# Commit two named PNRs, no downgrade allowed
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/reaccommodation/plan \
  -d '{"idempotency_key": "2d4e7a19-5c63-4b0f-8e21-9f3a6b8c0d55", "mode": "COMMIT", "pnrs": ["TQL9K9", "L62DAD"], "allow_downgrade": false}'
```

`GET /api/v1/disruptions/passengers` filters: `pnr`, `flight_id`, `origin`, `destination`, `status` (repeatable), `cabin` (repeatable), `loyalty_tier` (repeatable), `ssr` (repeatable), `group_type`, `needs_rebooking`, `eu261_eligible`, `min_priority_score`, `min_arrival_delay_minutes`; options `include_alternatives`, `allow_downgrade`, `max_stops`; `sort_by` one of `priority` (default), `arrival_delay`, `exposure`, `departure`, `pnr`; paging `page`, `page_size` (up to 200, or `ALTERNATIVES_PAGE_SIZE_LIMIT` with alternatives). The summary carries counts by status, cabin, assistance and minors, the EU 261, care, downgrade, refund and denied-boarding exposure, the top cause flights and the seats left per cabin.

Error codes: `API_KEY_MISSING` / `API_KEY_INVALID` (401), `RATE_LIMITED` (429), `VALIDATION_ERROR` and `PAGE_SIZE_TOO_LARGE` (422), `FLIGHT_NOT_FOUND` / `PNR_NOT_FOUND` / `NO_IMPACTED_PASSENGERS` (404), `ALREADY_REBOOKED` / `IDEMPOTENCY_KEY_REUSED` / `SEAT_INVENTORY_CONFLICT` (409), `TOO_MANY_PNRS` (413), `INTERNAL_ERROR` (500). `idempotency_key` makes a plan replayable: the same key with the same payload returns the stored response with `idempotent_replay: true`, the same key with a different payload is a 409.

## 6. Data lifecycle

* A PNR is personal data: names, party links, loyalty identity and itineraries are retained only while the trip and its billing are open. This service holds them in memory for the operating day and writes none of them to its logs, which carry the plan id, PNR and pseudonymous actor only.
* Special service requests say something about health or disability. Only the codes needed to serve the passenger (`UMNR`, `WCHR`, `WCHC`, `BLND`, `DPNA`, `PETC`) are held -- no diagnoses or other special-category data -- and they are used solely to set priority and connection times.
* Keep the disruption and re-accommodation record while a claim can be made: EU 261 claim limitation periods are set by national law and run from two to ten years, and US DOT requires carriers to retain denied-boarding and complaint records (14 CFR 250.10 reporting, 14 CFR 259 obligations). Hold the compensation and refund decision with its inputs for the longest applicable period, then keep only aggregates.
* `synthetic_needs_rebooking`, `synthetic_scenario`, `synthetic_eu261_band_eur` and `synthetic_actual_arrival_utc` exist only in the synthetic dataset so tests can measure detection against ground truth. The engine never reads them, and they are rejected on request bodies.

## 7. Production hardening

* Replace the in-memory schedule with a live feed: SSIM/ASM for the schedule, movement messages for actual times, and inventory availability from the PSS rather than a `capacity - seats_sold` snapshot, so a seat offered here is a seat that still exists.
* Hold the seats. A commit must call the PSS to book or waitlist the segments in one transaction and reconcile the result, instead of decrementing a local counter; publish the plan to the departure control system and the passenger-notification pipeline.
* Make the queue fair and auditable: persist every plan, its inputs, the ranking that produced it and the agent who committed it, and expose the reason a passenger was left unprotected. Involuntary decisions attract regulatory scrutiny.
* Extend the search to interline and other-carrier inventory with real ticketing rules (endorsements, IATCI, fare basis) and add the cost of the reaccommodation ticket to the option cost, not just the compensation.
* Keep the rule tables outside the code: versioned, dated and reviewed by legal, with the EU 261 bands, part 250 caps and MCT files refreshed on their own cadence, and recompute historical decisions against the table that was in force at the time.
