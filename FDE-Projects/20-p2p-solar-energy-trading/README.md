# Community P2P Solar Energy Trading

A FastAPI + Pydantic v2 day-ahead **peer-to-peer energy market** for a solar community behind one distribution transformer. The service:

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

* forecasts every site's PV and load for the trading day;
* runs home batteries for self-consumption;
* applies dynamic export limits on each feeder and the transformer;
* clears an hourly double auction between neighbours;
* settles every participant's bill against a grid-only baseline.

The market is designed so that no participant can end up worse off than with the grid alone.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `energy_community.json`: a fictional 500-site community near Fremantle, Western Australia (294 prosumers, 84 with batteries, about 2.9 MWp of PV), 5 LV feeders, the time-of-use tariff, observed and forecast weather, and 7 days of hourly metered PV and load per site. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for community-local hours. |

---

## 1. Forecasts

| Item | Model |
|---|---|
| Solar position | NOAA General Solar Position equations (equation of time, declination, hour angle), evaluated at mid-hour |
| Clear-sky irradiance | Haurwitz: `GHI = 1098 · cos Z · exp(−0.059 / cos Z)` W/m² |
| Clouds | Kasten-Czeplak: `GHI · (1 − 0.75 · C^3.4)` |
| PV output | `kWp × GHI/1000 × 0.80 PR × (1 − 0.004 (T_cell − 25))`, where `T_cell = T_air + (NOCT − 20)/800 × GHI` and NOCT is 45 °C |
| Site performance factor | Learned from the site's metered history: actual ÷ modelled kWh over daylight hours. It captures orientation, shading and soiling. On the synthetic data the mean error against the hidden true factor is 0.004. |
| Load | Mean of the same hour on the same kind of day (weekday or weekend) in the 7-day history |

## 2. Physical dispatch

**Batteries (self-consumption first).**

* Midday surplus charges the battery before 15:00 local, limited by power and headroom, with √(round-trip efficiency) applied on charge.
* Deficits discharge it during the peak hours (16:00–21:00), or whenever the state of charge is in the upper half of the usable range. The battery always keeps its reserve.

**Dynamic export limits.**

* In each hour, if a feeder's net injection exceeds its export limit, exporting PV on that feeder is curtailed pro rata.
* The same check then runs against the transformer's reverse-power-flow limit.
* Curtailed energy is reported per site and per hour, along with the limits that were binding.

## 3. Market

```
asks  surplus kWh at max(min_sell_price, feed-in) / (1 − platform fee)
bids  deficit kWh at retail(h) × max_buy_fraction − worst-case network charge
match price order (cheapest ask to highest bid); among equal-price asks, prefer the buyer's feeder
price UNIFORM_MID     one price per hour = midpoint of the marginal matched ask and bid
      PAY_AS_BID_MID  each pair trades at the midpoint of its own ask and bid
```

Because bids are capped below each buyer's own limit (net of the worst-case network charge) and asks sit at or above each seller's floor (gross of fees), the market is individually rational: every matched buyer pays no more than retail and every matched seller earns at least the feed-in tariff. On the synthetic trading day:

| Measure | Result |
|---|---|
| Participants worse off | 0 |
| Participants better off | 464 |
| Traded volume | About 2.4 MWh |
| Clearing price | About 0.12–0.19 AUD/kWh, against 0.275–0.42 AUD/kWh retail and a 0.05 AUD/kWh feed-in tariff |

## 4. Settlement

Each participant's bill is calculated as:

```
bill = P2P purchases + network charges + grid import × retail(h)
       − (P2P sales − platform fee) − grid export × feed-in tariff
```

* Network charges are 0.02 AUD/kWh within a feeder and 0.04 AUD/kWh across the transformer.
* `baseline_bill` uses the same dispatch with every deficit bought from the grid and every surplus exported at the feed-in tariff. `savings` is the baseline bill minus the actual bill.
* Each participant also gets self-sufficiency (load met by their own PV and battery) and the share of their load supplied by the community.

`PREVIEW` clears without recording anything. `SETTLE` records the trading day once; a second attempt returns 409 `DAY_ALREADY_SETTLED`. After settlement, the positions endpoint includes each participant's settlement. `request_id` makes the call idempotent.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `P2P_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-p2p-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `BATTERY_CHARGE_UNTIL_HOUR` | `15` | Local hour after which surplus no longer charges batteries |
| `MIN_TRADE_KWH` | `0.001` | |
| `DATASET_PATH` | `./energy_community.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

Tariffs, feeder limits, network charges and the platform fee are stored in the dataset's `community` section, so the operator can change them without a code release.

### Examples

```bash
KEY="X-API-Key: dev-p2p-key-change-me"

# Biggest sellers tomorrow on feeder 2, with hourly detail
curl -s -H "$KEY" "http://localhost:8000/api/v1/market/positions?feeder_id=FDR-2&role=PROSUMER&sort_by=surplus&include_hourly=true"

# Preview the uniform-price auction for the whole day
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/market/clear -d '{
  "request_id": "f1e2d3c4-b5a6-4978-8a9b-0c1d2e3f4a5b",
  "mechanism": "UNIFORM_MID",
  "use_batteries": true,
  "mode": "PREVIEW",
  "include_participants": false
}'
```

Query parameters for `GET /api/v1/market/positions`:

* filters: `trading_date`, `feeder_id`, `role`, `segment`, `min_surplus_kwh`;
* `include_hourly` and `use_batteries`;
* `sort_by`: `net`, `surplus`, `deficit`, `savings` or `participant_id`;
* paging: `page`, `page_size`.

The summary includes:

* community PV, load, surplus and deficit;
* curtailment;
* the maximum energy that could be matched locally (as kWh and as a share of load);
* the hour of peak surplus.

Errors:

* 404 `TRADING_DAY_NOT_AVAILABLE` or `FEEDER_NOT_FOUND`;
* 409 `DAY_ALREADY_SETTLED`;
* 422 `VALIDATION_ERROR` (for example, hours outside 0–23).

---

## 6. Data lifecycle

* Interval meter data reveals occupancy and routines, so it is personal information under the Australian Privacy Act. Use it only for forecasting and settlement, and aggregate it for any community-level reporting.
* Settlement records are financial records. Keep them for 7 years (the Australian tax record-keeping requirement), and keep them reconcilable against retailer and distributor meter data.
* Meter IDs in the dataset are synthetic 10-digit NMI-style numbers.
* `synthetic_performance_factor` exists only in the synthetic dataset, for validating the learning step. The engine never reads it.

## 7. Production hardening

* Operating a P2P market usually needs regulatory cover. In Australia that means retailer authorisation or an exemption, or trading inside an embedded network or a regulatory sandbox (AER and AEMC trials). Settlement normally runs through the participants' retailer.
* Ingest 5-minute meter data, which is the NEM settlement interval, and clear sub-hourly. Reconcile day-ahead positions against actual metered energy (an imbalance settlement step).
* Replace pro-rata curtailment with network-aware optimal power flow (voltage limits per phase, using LV network models) and dynamic operating envelopes published by the distributor.
* Optimise batteries jointly with the market (a mixed-integer or linear programme over 24 h using price forecasts) instead of the rule-based self-consumption dispatch.
* Write signed settlement statements to an append-only ledger (a PostgreSQL table with hash chaining is enough). A blockchain is not required.
