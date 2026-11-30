# Retail Stockout Risk & Replenishment

A FastAPI + Pydantic v2 replenishment engine for grocery and convenience retail. For every store x SKU position it forecasts demand, computes safety stock and the reorder point from both demand and supplier lead-time variability, estimates the probability and cost of a stockout, and produces case-pack-rounded replenishment orders that respect shelf space, supplier minimums, perishable shelf life and a spend budget.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `store_inventory_positions.json`: 8 suppliers and 500 store x SKU positions (23 products across 22 stores) with 56 days of daily sales, open POs and promotions. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Forecast

```
day-of-week index   idx[d] = mean(sales on weekday d) / mean(all sales), shrunk toward 1.0 when history is short
de-seasonalised     x_t = sales_t / idx[weekday(t)]                    (last 28 days by default)
level               EWMA:  level = a * x_t + (1 - a) * level           (a = 0.2)
trend               least-squares slope of x_t, clamped to +/-5 % of level per day
forecast(day k)     (level + trend * sum(phi^j, j=1..k)) * idx[weekday]  (damped trend, phi = 0.9)
promotion           forecast *= 1 + uplift_pct / 100 on promo days
error sigma         standard deviation of one-step-ahead residuals (floor 0.3 units/day)
```

## 2. Risk model

| Quantity | Formula |
|---|---|
| Lead-time demand | `mu_L = sum of daily forecasts over ceil(L)` days |
| Combined deviation | `sigma_L = sqrt(L * sigma_d^2 + mu_d^2 * sigma_LT^2)` (demand and lead-time uncertainty) |
| Safety stock | `SS = z * sigma_L`, with `z = Phi^-1(service level)`; A = 98 %, B = 95 %, C = 90 % |
| Reorder point | `ROP = mu_L + SS` |
| Available | `on_hand - reserved - backorders` |
| Inventory position | `available + all open PO quantity` |
| Stockout probability | `P = 1 - Phi((available + receipts within L - mu_L) / sigma_L)` |
| Expected lost units | `sigma_L * G(k)`, where `G(k) = phi(k) - k * (1 - Phi(k))` is the standard normal loss function |
| Projected stockout date | Day-by-day simulation over 120 days: add PO receipts on their ETA, subtract the forecast |
| Perishable waste risk | Available units above what the forecast can sell within the shelf life |

Risk tiers:

* `CRITICAL`: P >= 50 %, or the projected stockout falls inside the lead time (no order placed today can arrive in time);
* `HIGH`: P >= 20 %;
* `MEDIUM`: P >= 5 %;
* `OVERSTOCK`: days of supply above `max(30, 3 x (lead time + review cycle))`, or perishable units that will not sell before expiry;
* `LOW`: anything else.

## 3. Replenishment

```
protection interval  T = lead time + supplier order cycle (review period)
order-up-to          S = forecast over T + z * sqrt(T * sigma_d^2 + mu_d^2 * sigma_LT^2)
raw need             max(0, S - inventory position)
due                  inventory position <= ROP, or tier CRITICAL / HIGH  (or include_not_due=true)
EOQ                  sqrt(2 * annual demand * ordering cost / (unit cost * holding rate))   (non-perishables only)
then                 raise to MOQ -> cap at free shelf space at arrival -> cap at perishable sell-through
                     -> round to case pack (round down when a hard cap applied)
```

Each line returns its status:

* `ORDER`: included in a PO draft;
* `CONSTRAINED`: a hard cap reduced the quantity to zero, or below the supplier MOQ;
* `DEFERRED_BUDGET`: did not fit in `budget_cap`;
* `NOT_NEEDED`: no requirement.

`constraints_applied` lists every rule that changed the quantity: `EOQ_APPLIED`, `MOQ_APPLIED`, `SHELF_CAPACITY_CAP`, `PERISHABLE_SHELF_LIFE_CAP`, `BELOW_MOQ_AFTER_CAP`.

**Budget allocation.** When `budget_cap` is set, `ORDER` lines are funded in descending order of expected lost margin, so the stockouts that cost the most are fixed first. Lines that do not fit become `DEFERRED_BUDGET`, and smaller lines further down the ranking can still be funded.

**PO drafts.** Funded lines are grouped by supplier and store into PO drafts. Each draft reports whether it meets the supplier's minimum order value.

**Submit.** With `submit=true`, every drafted line is appended to the position's open orders. Subsequent risk calls then see the incoming stock.

`request_id` makes the call idempotent.

---

## 4. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `REPLEN_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-replen-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `EWMA_ALPHA` | `0.2` | Level smoothing |
| `TREND_DAMPING` | `0.9` | Damping factor for the trend |
| `FORECAST_WINDOW_DAYS` | `28` | History used for level and trend (7 to 56) |
| `OVERSTOCK_DAYS_FLOOR` | `30` | Minimum days of supply before a position counts as overstock |
| `PERISHABLE_SELL_THROUGH_FRACTION` | `0.8` | Fraction of shelf life in which ordered perishables must sell |
| `MAX_ORDER_LINES` | `500` | Positions per order request |
| `DATASET_PATH` | `./store_inventory_positions.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Generate the dataset on boot if it is missing |

### Examples

```bash
KEY="X-API-Key: dev-replen-key-change-me"

# A-class positions at critical or high risk, most probable first
curl -s -H "$KEY" "http://localhost:8000/api/v1/inventory/stockout-risk?abc_class=A&risk_tier=CRITICAL&risk_tier=HIGH&sort_by=probability"

# Overstocked perishables
curl -s -H "$KEY" "http://localhost:8000/api/v1/inventory/stockout-risk?risk_tier=OVERSTOCK&category=DAIRY&category=BAKERY"

# Recommend (no submit) a store's dairy order under a $400 budget
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/replenishment/order -d '{
  "request_id": "4f2c1d7e-8a9b-4c3d-9e1f-2a3b4c5d6e7f",
  "store_id": "ST-101",
  "category": "DAIRY",
  "budget_cap": "400.00",
  "submit": false
}'
```

Query parameters for `GET /api/v1/inventory/stockout-risk`:

* filters: `store_id`, `category` (repeatable), `abc_class` (repeatable), `supplier_id`, `risk_tier` (repeatable), `min_probability`, `below_reorder_point`;
* `sort_by`: `probability`, `lost_margin` (the default), `days_of_supply` or `stockout_date`;
* paging: `page`, `page_size` (up to 200).

The response summary has counts by tier, the number of positions below their reorder point, the total expected lost margin, and perishable waste-risk units.

---

## 5. Data lifecycle

* Daily sales history is aggregate store x SKU data with no shopper identity. Keep two years for seasonality, then roll it up to weekly.
* Submitted PO drafts are a commercial commitment once sent to a supplier. Keep them with the order audit trail (actor, request id, timestamp) for 7 years for accounts-payable reconciliation.
* `synthetic_scenario` exists only in the synthetic dataset, so tests can check that the risk model separates healthy, low, critical and overstocked positions. It is never used by the engine.

## 6. Production hardening

* Replace the EWMA-plus-trend forecast with a hierarchical model (LightGBM or a state-space model per SKU-store, reconciled to category and region) that includes price, weather, holidays and promotion cannibalisation.
* Correct the history for censored demand. Sales on days when the shelf was empty under-state true demand, so use stockout flags from on-shelf availability or POS gaps.
* Persist positions in PostgreSQL and update `on_hand` from the POS and receiving event streams, so the risk view is near real time rather than nightly.
* Run multi-echelon optimisation (store and DC together) and joint replenishment across a supplier's SKUs so trucks are filled efficiently, rather than ordering SKU by SKU.
* Send PO drafts to suppliers via EDI 850 and reconcile them against the 855 acknowledgement and 856 advance ship notice.
