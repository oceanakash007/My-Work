# Tax-Loss Harvesting & Wash-Sale Compliance

A FastAPI + Pydantic v2 engine that values every open tax lot in a household's brokerage accounts, decides which unrealised losses may **legally** be harvested, and builds a trade plan to a loss target without tripping the wash-sale rule. It scans both spouses and every account — taxable and tax-deferred — because IRC section 1091 is not account-scoped, and it publishes the repurchase blackout the plan creates.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> Illustrative synthetic data and illustrative rates. **This service is not tax advice**; a plan it produces is an input for a tax adviser, not a filing position.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `brokerage_tax_lots.json`: five accounts (two individual taxable, a spouse's taxable, a traditional IRA and a Roth IRA), 27 securities with index membership and substantially-identical groupings, 90 days of transactions including dividend reinvestments, scheduled automatic investments, the household tax profile, the target allocation, and 500 tax lots. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Lot economics

Per lot: market value, unrealised gain or loss, and the holding period measured from the acquisition date — **short term at 365 days or fewer, long term above one year** (IRC 1222). Basis the broker is not required to report (noncovered lots, acquired before the 2011 equity and 2012 fund reporting dates) is flagged, because the taxpayer has to substantiate it. Every lot's day count and classification is verified against an independent calculation in the test suite.

## 2. The wash-sale rule (IRC 1091)

A loss is disallowed when substantially identical stock or securities are acquired within the **61-day window: 30 days before the sale through 30 days after it**.

| Status | Meaning |
|---|---|
| `CLEAR` | No replacement inside the window; the loss is deductible today |
| `BLOCKED_PRIOR_PURCHASE` | A replacement was bought in the 30 days before, so selling now disallows the loss |
| `AT_RISK_FORWARD_WINDOW` | A scheduled or automatic purchase falls in the 30 days after the sale, which would disallow it retroactively |
| `PERMANENTLY_DISALLOWED_IRA` | The replacement sits in a traditional or Roth IRA: the loss is disallowed **and** no basis adjustment is available, so it is lost for good (Revenue Ruling 2008-5) |
| `NOT_APPLICABLE` | The lot is at a gain |

The scan covers every account in the household including both spouses, and treats **dividend reinvestments as purchases** (IRS Publication 550). Where the replacement shares are fewer than the shares sold, the disallowance is pro-rated. "Substantially identical" means another share class of the same fund; two different funds tracking one index are reported as a **policy flag** and never silently treated as safe.

On the synthetic book, the wash-sale status of all 350 loss lots matches an independent 61-day scan recomputed from the transactions, and all five seeded wash patterns (recent buy, dividend reinvestment, spouse's account, IRA purchase, forward window) are caught with no false flags on clean lots.

## 3. Netting and benefit

```
losses net short against short and long against long, then cross-net
remaining net capital loss offsets ordinary income up to the cap (3,000 USD joint)   IRC 1211(b)
the rest carries forward with its character                                          IRC 1212(b)
benefit  = short-term loss x (ordinary marginal + state + net investment income tax)
         + long-term loss  x (long-term rate + state + net investment income tax)
```

The net investment income tax (3.8 %, IRC 1411) is applied to the part of the loss that offsets investment gains. The response carries the whole netting ledger — year-to-date gains by character, prior carryforward, what each loss was applied against, the ordinary offset and its cap, and next year's carryforward by character — plus a `reconciles` flag the test asserts.

## 4. The plan

```
select     FIFO, LIFO, HIFO or minimum-tax lot selection
exclude    every lot a wash sale would disallow, lots below the minimum loss or benefit,
           do-not-sell holdings, and tax-deferred accounts (no deduction there)
replace    a security that is not substantially identical, above the correlation floor,
           inside the allocation drift bands; same-index swaps are flagged, never silent
avoid      the plan never buys anything substantially identical to anything it sells
publish    a 31-day calendar per sold group: blocked dates, the clear-to-repurchase date,
           and any scheduled automatic investment that must be suspended
```

`PLAN` changes nothing. `EXECUTE` records the trades under a lock, closes the lots, opens the replacement positions and starts the blackout, so the next plan will not sell what it just bought. Plans are scoped (by account, symbol or lot) because the whole book exceeds the per-plan cap. `request_id` makes the call idempotent; reusing a key with a different payload returns 409, and re-selling an executed lot is refused.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (windows are anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `TAXLOT_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-taxlot-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `WASH_SALE_WINDOW_DAYS` | `30` | Each side of the sale (the statutory 61-day window) |
| `LONG_TERM_HOLDING_DAYS` | `365` | Boundary above which a lot is long term |
| `SETTLEMENT_BUSINESS_DAYS` | `1` | T+1 settlement |
| `MIN_HARVEST_LOSS` | `250.00` | Smallest loss worth a trade |
| `MIN_AFTER_TAX_BENEFIT` | `50.00` | Smallest benefit worth a trade |
| `TRADE_COST_BPS` | `3` | Round-trip cost estimate |
| `REPLACEMENT_MIN_CORRELATION` | `0.80` | Floor for a replacement to keep exposure |
| `MAX_TRADES_PER_PLAN` | `100` | |
| `MAX_LOTS_PER_PLAN` | `250` | Plans must be scoped below this |
| `CASH_PARKING_SYMBOL` | `HVMMF` | Where proceeds wait when no replacement passes |
| `DATASET_PATH` | `./brokerage_tax_lots.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-taxlot-key-change-me"

# Harvestable losses, biggest after-tax benefit first
curl -s -H "$KEY" "http://localhost:8000/api/v1/portfolio/positions?harvestable_only=true&sort_by=benefit"

# Losses the wash-sale rule is blocking, and why
curl -s -H "$KEY" "http://localhost:8000/api/v1/portfolio/positions?wash_blocked=true&loss_only=true"

# Plan 40,000 of losses in one taxable account, HIFO, without touching same-index funds
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/harvest/plan -d '{
  "request_id": "6c5b4a39-2e1d-4f0a-9b8c-7d6e5f4a3b2c",
  "mode": "PLAN",
  "account_ids": ["ACCT-TAX-1"],
  "target_loss": "40000.00",
  "lot_selection_method": "HIFO",
  "replacement_policy": "AVOID_SAME_INDEX",
  "respect_drift_tolerance": true
}'
```

Query parameters for `GET /api/v1/portfolio/positions`: `account_id`, `account_type`, `owner`, `symbol`, `asset_class`, `holding_period`, `wash_status`, `loss_only`, `wash_blocked`, `harvestable_only`, `broker_reported_basis`, `min_loss`, `sort_by`, `page`, `page_size`.

The summary reports market value and basis, unrealised gain and loss by holding period, the gross loss before wash-sale exclusions, how much is blocked, permanently disallowed or at risk from a forward purchase, how much sits in tax-deferred accounts where no deduction exists, and the harvestable total with its estimated benefit.

Errors: 404 `ACCOUNT_NOT_FOUND`, `SECURITY_NOT_FOUND`, `LOT_NOT_FOUND` or `NO_LOTS_IN_SCOPE`; 409 `LOT_ALREADY_SOLD`, `NOTHING_TO_EXECUTE` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_LOTS`; 422 `VALIDATION_ERROR`. A mistyped account or symbol filter is a 404 rather than an empty page, because "no losses to harvest" is an answer someone would act on.

---

## 6. Data lifecycle

* Basis records must survive the position: keep acquisition dates, basis and any wash-sale basis adjustment for as long as the taxpayer may need to prove them, which for a long-held lot means years after the sale (IRS guidance is three years from filing, longer where basis is substantiated by older records).
* Wash-sale determinations depend on every account in the household. If accounts live in different systems, the determination must be made on the combined ledger, and the combined view is personal financial data that needs the same protection as the brokerage record itself.
* Keep the plan, the version of the tax profile used and the published blackout calendar together, so a later question about a disallowed loss can be answered from the record.
* `synthetic_scenario` and `synthetic_same_index_purchase` exist only in the synthetic dataset, for measuring detection. The engine never reads them.

## 7. Production hardening

* Feed positions, transactions and corporate actions from the custodian in near real time, and reconcile against Form 1099-B at year end, including the broker's own wash-sale adjustments (which apply per account and will differ from the household view).
* Model corporate actions properly: splits, mergers, spin-offs and return-of-capital distributions all change basis and can create substantially identical securities.
* Add options and short sales to the wash-sale scan, since acquiring a contract or option to buy counts as acquiring the security under 1091.
* Replace the static correlation floor with a tracking-error model and a factor view of the portfolio, so replacements preserve exposure rather than merely a correlation number.
* Put a tax professional in the loop for the state treatment, the alternative minimum tax interaction and any trust or entity accounts, and keep an immutable audit record of every executed plan.
