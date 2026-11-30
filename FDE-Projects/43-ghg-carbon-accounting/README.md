# Corporate GHG Accounting & Target Tracking

A FastAPI + Pydantic v2 greenhouse-gas inventory and science-based-target engine for a fictional
multinational with twelve sites in eight countries. It computes a line-level Scope 1, 2 and 3
inventory with dual Scope 2 reporting, runs eleven data-quality rules over every line, and
evaluates a decarbonisation plan against the target pathway with a marginal abatement cost curve.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> Every emission factor in the bundled dataset is illustrative. Replace the whole factor set with
> the published factors for your reporting year before any figure leaves the building.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `emissions_activity.json`: the organisation and its boundary, 12 sites, 101 emission factors, unit conversions, the AR6 and AR5 potential sets, 9 contractual instruments, 2 supplier-specific rates, the 15 Scope 3 categories with relevance justifications, the base year, 4 targets, an abatement catalogue and the 500 activity records. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

## 1. Standards

| Question | Standard applied |
|---|---|
| Who is inside the boundary? | *GHG Protocol Corporate Standard* (revised edition), chapter 3: equity share, financial control or operational control |
| When must the base year be restated? | Corporate Standard chapter 5, against a 5 % significance threshold |
| How is purchased electricity reported? | *GHG Protocol Scope 2 Guidance* (2015): dual location-based and market-based reporting, with the quality criteria and market-boundary rules for contractual instruments |
| What belongs in the value chain? | *Corporate Value Chain (Scope 3) Standard*: the fifteen categories, their minimum boundaries, and a relevance justification for each exclusion |
| Which potentials? | IPCC **AR6** 100-year values; the AR5 set is kept so the AR5-compiled base year can be restated and the methodology change quantified |
| What counts as a target? | SBTi near-term criteria and the Corporate Net-Zero Standard |

## 2. Line arithmetic

Every line is `activity × unit conversion × emission factor × GWP`, summed over gases, in
`decimal.Decimal` and carried to the gram — six decimal places of a tonne:

```
converted      = activity_amount x unit_conversions[dimension][unit]
kg of gas      = converted x gas_factor
tCO2e of gas   = kg of gas x GWP / 1000
line total     = sum over gases
consolidated   = line total x consolidation share
```

Biogenic CO2 carries a potential of zero, so it never enters a scope total; it is reported
separately as `biogenic_co2_tonnes_outside_scopes`, which is what the Corporate Standard asks for.
A line whose unit does not match the factor's dimension is left **unquantified** rather than
converted on a guess: it keeps its issue, reports zero and is counted in `unquantified_lines`.

The consolidation approach decides the share: operational and financial control consolidate at
100 % or not at all, equity share at the site's percentage. The two joint ventures are where the
three approaches part company — the 49 %-held Suzhou site is out of the inventory entirely under
either control approach, and in at 49 % under equity share.

## 3. Scope 2: dual reporting done properly

Location-based uses the grid-average factor of the site's grid region. Market-based walks the
Scope 2 hierarchy in order:

1. contractual instruments conveying energy attributes — bundled PPAs, then unbundled
   certificates (REC, GO, I-REC), then green tariffs;
2. a supplier-specific rate published for the consuming market;
3. the market residual mix;
4. the grid average, where no residual mix is published.

Each instrument is checked for **vintage** (same reporting year), **market boundary** (same
country as the consuming site) and **volume**. A failing instrument is reported with its rejection
reason and zero megawatt-hours applied, not silently skipped. Allocation runs once across the
whole inventory in activity-id order, so a megawatt-hour is never claimed twice; when an
instrument is exhausted mid-line the shortfall is flagged `INSTRUMENT_OVER_ALLOCATED` and priced
at the residual mix.

In the bundled dataset the market-based Scope 2 total is about 23 % below the location-based
total, which is the only honest way to show what the contracts actually bought.

## 4. The eleven data-quality rules

| Issue | Raised when |
|---|---|
| `MISSING_ACTIVITY_DATA` | No activity amount; gap-filled from the prior period where one exists, and the line is marked estimated |
| `STALE_FACTOR` | The factor was published more than `STALE_FACTOR_YEARS` before the reporting year |
| `UNIT_MISMATCH` | The activity unit is not of the factor's dimension; the line stays unquantified |
| `DOUBLE_COUNT_RISK` | A fuel-and-energy-related or freight line whose scope overlaps a Scope 1 line, which it names in `double_count_counterparts` |
| `ESTIMATED_SPEND_BASED` | A spend-based screening estimate |
| `REC_VINTAGE_MISMATCH` | An instrument from another reporting period |
| `MARKET_BOUNDARY_MISMATCH` | An instrument from another market than the consuming site |
| `INSTRUMENT_OVER_ALLOCATED` | The claimed volume exceeds the retired volume |
| `BOUNDARY_AMBIGUOUS` | A joint venture reported on a basis other than the organisation's own |
| `OUTLIER_INTENSITY` | A robust (median-absolute-deviation) outlier in log emission intensity per tonne of site throughput, within a peer group of scope, category, factor and site type |
| `ACQUISITION_RECALC_NEEDED` | The site carries a structural change, so the base year may need restating |

Each line also carries a pedigree score (the mean of the five data-quality dimensions) with a
`HIGH` / `MEDIUM` / `LOW` band, and an uncertainty that combines the activity and factor
uncertainties in quadrature; the inventory uncertainty is the quadrature sum over lines.

Every seeded issue in the synthetic dataset is recovered by the rule that was meant to find it.

## 5. Base year and recalculation

Structural changes are drivers: an acquisition or insourcing adds the site's **current**
emissions, a divestment or outsourcing removes its **base-year** emissions. The absolute impact is
measured against the base-year total; at or above the 5 % significance threshold the base year is
restated, and the target's base-year figure is rescaled in the same proportion. Organic growth and
decline never trigger a recalculation. A like-for-like comparison excludes the structurally
changed sites on both sides, so the movement it reports is real performance rather than perimeter.

Restating AR5 to AR6 is itself a driver, and the summary always quantifies it:
`gwp_methodology_change_tco2e` is the same inventory run on both potential sets.

## 6. Target evaluation

```
current        the target's own scopes, on its own Scope 2 basis
projection     current x (1 + business-as-usual growth)^(year - reporting year)
abatement      per intervention, linear ramp over ramp_years, zero before the start year
               and after the lifetime, counting only interventions in the target's scopes
allowed        applied base x max(0, 1 - annual linear reduction x (year - base year))
gap            projection after plan - allowed
MACC           cost per tonne = (capex x CRF(discount rate, lifetime) + opex) / annual abatement
               CRF = r(1+r)^n / ((1+r)^n - 1), degrading to 1/n at a zero discount rate
```

The response carries the year-by-year trajectory (with an intensity pathway as well, for an
intensity target), the cost curve ranked cheapest tonne first with cumulative columns, the
target-year outcome, the residual at the net-zero year against the Corporate Net-Zero Standard's
10 % limit, the instrument checks for any plan that claims a contractual instrument, and the
base-year recalculation the plan itself would trigger.

`mode=COMMIT` adopts the plan, which then appears on `/health` and in the inventory summary; a
second adoption is refused with 409 `PLAN_ALREADY_COMMITTED`. `request_id` makes the call
idempotent, and the same id with a different payload is refused with 409
`IDEMPOTENCY_KEY_REUSED`.

---

## 7. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `GHG_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-ghg-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `STALE_FACTOR_YEARS` | `3` | Age at which a factor is called stale |
| `OUTLIER_MIN_GROUP` | `8` | Smallest peer group the outlier rule will judge |
| `OUTLIER_MAD_Z` | `4.0` | Robust z-score above which a line is an intensity outlier |
| `DATA_QUALITY_HIGH_MAX` / `DATA_QUALITY_MEDIUM_MAX` | `2.0` / `3.0` | Pedigree band edges |
| `MAX_INTERVENTIONS` | `200` | Per evaluation request |
| `MAX_TRAJECTORY_YEARS` | `40` | Trajectory rows before truncation |
| `DATASET_PATH` | `./emissions_activity.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-ghg-key-change-me"

# Scope 3 category 1, worst data quality first
curl -s -H "$KEY" "http://localhost:8000/api/v1/emissions/inventory?scope=3&scope3_category_number=1&sort_by=data_quality"

# Every line with a contractual-instrument problem
curl -s -H "$KEY" "http://localhost:8000/api/v1/emissions/inventory?issue=REC_VINTAGE_MISMATCH&issue=MARKET_BOUNDARY_MISMATCH&issue=INSTRUMENT_OVER_ALLOCATED"

# The same inventory restated on AR5, under equity share
curl -s -H "$KEY" "http://localhost:8000/api/v1/emissions/inventory?gwp_set=AR5&consolidation=EQUITY_SHARE"

# Evaluate a plan against the near-term Scope 1 and 2 target
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/targets/evaluate -d '{
  "request_id": "3c2b1a09-8d7e-4f6a-9b5c-4d3e2f1a0b9c",
  "mode": "DRY_RUN",
  "target_id": "TGT-NT-S12-ABS",
  "plan_name": "Decarbonisation plan A",
  "discount_rate": "0.08",
  "interventions": [
    {"intervention_id": "HEAT-PUMP-01", "name": "Industrial heat pump at Harbour Works",
     "scope": 1, "category": "STATIONARY_COMBUSTION", "site_id": "SITE-01",
     "annual_abatement_tco2e": "4200.000", "capex": "18500000.00", "opex_per_year": "320000.00",
     "start_date": "2026-01-01", "lifetime_years": 20, "ramp_years": 3}
  ]
}'
```

Query parameters for `GET /api/v1/emissions/inventory`:

* boundary: `consolidation` (`OPERATIONAL_CONTROL`, `FINANCIAL_CONTROL`, `EQUITY_SHARE`),
  `gwp_set` (`AR6`, `AR5`);
* filters: `scope`, `category`, `method`, `data_quality_band`, `issue` (all repeatable),
  `scope3_category_number`, `site_id`, `country`, `gas`, `period`, `min_tco2e`, `estimated_only`;
* `sort_by`: `tco2e` (default), `activity_id`, `data_quality`, `uncertainty`, `movement`, `site`
  or `category`;
* paging: `page`, `page_size` (maximum 200).

The summary is computed over the **filtered** rows, so narrowing the query narrows the totals.

Errors:

* 404 `TARGET_NOT_FOUND`, `SITE_NOT_FOUND`, `INSTRUMENT_NOT_FOUND`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_INTERVENTIONS`;
* 422 `INTERVENTION_WINDOW`, `ABATEMENT_EXCEEDS_BASELINE`, `UNKNOWN_GAS`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 8. Data lifecycle

* Keep the activity data, the factor set **as published for that year**, and the calculation
  version together. An inventory you cannot reproduce is an inventory you cannot assure, and
  assurance under ISAE 3410 will ask for exactly that trail.
* Keep instrument retirement records from the registry, not just the instrument id. The claim
  rests on the retirement, and a certificate retired twice is the one audit finding that
  invalidates a market-based figure.
* Keep base-year recalculations with their drivers and the significance arithmetic, for as long as
  the target runs — a 2030 target means a 2021 base year is still live evidence in 2030.
* `synthetic_scenario` and `synthetic_expected_issues` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 9. Production hardening

* Replace the bundled factor library with a versioned factor service (DEFRA/DESNZ, EPA, IEA,
  ecoinvent or your own), keyed by year and region, and record which version produced each line.
* Move supplier data into the Scope 3 pipeline: a supplier-specific factor beats a spend-based
  estimate on 87 % of this inventory's Scope 3, which is where the real reduction work is.
* Reconcile Scope 1 and Scope 3 category 3 against the energy ledger so the double-count findings
  are resolved rather than merely flagged.
* Put the consolidation approach, the base-year policy and the significance threshold under change
  control; they are accounting policies, not configuration.
* Run the inventory on both potential sets every period, so the next IPCC assessment report is a
  restatement you have already quantified rather than a surprise.
