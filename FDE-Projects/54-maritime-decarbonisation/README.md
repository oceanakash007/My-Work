# Maritime Decarbonisation Compliance: IMO Carbon Intensity, FuelEU Maritime & EU ETS

A FastAPI + Pydantic v2 service over a reporting year of fleet operations: **5,000 voyages** by
320 ships of 10 types, burning 14 marine fuels between 44 ports. It answers the three questions a
shipowner now has to answer at once — and shows why they do not agree with each other.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `fleet_compliance.json` (~5 MB): the three regimes' constants for the year, 10 ship types with their reference lines and rating boundaries, 14 fuels with their calorific value and emission factors, 44 ports, 320 ships with machinery, prior ratings, banked surplus and allowances held, and the year's 5,000 voyages with fuel burnt at sea and alongside. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

Three regulators measure the same ship on the same voyage and get three different numbers. The
IMO counts carbon dioxide out of the funnel per tonne-mile over a year. FuelEU Maritime counts
the whole life of the fuel, in grams of carbon dioxide equivalent a megajoule of energy used on
board. The Emissions Trading System counts what comes out of the funnel again, but including
methane and nitrous oxide, and only in European waters. A fleet that reports one number for all
three is wrong three times.

---

## 1. The scope rule, which is the same for two of the three

```
both ends in the Union      100 per cent of the voyage
one end in the Union         50 per cent of the voyage
neither end                   0 per cent
energy used at berth        100 per cent, at a Union port only
```

The Trading System and FuelEU share this geography; the IMO's carbon intensity does not — it
counts the whole year, wherever the ship went. So the same voyage sits wholly inside one regime,
half inside another, and outside the third, and the three totals cannot be reconciled by
arithmetic on any one of them.

## 2. A proof of sustainability, or the fossil pathway it replaces

Article 10 of Regulation (EU) 2023/1805 is the part with teeth. A fuel claimed as renewable
without a proof of sustainability is accounted for **as the fossil fuel it substitutes** — the
bunker note that says biodiesel is not a biofuel. The service carries each fuel's fallback
pathway and applies it, so a voyage that bunkered hydrotreated vegetable oil with no certificate
is priced as marine gas oil, and says so.

A certified renewable fuel carries its lifecycle intensity from the proof and its combustion
carbon is not counted again. The methane that slips past the cylinder still is, because it is
methane whatever it was made from.

Renewable fuels of non-biological origin count **twice** in the energy denominator until 2033,
which is a subsidy expressed as arithmetic: the same megajoule of e-ammonia dilutes the fleet
average as though it were two.

## 3. Methane that never burnt

```
LNG, Otto cycle medium speed   2.750 gCO2/g fuel, 3.12 per cent of the fuel mass slipping as CH4
```

At a hundred-year warming potential of 25, that slip alone is about sixteen grams of carbon
dioxide equivalent a megajoule — and it is why an Otto-cycle dual-fuel engine on liquefied
natural gas comes out **within a decibel of heavy fuel oil** on a well-to-wake basis, despite
burning a fuel with twelve per cent less carbon in it. The service computes the methane share of
each voyage's emissions and flags the ones where it dominates, because it is the single term most
often left out of a fuel-switching business case.

## 4. The Trading System rates biomass at zero and methane at twenty-five

The same proof of sustainability that FuelEU asks for zero-rates the combustion carbon of a
biofuel or an e-fuel in the Trading System. The methane and the nitrous oxide are charged
regardless. And from this year the phase-in is complete, so a hundred per cent of the scoped
tonnes have to be covered by allowances, surrendered as whole units.

The well-to-tank emissions — refining, liquefaction, transport — count for FuelEU and not here.
That is the asymmetry that makes a certified biofuel help one regime and a shaft power limitation
help another, and neither of them help the third.

## 5. The carbon intensity rating, and what a D costs

```
attained  = annual CO2 (g) / (capacity x distance sailed in nautical miles)
reference = a x capacity^-c                        (MEPC.353(78), per type and size band)
required  = (1 - Z/100) x reference                (Z is the year's reduction factor)
rating    = A to E, from attained/required against the type's own boundaries (MEPC.354(78))
```

The boundaries are per type and they are not symmetric: a bulk carrier is rated D from 1.06 of
its required value, a ro-ro passenger ship not until 1.14. A rating of E in one year, or D in
three consecutive years, obliges a plan of corrective actions in the ship's management plan —
which is why the service keeps the three prior years beside this one rather than reporting a
grade in isolation.

The capacity is capped where the regulation caps it, so the largest bulk carriers are measured
against a 279,000 deadweight reference whatever their real size.

## 6. The design index, and the floor under a power limitation

```
attained EEXI = (0.75 P_ME x SFC_ME x Cf_ME + P_AE x SFC_AE x Cf_AE) / (capacity x V_ref)
required EEXI = EEDI reference line x (1 - Y/100)
```

Note the two reference lines are different curves: the carbon intensity one is fitted to a year
of trading, the design one to the hull and machinery. A ship can sit comfortably inside its
design index and be rated E, or the reverse.

Where the attained index is outside the required one, the service inverts the formula for the
main engine's contribution and reports the shaft power at which the index would be exactly met.
That is the standard remedy — and it has a floor. A ship still has to make way against wind and
sea, so the limitation cannot go below the minimum propulsion power. Where it would have to, the
answer is `MACHINERY_CHANGE_REQUIRED`: no chart fixes it.

## 7. The balance, the bank, the loan and the pool

```
compliance balance = (target - attained intensity) x energy in scope      [gCO2eq]
penalty            = |deficit| / (intensity x 41 000) x EUR 2 400 x (1 + (n-1)/10)
```

Dividing the deficit by the intensity turns grams into megajoules; dividing by the energy in a
tonne of very low sulphur fuel oil turns that into tonnes. The multiplier rises a tenth for each
consecutive period a ship has been in deficit, so the fourth year costs thirty per cent more than
the first for the same shortfall.

Three things can be done with a balance before it becomes a penalty:

* **Bank** a surplus forward. The service applies a banked surplus against a deficit, and only as
  far as the deficit goes.
* **Borrow** against next period, limited to two per cent of the target times the energy, with
  the borrowed amount increased a tenth next year. Where the deficit is larger than that limit,
  borrowing is not a way out and the service says so.
* **Pool** with other ships. `POST /api/v1/fueleu/pool` takes a set of ships, refuses the pool if
  its total balance is not positive, refuses any ship that borrowed last period or has no valid
  document of compliance, refuses a ship already in another pool, clears every deficit in full,
  draws the surplus down in proportion to what each ship brought, and prices the whole thing: the
  penalty avoided, and the implied value of a tonne of surplus. That number is what a compliance
  surplus is worth on the market, and it is the reason pooling exists.

The fleet summary reports surplus and deficit **separately** rather than netted, because a fleet
in net surplus still pays penalties: a balance belongs to a ship and crosses to another only
through a registered pool.

## 8. What a verifier looks for

The compliance numbers are only as good as the monitoring report underneath them, so the service
makes the checks a verifier makes before the regulators see anything:

* a reported distance and time at sea that imply a speed the ship cannot make;
* a reported consumption that implies more shaft power than the ship has installed — the fuel
  burnt at sea, at the engine's efficiency, over the hours at sea;
* a bunker delivery note missing, so the fuel cannot be verified at all;
* shore power available at a Union berth, a ship able to take it, and nobody connected.

A ship with any such voyage carries `MRV_DATA_QUALITY_ISSUE`, because one unverifiable voyage
makes the year's report unverifiable.

## 9. Ground truth

Both record sets carry `synthetic_scenario` and `synthetic_expected_flags`, and neither is a
label copied from the scenario — the generator runs the same arithmetic over each record's own
numbers: the scope shares, the fuel pathways and defaults, the reward multipliers, the methane
accounting, the Trading System's tonnes, the carbon intensity and its rating history, the design
index and its inversion, the balance, the bank and the penalty.

The service computes its flags independently from the dataset. **The two agree exactly on all
5,000 voyages across 13 voyage flags and on all 320 ships across 15 ship flags: nothing predicted
is missed, and nothing is raised that was not predicted.** Every seeded data-quality case is
recovered.

The engine never reads either synthetic field.

---

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes fleet_compliance.json (5,000 voyages)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `MARDEC_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-mardec-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_POOL_SHIPS` | `60` | Ships in one pool |
| `DATASET_PATH` | `./fleet_compliance.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The reduction factor, the intensity target, the penalty rate, the phase-in, the scope shares, the
allowance price, the warming potentials and the verification tolerances live in the dataset, not
in the environment, because they are what the regulators set rather than knobs an operator turns.
They change every year, and a service that hard-codes them is wrong the following January.

### Examples

```bash
KEY="X-API-Key: dev-mardec-key-change-me"

# Voyages whose energy is above the year's intensity limit, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/voyages/compliance?above_intensity_limit=true&sort_by=intensity"

# Where unburnt methane is the problem
curl -s -H "$KEY" "http://localhost:8000/api/v1/voyages/compliance?flag=METHANE_SLIP_DOMINATES&sort_by=ets_tonnes&sort_dir=desc"

# Voyages that would not survive verification
curl -s -H "$KEY" "http://localhost:8000/api/v1/voyages/compliance?flag=CONSUMPTION_IMPLAUSIBLE&flag=SPEED_IMPLAUSIBLE"

# Ships owing a corrective action plan
curl -s -H "$KEY" "http://localhost:8000/api/v1/ships/standing?flag=CII_CORRECTIVE_PLAN_REQUIRED&sort_by=cii_ratio&sort_dir=desc"

# What the year's penalties come to, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/ships/standing?in_deficit=true&sort_by=penalty&sort_dir=desc"

# Pool a surplus against a deficit and price it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/fueleu/pool -d '{
  "request_id": "3f8d41c6-0b57-4e92-8a13-5c740e2ba9d1",
  "mode": "SIMULATE",
  "pool_id": "POOL-2026-NORTHBOUND-1",
  "pool_name": "Northbound pool, reporting period 2026",
  "requested_by": "e.lindqvist",
  "imo_number": ["IMO9400004", "IMO9400011", "IMO9400037", "IMO9400052"],
  "use_banked_surplus": true
}'
```

Query parameters for `GET /api/v1/voyages/compliance`:

* filters: `imo_number`, `ship_type_id`, `operator`, `port_id`, `fuel_id`, `flag`, `severity`
  (all repeatable), `in_union_scope`, `shore_power_used`, `above_intensity_limit`,
  `min_distance_nm`;
* `sort_by`: `intensity` (default), `distance`, `ets_tonnes`, `energy`, `balance` or `voyage_id`,
  with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/ships/standing` takes `imo_number`, `ship_type_id`, `operator`, `rating`, `flag`,
`severity`, `eexi_compliant`, `in_deficit`, `poolable` and `min_penalty_eur`, and sorts by
`penalty`, `balance`, `cii_ratio`, `intensity`, `ets_tonnes` or `imo_number`.

Errors:

* 404 `SHIP_NOT_FOUND`, `SHIP_TYPE_NOT_FOUND`, `PORT_NOT_FOUND`, `FUEL_NOT_FOUND`,
  `FLAG_NOT_FOUND`;
* 409 `POOL_ALREADY_COMMITTED`, `SHIP_ALREADY_POOLED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_SHIPS`;
* 422 `POOL_IN_DEFICIT`, `SHIP_CANNOT_POOL`, `SHIP_OUT_OF_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* A monitoring report and the bunker delivery notes behind it are the evidence for a regulatory
  return. Keep them for the retention period the verifier works to, and keep the voyage-level
  data, not the annual totals: a question about one voyage cannot be answered from a sum.
* Voyage data is commercially sensitive before it is published. Where a ship went, with what
  cargo and how fast, is chartering intelligence as much as it is emissions data.
* Proofs of sustainability belong with the bunker they certify. A certificate that cannot be tied
  to a delivery is worth nothing when the fuel is challenged.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 12. Production hardening

* Compute the three regimes separately from one set of primary data, and never derive one from
  another. The scopes differ, the gases differ, and the life-cycle boundary differs; a
  conversion factor between them does not exist.
* Put the year's constants in configuration the compliance team owns, not in code. The reduction
  factor, the intensity target and the phase-in all move, and so do the fuel pathway defaults.
* Run the plausibility checks at voyage close, not at year end. A speed that cannot be made is a
  data-entry error that takes ten minutes to fix in March and a reopened report in February.
* Track the compliance balance monthly. A deficit found in January is a bunkering decision; the
  same deficit found at the verification deadline is a penalty.
* Price a pooling arrangement against the penalty it avoids, and remember the surplus has an
  owner. A pool that clears its deficits with nothing to spare is one late voyage away from being
  invalid for everyone in it.
* Decide the shaft power limitation question before the next docking, and get the minimum
  propulsion power confirmed first. A limitation that leaves a ship unable to manoeuvre in heavy
  weather is not a compliance strategy.
