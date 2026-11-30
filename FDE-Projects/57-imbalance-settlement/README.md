# Electricity Imbalance Settlement: Balancing Actions, the Single Price Stack & Party Cashflows

A FastAPI + Pydantic v2 service over one week of balancing-mechanism activity on a
Great Britain-style electricity market: **6,500 bid-offer acceptances** issued to 280
balancing mechanism units owned by 40 parties across 336 half-hour settlement periods,
together with every party's metered and contracted position in each of them.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `imbalance_settlement.json` (~7.5 MB): the plant technologies and their dynamic characteristics, the fourteen grid supply point groups, the interconnectors and their capacities, 40 invented parties, 280 invented units, 336 settlement periods with their demand and available capacity, 13,440 party positions, and the 6,500 acceptances. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. An acceptance is an area, not a number

An acceptance does not say "deliver 40 MWh". It says: leave the profile you notified,
start a ramp at 14 minutes past, reach 420 MW by 29 minutes past, hold. What it is
worth is the **area between the instructed profile and the notified one** across the
settlement period:

```
volume = ∫ (instructed(t) − notified(t)) dt  over the period,  in MWh
```

Both profiles are piecewise linear, so the integral is exact trapezoids between the
breakpoints — not a sample, not an approximation. That matters more than it sounds:
the de minimis test is set at one megawatt hour and is therefore decided in the third
decimal place, and an action wrongly kept or wrongly dropped changes the price for
everybody in the market that half hour.

Two consequences fall straight out of the definition:

* An acceptance whose ramp **runs past the end of the period** contributes only the
  part inside it. The rest belongs to the next period's arithmetic.
* The direction of an action is decided by the **sign of the volume**, not by whether
  the level went up or down. If the notification was already falling, an instruction
  that merely holds the level flat is an *offer*. The service reports a bid-offer pair
  number that contradicts its own volume as a finding, because that is a real way for
  a submission to be wrong.

## 2. Three dynamic parameters, read the way the unit published them

A unit publishes **three** run rates, not one, because what it can do between zero and
forty per cent of capacity is not what it can do at the top of its range. A ramp that
crosses two bands is held to the **slower** of them: the plant has to be able to
follow the whole instruction, not the easiest part of it.

Around that sit the limits that make an instruction followable or not: the maximum
export and import limits, the stable export limit below which a unit cannot sit at
all, the notice it needs to come off zero, and the minimum times it must stay off and
stay on once it has moved. Those last two are not properties of the acceptance — they
are properties of the *pair* of acceptances, so the service chains each unit's
instructions in time and reads each one against the one before it.

## 3. The cascade: four exclusions, then the netting, then one megawatt hour

```
out: taken for a system reason rather than an energy one
out: shorter than the continuous acceptance duration limit
out: smaller than the de minimis volume
out: arbitrage pairs, where a bid was priced through an offer
--------------------------------------------------------------
NIV = remaining offers − remaining bids
tag away the whole of the shorter side, and the cheapest matching volume
   of the longer side
--------------------------------------------------------------
price = volume-weighted average of the dearest 1 MWh of what is left
```

Each step is there because the one before it is not enough. Excluding system actions
stops the price reflecting a constraint somewhere on the network rather than the cost
of energy. Excluding short actions stops a two-minute instruction setting an
half-hour price. The arbitrage step removes pairs that cancel: if a bid was accepted
at £90 and an offer at £40 in the same half hour, the system operator bought and sold
the same megawatt hour and neither action says anything about the market's direction.
The netting then removes the shorter side entirely, because a system that was short
overall was not, on balance, buying down.

With a one megawatt hour reference volume and a one megawatt hour de minimis, exactly
one action normally sets the price. The service names it rather than leaving it to be
inferred, and reports the whole stack it came from.

## 4. Scarcity is a probability, not a price band

When the stack cannot fill the reference volume the shortfall is priced at a
**replacement price**, and when the system was short the whole price is floored at the
reserve scarcity price:

```
margin = available capacity − demand forecast
LoLP   = Φ(−margin / σ)        the chance the forecast error swallows the margin
RSP    = value of lost load × LoLP
```

This is a probability and not a lookup, which is the point: the same megawatt of
margin means something different on a day the forecast is trusted and a day it is not,
and a scarcity price read off a table of system conditions cannot express that. On a
comfortable evening the loss of load probability is small enough that the floor never
binds; on a tight one it can lift the price by an order of magnitude on its own.

A period in which no action reaches the stack at all — an overnight half hour where
the only instructions issued were system ones — is reported as `BALANCED` and priced
at the market index. It is not short and it is not long, and pretending otherwise
would invent a direction from nothing.

## 5. Losses are shared, and the sharing is derived

Transmission losses are the difference between what was put onto the network and what
came off it, split 45/55 between generation and demand:

```
losses          = delivering − offtaking
delivering TLM  = 1 − 0.45 × losses / delivering
offtaking  TLM  = 1 + 0.55 × losses / offtaking
```

The multipliers are derived from the metering rather than stored beside it, because a
stored multiplier is a multiplier that can disagree with the data it came from. They
have exactly one job, and the service checks they do it: after they are applied, the
credited volumes net to zero.

## 6. The settlement closes, or it is wrong

`POST /api/v1/settlement/run` prices a window of periods and works out who owes what:

```
imbalance      = credited metered − contracted − accepted balancing volume
cashflow       = imbalance × imbalance price
residual       = −(Σ imbalances) × price        what the two sides do not cancel
RCRC           = residual, reallocated pro rata to credited energy
```

Every party's imbalance adds up to the opposite of the net imbalance volume — what the
market did not balance for itself is exactly what the system operator had to buy — so
the imbalance cashflows add up to the residual, and reallocating the residual puts the
sum of all cashflows back to zero. The response reports that sum as
`settlement_residual_gbp`, and a run that does not close says so in its warnings. A
settlement that does not close is a settlement that has lost somebody's money.

The run also reports each party's largest single-period exposure against its credit
limit. That is a collateral question rather than a settlement one, and the service
keeps them apart.

## 7. Ground truth

Every acceptance carries `synthetic_scenario` and `synthetic_expected_flags`. The
expected flags are not labels copied from the scenario — the generator integrates the
same volumes, chains the same instructions per unit and runs the same cascade over
each period as a whole.

The service computes its flags independently from the dataset. **The two agree exactly
on all 6,500 acceptances across all 22 flags: nothing predicted is missed, and nothing
is raised that was not predicted.**

The engine never reads either synthetic field.

One consequence of deriving the truth rather than labelling it is worth naming:
arbitrage pairing is **common**, not rare. Whenever an unusually cheap offer and an
unusually dear bid land in the same half hour they pair off, and one cheap offer can
pair against several dear bids. The generator seeds a few hundred deliberate arbitrage
pairs; the cascade finds several times that number, and every one of them is real.

---

## 8. What is real and what is invented

The fourteen grid supply point groups and their identifiers are real. The
interconnectors, their capacities and the markets they reach are real published
infrastructure. The plant technologies and their dynamic characteristics — stable
export limits as a share of capacity, run rates in megawatts a minute, notice to
deviate from zero, minimum zero and non-zero times, short-run marginal costs — are
representative of what those technologies publish, and the pricing parameters (the
reference volume, the de minimis, the duration limit, the loss share, the value of
lost load) are the code's own figures, carried in the dataset so they can be audited
and replaced.

The parties, the balancing mechanism units, every acceptance, every price and every
metered position are invented. Attributing a run-rate breach or a thousand-pound offer
to a real generator would be fabricating a record about a real company, so no real
market participant appears anywhere in the file.

## 9. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes imbalance_settlement.json
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `IMBAL_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-imbal-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_SETTLEMENT_PERIODS` | `96` | Periods in one settlement run |
| `DATASET_PATH` | `./imbalance_settlement.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The reference volume, the de minimis, the duration limit, the short-notice threshold,
the value of lost load, the loss share, the run-rate tolerance and the demand forecast
standard deviation live in the dataset, not in the environment, because they are what
the code and the system operator set rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-imbal-key-change-me"

# Instructions the unit could not physically follow
curl -s -H "$KEY" "http://localhost:8000/api/v1/acceptances?dynamic_breach=true&severity=CRITICAL"

# The actions that actually set a price
curl -s -H "$KEY" "http://localhost:8000/api/v1/acceptances?price_setting=true&sort_by=price&sort_dir=desc"

# Offers priced below the day-ahead index
curl -s -H "$KEY" "http://localhost:8000/api/v1/acceptances?flag=OFFER_PRICE_BELOW_MARKET_INDEX"

# Half hours where scarcity, not the stack, set the price
curl -s -H "$KEY" "http://localhost:8000/api/v1/periods/prices?priced_by_scarcity=true&sort_by=price&sort_dir=desc"

# Half hours in which nothing reached the stack at all
curl -s -H "$KEY" "http://localhost:8000/api/v1/periods/prices?system_direction=BALANCED"

# Settle the evening peak and commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/settlement/run -d '{
  "request_id": "0f8a3c21-5d47-4b96-8e02-6c1593ad7f4b",
  "mode": "SIMULATE",
  "run_id": "SET-W23-D1-PEAK",
  "run_name": "Day one, evening peak",
  "requested_by": "s.aldridge",
  "settlement_date": "2026-06-01",
  "period_from": 32,
  "period_to": 40,
  "apply_scarcity_pricing": true
}'
```

Query parameters for `GET /api/v1/acceptances`:

* filters: `party_id`, `bm_unit_id`, `plant_type`, `gsp_group`, `flag`, `severity`
  (all repeatable), `settlement_date`, `settlement_period`, `direction`, `eligible`,
  `price_setting`, `dynamic_breach`, `min_volume_mwh`;
* `sort_by`: `time` (default), `volume`, `price`, `cashflow` or `acceptance_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/periods/prices` takes `settlement_date`, `system_direction`,
`priced_by_scarcity`, `min_price_gbp_per_mwh`, `max_price_gbp_per_mwh` and
`min_actions`, and sorts by `time`, `price`, `niv`, `actions` or `scarcity`.

Errors:

* 404 `PARTY_NOT_FOUND`, `BM_UNIT_NOT_FOUND`, `PLANT_TYPE_NOT_FOUND`,
  `GSP_GROUP_NOT_FOUND`, `FLAG_NOT_FOUND`, `SEVERITY_NOT_FOUND`;
* 409 `SETTLEMENT_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_PERIODS`;
* 422 `NO_PERIODS_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 10. Data lifecycle

* A settlement run is a payment instruction. Keep the acceptances, the volumes as
  integrated, the cascade's decisions and the price that came out, for as long as the
  reconciliation and dispute windows run — which in a settlement system is years, not
  weeks.
* Keep the physical notification beside the acceptance. The volume cannot be
  recomputed without it, and a file of acceptances with no notifications is a file of
  instructions whose value nobody can check.
* Keep the dynamic parameters as of the time of the instruction, not as of now. A unit
  that re-declares its run rate next week does not make last week's instruction legal
  or illegal in retrospect.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic
  dataset, for validation. The engine never reads them.

## 11. Production hardening

* Integrate the volume; never store it alone. Every reconciliation dispute that
  matters starts with two parties who integrated the same instruction differently, and
  the only defence is a profile that can be re-integrated from the file.
* Keep nulls in the matrices and the tables. A blank where no constraint applies is
  not a zero, and flattening the two together makes a rule that does not exist look
  like a rule that happens to be free.
* Make every exclusion in the cascade visible and attributable. "This action did not
  count" is useless; "this action did not count because it ran for nine minutes" can
  be argued with.
* Derive the loss multipliers from the metering in the same run that uses them, and
  assert that the credited volumes net to zero. A stored multiplier drifts from its
  own data silently.
* Check that the settlement closes before publishing it. The residual reallocation
  exists precisely so the sum is zero; if it is not, the arithmetic is wrong somewhere
  upstream and the only safe thing to do is stop.
* Treat scarcity as a probability. A scarcity adder keyed to system conditions will be
  gamed the moment the conditions are predictable; a probability derived from the
  margin and the forecast error cannot be, because it moves with the forecast.
