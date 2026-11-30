# Water Network Leakage: the IWA Water Balance, District Night Flow & an Economic Reduction Programme

A FastAPI + Pydantic v2 service over twenty-six days of night-flow logging across 250
district metered areas: **6,500 zone-days**, each carrying the inlet meter's night
window, the day's pressure, the day's billed and unbilled consumption and the errors
in between, together with the zones themselves and the 740-odd leakage-reduction
schemes available in them.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `water_leakage.json` (~6.8 MB): the IWA water balance structure, the leakage index bands, the pressure-leakage exponents, the meter accuracy classes, the pipe materials, the diurnal pressure shapes, 250 invented zones with their assets, the schemes available in each, and the 6,500 zone-days. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Leakage is never measured. It is inferred twice.

**From the bottom up**, through the night window:

```
minimum night flow          the lowest of the eight readings between 02:00 and 04:00
legitimate night use        1.7 l/property/hour, plus the 6% of properties with
                            something that genuinely runs, plus declared
                            non-household night use
net night flow              minimum night flow − legitimate night use
daily leakage               net night flow × night-day factor
```

**From the top down**, through the day's water balance:

```
real losses = system input
            − billed metered − billed unmetered
            − unbilled metered − unbilled unmetered
            − unauthorised consumption
            − customer meter under-registration
            − data-handling error
```

Where the two disagree by more than six per cent of the water put into the zone, one
of them is wrong. The service computes both and reports the divergence rather than
picking one and calling it leakage — because the divergence is the finding. An open
boundary valve, a double-counted bulk meter and a mis-sited logger all look like
leakage to one method and like nothing at all to the other.

## 2. The night-day factor is not twenty-four

Leakage follows pressure, and pressure is highest when demand is lowest — which is
exactly when the night flow is read. Multiplying a 2 a.m. rate by twenty-four would
therefore overstate the day:

```
NDF = Σ over the 24 hours of (pressure at hour h / pressure at the night hour) ^ N1
```

It has units of hours and it is almost always between sixteen and twenty-two. The
exponent is the same one that governs pressure management, which is the point: a
single physical relationship is doing both jobs.

## 3. N1 is an exponent, not a percentage

```
L(P₁) = L(P₀) × (P₁ / P₀) ^ N1
```

N1 is 0.5 where the leak is a round hole in rigid pipe whose area does not change
with pressure, and 1.5 where it is a split in flexible pipe that opens as the
pressure rises. Treating the relationship as a proportion — ten per cent less
pressure, ten per cent less leakage — understates pressure management on a plastic
network by a third and overstates it on a cast-iron one. Those are precisely the two
cases the exponent exists to separate, so the zone carries its own.

## 4. Unavoidable losses, and the index that follows from them

```
UARL (litres/day) = (18 × mains km + 0.8 × connections + 25 × private pipe km) × pressure
ILI               = current real losses / UARL
```

Three terms, because leakage comes from three places; multiplied by pressure, because
every leak does. The index is then banded A to D, and the interesting consequence is
that a zone leaking *less* than its unavoidable level is not a triumph — it is a
measurement error, and the service flags it as one.

## 5. A burst is a step against the zone's own history

```
baseline = median net night flow over the last 14 nights with no step in them
step     = tonight's net night flow − baseline
suspected if step > max(1.6 m³/h, 35% of the baseline)
sustained if suspected on each of the last 3 nights
overdue   if the run is longer than the repair target
```

The baseline deliberately **excludes nights already under suspicion**. A baseline
that includes them creeps upwards during a long leak until the leak stops looking
like one, which is how a burst runs for a month without anybody being told.

One other thing the data cannot settle by itself: a declared large-user event
produces exactly the step a burst produces. The service reports it as an explained
step rather than as a burst, and the only thing separating the two is the
declaration.

## 6. What a scheme is worth depends on what the zone leaks now

The file carries each scheme's *parameters* — the head a valve would hold, the
kilometres that would be surveyed or replaced, the connections that would be redone —
and the service works out the saving against the measured leakage:

* **Pressure management**: the FAVAD power law between the current average head and
  the target, refused outright if the target is below what the zone needs.
* **Active leakage control**: a share of the *recoverable* excess over the unavoidable
  level, not a share of the whole, because the unavoidable part cannot be found.
* **Mains replacement**: a share of the leakage proportional to the share of mains
  replaced, less what new pipe still loses.
* **Supply-pipe replacement**: a per-connection volume.

A stored saving would be a number nobody could check.

## 7. The programme is a knapsack, and it is solved exactly

`POST /api/v1/leakage/programme` picks **at most one scheme per zone** for a budget.
That is a multiple-choice knapsack, and the service solves it with a dynamic
programme rather than greedily. Greedy by cost per megalitre is the obvious approach
and it is wrong in a way that matters: a cheap scheme that saves little crowds out a
dearer one that saves far more, and the shortfall is real water. The response reports
what greedy would have achieved alongside what the exact search did, so the
difference is visible rather than asserted.

Two honest details:

* Costs are rounded **up** to the budget's costing unit before the search, so the
  programme returned can never cost more than the budget it was given. The response
  says how much of the budget that rounding puts out of reach.
* Zones where more than half the readings cannot be believed are excluded by default.
  Spending on a zone whose leakage figure comes from a flatlined logger is spending on
  a number, not on a network, and the response says how many were set aside.

## 8. Ground truth

Every zone-day carries `synthetic_scenario` and `synthetic_expected_flags`. The
expected flags are not labels copied from the scenario — the generator settles the
night window first and then builds the day's water balance on top of it, so the
balance closes for a clean record by construction, and then runs the same methods
over the record's own numbers and the zone's own history.

The service computes its flags independently from the dataset. **The two agree
exactly on all 6,500 zone-days across all 22 flags: nothing predicted is missed, and
nothing is raised that was not predicted.**

The engine never reads either synthetic field.

---

## 9. What is real and what is invented

The water balance structure is the International Water Association's standard one,
component by component. The unavoidable-loss formula and its three coefficients, the
infrastructure leakage index and its World Bank Institute banding, the FAVAD
pressure-leakage exponents, the EN 14154 meter accuracy classes and their flow
ratios, the household night-use figure of 1.7 litres per property per hour and the
seven-metre minimum head at the boundary stop tap are all published standards and
industry figures, carried in the dataset so they can be audited and replaced.

The zones, their properties, mains, connections and pressures, every night-flow
reading, every consumption figure and every scheme are invented. The diurnal pressure
shapes and the burst rates by material are representative rather than measured.
Attributing a leakage record to a real water company or a real district would be
fabricating a record about a real organisation, so no real utility or zone appears
anywhere in the file.

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes water_leakage.json
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `LEAK_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-leak-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_PROGRAMME_ZONES` | `400` | Zones in one programme search |
| `MAX_PROGRAMME_BUDGET_GBP` | `120000000` | Largest budget the search will take |
| `DATASET_PATH` | `./water_leakage.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The night-use figures, the unavoidable-loss coefficients, the detection thresholds,
the awareness and repair targets, the reporting targets, the reconciliation tolerance
and the costing unit live in the dataset, not in the environment, because they are
what the standards and the regulator set rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-leak-key-change-me"

# Leaks that have been running longer than the repair target
curl -s -H "$KEY" "http://localhost:8000/api/v1/zone-days?flag=REPAIR_OVERDUE&sort_by=step&sort_dir=desc"

# Days where the two methods do not agree
curl -s -H "$KEY" "http://localhost:8000/api/v1/zone-days?reconciled=false&sort_by=divergence&sort_dir=desc"

# Days whose leakage figure should not be believed at all
curl -s -H "$KEY" "http://localhost:8000/api/v1/zone-days?measurement_reliable=false"

# The worst zones by leakage index, with the schemes open to them
curl -s -H "$KEY" "http://localhost:8000/api/v1/dmas/balance?band=D&sort_by=ili"

# Spend two million pounds where it saves the most water
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/leakage/programme -d '{
  "request_id": "b4d1f7a9-23c5-4e68-9f10-5ac8d7b61e32",
  "mode": "SIMULATE",
  "programme_id": "PRG-AMP8-Y1",
  "programme_name": "First year leakage programme",
  "requested_by": "h.okorie",
  "budget_gbp": 2000000,
  "min_infrastructure_leakage_index": 2.0,
  "exclude_unreliable_zones": true
}'
```

Query parameters for `GET /api/v1/zone-days`:

* filters: `dma_id`, `zone_type`, `flag`, `severity` (all repeatable),
  `reading_date`, `burst_suspected`, `measurement_reliable`, `reconciled`,
  `min_leakage_m3_per_day`, `min_daily_ili`;
* `sort_by`: `date` (default), `leakage`, `ili`, `divergence`, `step` or
  `zone_day_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/dmas/balance` takes `dma_id`, `zone_type`, `band`, `material`,
`min_ili`, `max_ili` and `has_feasible_scheme`, and sorts by `ili`, `leakage`,
`properties`, `divergence`, `non_revenue` or `dma`.

Errors:

* 404 `DMA_NOT_FOUND`, `ZONE_TYPE_NOT_FOUND`, `BAND_NOT_FOUND`,
  `MATERIAL_NOT_FOUND`, `FLAG_NOT_FOUND`, `SEVERITY_NOT_FOUND`,
  `INTERVENTION_TYPE_NOT_FOUND`;
* 409 `PROGRAMME_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `BUDGET_TOO_LARGE`, `TOO_MANY_ZONES`;
* 422 `NO_ZONES_IN_SCOPE`, `BUDGET_BELOW_UNIT`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* Keep the raw night window, not just the minimum. The minimum is a derived number
  and every argument about a leakage figure comes back to which readings it was taken
  from and which were missing.
* Keep the pressure beside the flow. Neither the night-day factor nor the unavoidable
  loss nor the value of pressure management can be recomputed without it, and a
  leakage series with no pressure series is a series nobody can re-derive.
* Keep both estimates, not the one you prefer. A single stored "leakage" figure loses
  the divergence, and the divergence is where the measurement errors live.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic
  dataset, for validation. The engine never reads them.

## 12. Production hardening

* Exclude unsuspected nights only from the baseline, and say so. A rolling baseline
  that includes the leak is the single most common reason a burst runs for weeks: the
  detector quietly adapts to it.
* Separate measurement problems from network problems in the data model. A flatlined
  logger, a night flow below the meter's accurate range and an apparent leakage below
  the unavoidable level are all instrument faults, and averaging them into a zone's
  leakage moves the number in the wrong direction while looking like good news.
* Compute both estimates every day, not at the year end. A reconciliation done
  annually finds that something was wrong for a year.
* Use the exponent, not a percentage, for pressure. The error is largest exactly where
  pressure management is most attractive, so a proportional model will send the
  programme to the wrong zones.
* Solve the programme exactly and show what greedy would have done. The gap is usually
  small and occasionally large, and the only way to know which this year is to compute
  both.
* Round scheme costs up before the search, never down. A programme that is one
  rounding step over budget is a programme that has to be redone.
