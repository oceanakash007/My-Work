# Airside Capacity: Wake Turbulence Separation, Departure Sequencing & Stand Allocation

A FastAPI + Pydantic v2 service over one operational day of airside planning at six
European hubs: **6,500 movements** on 23 real runways, flown by 38 real ICAO aircraft
types, against the RECAT-EU wake turbulence scheme, the radar minima, the runway
occupancy each category costs, the A-CDM milestones, and the 826 stands the aircraft
then have to fit on.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `airside_operations.json` (~6 MB): the RECAT-EU scheme with both separation matrices, 38 real aircraft types, 6 real airports with their real runway designators, lengths and modes, 826 invented stands, 60 invented carriers, and the 6,500 movements. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Three constraints run in parallel and the largest wins

Between two consecutive movements on a runway:

```
wake      from the DECLARED categories    (a distance for arrivals, a time for departures)
radar     from the follower's own speed   (3 NM, flown)
occupancy from the leader's own aircraft  (how long it is on the runway)

required = max(wake, radar, occupancy)
```

The split matters. The wake minimum is read off the categories that were **declared**,
because a declaration is what a controller works to. The radar minimum and the runway
occupancy are read off the aircraft themselves, because no amount of paperwork changes
how fast one flies or how long it takes to vacate. That is exactly why a misdeclared
category is a separation problem and not a filing error, and the service reports the
binding constraint by name rather than reporting a single number.

A distance minimum is flown, so what a controller works to is a time:
`seconds = NM / approach speed × 3600`. The same pair of categories therefore costs
more runway time behind a slow aeroplane than behind a fast one.

## 2. A blank in the matrix is not a zero

Behind most pairs of medium aircraft RECAT-EU imposes **no wake minimum at all**, and
the matrices say so with a blank. Reading that blank as a zero distance would be the
same arithmetic making a different claim — that the constraint exists and happens to
be free — and it would quietly turn every medium pair into a wake finding waiting to
happen. The dataset carries nulls and the service treats them as the absence of a
constraint, so `binding_constraint` on such a pair comes back `RADAR` or `OCCUPANCY`
and never `WAKE`.

## 3. The scheme is two bounds, not a list of type codes

```
named in the scheme itself      -> that category (A380-800, An-124)
under 15 t                      -> F  (Light)
100 t and over, span over 52 m  -> B  (Upper Heavy)   else C (Lower Heavy)
otherwise, span over 32 m       -> D  (Upper Medium)  else E (Lower Medium)
```

The bounds travel in the dataset's `wake_categories` section, and the service derives
each aircraft's category from them rather than from a table compiled into the code, so
a revision to the scheme is a change to the data. The derived category is then
compared with the one filed on the movement, and a mismatch is reported.

## 4. The divergent-track credit is a credit, so it is reported as one

Two departures whose initial tracks diverge by 45° or more earn a reduction in the
departure minimum. The service applies it, and then says it applied it, because a
pair separated on a credit is separated correctly and is *not* separated the way the
matrix alone would suggest. If the tracks are later changed, the pair is no longer
legal and nobody will see that unless the credit was recorded.

## 5. Lost capacity is measured against the declaration, not against the minimum

A gap longer than the separation minimum is not automatically waste: on a quiet
runway it is just a quiet runway. A declared hourly capacity, on the other hand, is a
statement about headway — 46 movements an hour is a movement every 78 seconds, which
at 135 knots is very nearly the 3 NM radar minimum — so the test is:

```
wasted  iff  gap > max(required, declared headway) + 120 s
```

On a mixed-mode runway the declaration covers arrivals and departures together, so one
stream's share of it is half. A runway **not declared for the stream at all** has no
headway for it, which is why a wrong-mode movement is reported as a mode error and not
also as capacity lost in a stream the runway was never going to serve.

## 6. Resequencing: a bounded search, done exactly

`POST /api/v1/sequence/optimise` reorders one runway stream. The order is itself a
capacity decision — behind a heavy aircraft a light follower costs 8 NM and a heavy
follower 3 NM — but a controller will accept an aircraft being taken a couple of
places out of turn and will not accept one being taken twenty, because the crews are
briefed, the stands are planned and the arrival stream is already established. So the
search is the classic **constrained position shift**: no movement may move more than
`max_position_shift` places from where it was planned.

The search is exact rather than greedy. At each output position only the movements
within the shift of it can be taken, and every movement more than the shift behind
must already have been taken — so the live state is which of a narrow window of
movements have gone and which went last. That is a few hundred states per position
instead of a factorial, and it returns the best order inside the bound and not merely
a good one. The service measures the work first (`SEQUENCE_SEARCH_TOO_LARGE`) rather
than hanging on a window that is too wide for the shift asked for.

Two things the optimiser does **not** pretend:

* **Calculated take-off times are release times, not decorations.** Compressing a
  sequence pulls everything earlier, so without them the run would buy capacity by
  taking regulated departures before the network will accept them — which is not a
  saving, it is a hold moved somewhere else. With `respect_ctot` the laying-down of
  times holds each regulated departure to `CTOT − 5 min` at the earliest, and the
  response reports how many release times bound and how many seconds of deliberately
  idle runway they cost.
* **The objective and the schedule are different things.** The search minimises the
  separation the *order* owes; the times are then laid down with the release times
  honoured. So `seconds_saved` is the reordering's own worth and
  `sequenced_elapsed_seconds` is what the resulting schedule actually takes.

`frozen_movement_ids` pins movements a controller will not move. If the pinning cannot
be satisfied inside the shift, the run is refused rather than silently relaxed.

## 7. A stand is occupied for the whole ground time

Stand findings are read over the span the aircraft is actually there, not at the
moment it lands:

* **Code letter and wingspan are two tests, not one.** A stand carries an aerodrome
  code letter *and* its own wingspan limit, because a stand can be short of clearance
  on one side even where the code letter says the aircraft fits.
* **A shared ramp takes its neighbours with it.** A wide body on a multi-aircraft ramp
  stand blocks the stands beside it, so an occupied neighbour is a finding against the
  wide body and not against the neighbour.
* **The border regime is a hard constraint.** A Schengen-only stand cannot take a
  non-Schengen arrival whatever its size. Most stands at these airports are swing
  stands that take either, because the alternative is an apron that is half empty
  whenever the traffic mix moves.
* **A double booking is a finding against both filings.** If two arrivals are planned
  onto one stand over overlapping ground times, both records carry
  `STAND_DOUBLE_BOOKED`, because there is no basis in the data for deciding which of
  them is the intruder.
* **Four hours on stand means a tow.** Past the towing threshold the aircraft should be
  towed off; if no tow is planned, that is reported.

## 8. Ground truth

Every movement carries `synthetic_scenario` and `synthetic_expected_flags`. The
expected flags are not labels copied from the scenario — the generator builds the same
three indexes the service builds (the movement in front of it in its own runway
stream, the other aircraft on its stand, the quarter hour it lands in) and runs the
same rules over the record's own numbers.

The service computes its flags independently from the dataset. **The two agree exactly
on all 6,500 movements across all 22 flags: nothing predicted is missed, and nothing
is raised that was not predicted.**

The engine never reads either synthetic field.

Two consequences of deriving the truth rather than labelling it are worth naming,
because they look like noise until you check them:

* A deliberate stand clash produces **two** flagged records, the clasher and the
  aircraft already there.
* A scenario that asks for a tight wake pair behind a leader that generates no wake
  minimum falls back to a clean gap rather than being forced. A mislabelled clean
  record is worse than one fewer infringement, so the generator picks the follower's
  category from the ones whose wake minimum actually binds behind that leader.

---

## 9. What is real and what is invented

The airports are real, with their ICAO and IATA designators and their real runway
designators, lengths and operating modes. The aircraft types are real ICAO type
designators with their published maximum take-off masses, wingspans, seat counts and
RECAT-EU categories. The separation matrices, the category bounds, the radar minimum,
the divergent-track credit, the slot tolerance window and the aerodrome code letter
wingspans are the schemes' own figures, carried in the dataset so that they can be
audited and replaced.

The declared hourly capacities are representative of published declarations rather
than any one day's official figures, and the stand inventory — counts, code letters,
wingspan limits, border regimes, shared ramps and taxi times — is invented, because no
airport publishes a stand-by-stand database.

The carriers, their designators, the flight numbers, every movement and every
timestamp are invented. Attributing a separation infringement or a missed slot to a
real airline would be fabricating a record about a real company, so no real carrier
appears anywhere in the file.

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes airside_operations.json
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `AIRSIDE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-airside-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_SEQUENCE_MOVEMENTS` | `400` | Movements in one resequencing run |
| `MAX_POSITION_SHIFT_LIMIT` | `4` | Largest position shift the service will search |
| `DATASET_PATH` | `./airside_operations.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The separation matrices, the radar minimum, the divergent-track credit, the slot
tolerance window, the taxi-time tolerance, the capacity bin length, the wasted-gap
threshold and the towing threshold live in the dataset, not in the environment,
because they are what the scheme and the aerodrome manual set rather than knobs an
operator turns.

### Examples

```bash
KEY="X-API-Key: dev-airside-key-change-me"

# Every pair separated below a minimum, worst deficit first
curl -s -H "$KEY" "http://localhost:8000/api/v1/movements/airside?infringed=true&sort_by=deficit&sort_dir=desc"

# Aircraft filed in the wrong wake category
curl -s -H "$KEY" "http://localhost:8000/api/v1/movements/airside?misdeclared=true"

# Where the wake minimum is what binds, rather than the radar minimum
curl -s -H "$KEY" "http://localhost:8000/api/v1/movements/airside?binding_constraint=WAKE&sort_by=required&sort_dir=desc"

# Quarter hours over the declared capacity
curl -s -H "$KEY" "http://localhost:8000/api/v1/movements/airside?within_capacity=false"

# Runway streams losing the most capacity to their own sequence
curl -s -H "$KEY" "http://localhost:8000/api/v1/runways/capacity?sort_by=wasted"

# Resequence Heathrow's 27L arrivals over the morning, then commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/sequence/optimise -d '{
  "request_id": "7c1f0a62-9b84-4d51-8e30-41ad6c92b7f5",
  "mode": "SIMULATE",
  "sequence_id": "SEQ-EGLL-27L-AM",
  "sequence_name": "Heathrow 27L arrivals, morning peak",
  "requested_by": "r.okonkwo",
  "runway_id": "EGLL-27L",
  "stream": "ARR",
  "window_start_utc": "2026-06-17T07:00:00Z",
  "window_end_utc": "2026-06-17T09:00:00Z",
  "max_position_shift": 3,
  "respect_ctot": true
}'
```

Query parameters for `GET /api/v1/movements/airside`:

* filters: `airport_icao`, `runway_id`, `airline_id`, `aircraft_type`, `flag`,
  `severity` (all repeatable), `movement`, `declared_category`,
  `binding_constraint`, `misdeclared`, `infringed`, `regulated`, `within_capacity`,
  `min_deficit_seconds`;
* `sort_by`: `time` (default), `gap`, `deficit`, `required` or `movement_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/runways/capacity` takes `airport_icao`, `runway_id`, `stream`, `mode`,
`oversubscribed`, `declared_for_stream` and `min_utilisation_pct`, and sorts by
`utilisation`, `peak`, `wasted`, `movements` or `runway`.

Errors:

* 404 `AIRPORT_NOT_FOUND`, `RUNWAY_NOT_FOUND`, `AIRLINE_NOT_FOUND`,
  `AIRCRAFT_TYPE_NOT_FOUND`, `FLAG_NOT_FOUND`, `SEVERITY_NOT_FOUND`,
  `MOVEMENT_NOT_IN_SCOPE`;
* 409 `SEQUENCE_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_MOVEMENTS`, `SEQUENCE_SEARCH_TOO_LARGE`;
* 422 `NO_MOVEMENTS_IN_SCOPE`, `SEQUENCE_INFEASIBLE`, `POSITION_SHIFT_TOO_LARGE`,
  `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* A separation infringement is a safety record. Keep the pair, both declared
  categories, the constraint that bound, the gap planned and the gap required, for as
  long as the occurrence-reporting regime requires — which is years, not days.
* Keep the declared category separately from the derived one. The declaration is an
  assertion by the operator and the derivation is the scheme applied to the aircraft;
  overwriting the first with the second destroys the only evidence that a
  misdeclaration happened.
* A committed sequence is an instruction that was issued. Record who asked for it,
  what the position shift was, which movements were frozen and which release times
  bound, because "why was that aircraft taken third" is a question somebody will ask
  later.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic
  dataset, for validation. The engine never reads them.

## 12. Production hardening

* Separate the declared category from the aircraft's own performance in the data model,
  not in a comment. The wake minimum depends on what was declared and the radar
  minimum and occupancy do not, and a model that conflates them cannot represent a
  misdeclaration at all.
* Store the separation matrices as data with real nulls. A matrix flattened to zeros
  loses the distinction between "no constraint" and "a constraint of zero", and every
  downstream report inherits the error.
* Measure lost capacity against the declaration as well as the minimum, and publish
  which one bound. A tool that calls every gap above the minimum waste will report an
  empty runway as an emergency.
* Bound the resequencing and say what the bound is. An unbounded optimiser produces
  orders no controller will run, and a greedy one produces orders that are not best;
  the constrained position shift is accepted precisely because it is both bounded and
  exact.
* Treat calculated take-off times as release times in the sequencer itself. Honouring
  them after the fact produces a plan whose headline saving evaporates the first time
  it is flown.
* Read stand constraints over the ground time, and flag both sides of a double
  booking. Checking the stand at the arrival instant is the single most common way a
  stand allocator ships a plan that cannot be flown.
