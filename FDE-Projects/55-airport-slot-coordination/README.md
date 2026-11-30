# Airport Slot Coordination: Declared Capacity, Historic Precedence & Seasonal Allocation

A FastAPI + Pydantic v2 service over one season's slot filing at 24 Level 3 coordinated airports:
**7,000 requests** from 90 carriers, flying 32 aircraft types, covering 848,000 dated slots,
against declared capacities expressed as rolling limits on arrivals, departures, total movements,
terminal passengers and stands.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `slot_coordination.json` (~7.7 MB): the season's coordination framework, 24 real airports with their reference codes and coordination parameters, 32 real ICAO aircraft types, 90 invented carriers, 3,200 historic series from the equivalent season with the slots allocated and operated, and the 7,000 requests. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

A slot is not a takeoff time. It is permission to use the whole of an airport's infrastructure, at
a time, on a day of the week, across a season — and almost every rule that matters attaches to a
**series** of them rather than to any one movement. Get the series wrong and nothing downstream is
right.

---

## 1. Five slots make a series, and the series is the unit

Five or more slots at the same time on the same day of the week, regularly distributed through the
season, make a series. The service counts the **dates**, not the weeks:

```
occurrences = the dates in [period start, period end] whose weekday the request asks for
```

A request for Wednesdays over three weeks is three slots and not a series, so no historic
precedence can attach to it and the eighty per cent test does not apply. A request with a hole in
the middle of its period is not one series regularly distributed through the season either; it is
two, and only the parts that are themselves series can carry anything.

## 2. Eighty per cent, or the pool

```
utilisation = slots operated / slots allocated, in the equivalent season
```

At or above the threshold, the series keeps its place next equivalent season. Below it, the
entitlement is gone and the slots go into the pool — and the service reports that as two findings
at once, because *losing precedence* and *failing the utilisation test* are the same event seen
from the carrier's side and the coordinator's.

An entitlement that holds but is asked for at a different time is not a historic; it is a **change
to a historic**, which ranks below an unchanged one. That distinction is the whole reason a
carrier will fly a slot it does not want.

## 3. A new entrant is a new entrant *on a day*

The test is not about the size of the airline. A carrier requesting slots at an airport on a day
where, if accepted, it would hold fewer than five slots **at that airport on that day** is a new
entrant there, however large it is elsewhere. So the service counts holdings per airport per day
of the week and takes the largest over the days the request asks for — and a carrier claiming new
entrant status while holding five or more on a day it is asking for gets told so.

Half the pool is reserved for new entrants. The operative effect is first refusal: a slot offered
to a new entrant and declined goes on to everybody else, so the allocation puts new entrants ahead
of other pool demand rather than fencing off a fixed count. The service reports the share of the
pool they actually took and whether the reservation held.

## 4. Rolling windows, not clock hours

A declared capacity is published for several window lengths at once precisely so that an hour's
worth of movements cannot all be asked for in ten minutes:

```
limit for a window = the hourly figure shared out over it, rounded up
demand for a slot  = the largest total over ANY window of that length containing it
```

A limit that only bites on the hour is a limit an airline schedules around. The service tests
arrivals, departures, total movements and terminal passengers on every rolling window containing
the request's own time, on every day of the week the request asks for, and names which stream
refused it.

Stands are different again: an aircraft is on stand for the whole of its ground time, so the
constraint is read over that **span** and not only at the moment it lands. The stands available to
a coordinator are taken as one hour of the declared arrival rate, because the published totals
include maintenance, cargo and general aviation stands that a schedule cannot be planned onto.

## 5. The local rules a coordinator actually applies

* **The grid.** Slots are held on a five-minute grid; a time that is not on it cannot be held.
* **Operating hours.** An airport with a first and last hour of operation cannot take a movement
  outside them.
* **The night period.** Two different regimes share one clock window. At some airports the night
  period is a **ban** and no movement is possible in it at all. At others it is a **quota**:
  movements are permitted but each one spends quota count points according to how loud the
  aircraft is, and the nightly allowance is the season's quota divided by the nights in the
  season. The service never reports a quota airport as closed, and never counts quota at a banned
  one.
* **The aerodrome reference code.** A code F aircraft cannot be scheduled onto a code E aerodrome,
  whatever the capacity says.

## 6. Slot performance is two findings, not one

A carrier that operated last season's series outside its slot more often than the tolerance allows
has poor performance. A carrier whose operations were off-slot **in one direction systematically**
has done something else: it has been running to a schedule other than the one it was allocated.
The service separates them, because the first is an operational problem and the second is a
coordination one, and only the second is evidence of intent.

## 7. The allocation runs in the regulation's own order

`POST /api/v1/slots/allocate` coordinates one airport:

1. **Historic** series, placed first and unchanged.
2. **Changes to historic**, which keep the entitlement but not the time.
3. **New entrants**, given first refusal on what is left.
4. **Everybody else.**

Within a class the order is the requested time and then the request identifier, so the run is
deterministic. A request that cannot be held at any time — off the grid, outside the hours, in a
banned night period, too large for the aerodrome, or a duplicate filing — is set aside before
coordination rather than refused by congestion it was never going to reach.

For the rest, the requested time is tried first; if a declared limit refuses it, the service
searches outward on the grid up to the retiming tolerance, nearest first and earlier before later,
and offers the first time that fits. Where nothing fits it refuses and **names the binding limit**.
The allocated schedule is then guaranteed to break no declared limit anywhere, on any day of the
week, in any rolling window — which the test suite verifies by rebuilding the allocated profile
from the response and checking every window of every stream.

## 8. Ground truth

Every request carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator runs the same rules over the record's own
numbers and over the submitted schedule as a whole: the date count, the contiguity, the
utilisation, the holdings per day, the rolling windows on every stream, the night regime, the
reference code, the performance record and the rotation.

The service computes its flags independently from the dataset. **The two agree exactly on all
7,000 requests across all 25 flags: nothing predicted is missed, and nothing is raised that was
not predicted.**

The engine never reads either synthetic field.

---

## 9. What is real and what is invented

The airports are real, with their ICAO and IATA designators, positions, runway counts and
aerodrome reference codes. The aircraft types are real ICAO type designators with their seat
counts, maximum take-off masses, wake categories, code letters and representative noise quota
counts. The coordination parameters are representative of published declared capacities rather
than any one season's official figures, and the stand figures available to the coordinator are
derived from the declared arrival rate as described above.

The carriers, their designators, the flight numbers, the requests, the historic series and the
performance records are invented. Attributing a filing pattern or a slot performance record to a
real airline would be fabricating a record about a real company, so no real carrier appears
anywhere in the file.

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes slot_coordination.json (7,000 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `SLOTCO_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-slotco-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_ALLOCATION_REQUESTS` | `1200` | Requests in one allocation run |
| `DATASET_PATH` | `./slot_coordination.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The season's dates, the series minimum, the utilisation threshold, the new entrant limit and
reservation, the coordination grid, the rolling window lengths, the retiming tolerance and the
slot performance tolerances live in the dataset, not in the environment, because they are what the
regulation and the coordination committee set rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-slotco-key-change-me"

# Series that lost their historic precedence, worst utilisation first
curl -s -H "$KEY" "http://localhost:8000/api/v1/slots/requests?flag=HISTORIC_PRECEDENCE_LOST&sort_by=utilisation"

# New entrant claims that will not survive the holdings test
curl -s -H "$KEY" "http://localhost:8000/api/v1/slots/requests?flag=NEW_ENTRANT_CLAIM_INVALID&sort_by=holding&sort_dir=desc"

# Requests that cannot be held at any time at all
curl -s -H "$KEY" "http://localhost:8000/api/v1/slots/requests?allocatable=false"

# Where the declared capacity is short, and which limit is binding
curl -s -H "$KEY" "http://localhost:8000/api/v1/airports/capacity?oversubscribed=true&sort_by=utilisation"

# Coordinate one airport, then commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/slots/allocate -d '{
  "request_id": "5b2e7a14-8c63-4d09-9f71-23a6be804cd5",
  "mode": "SIMULATE",
  "allocation_id": "SAL-S27-EGLL-01",
  "allocation_name": "Initial coordination, Heathrow, Summer 2027",
  "requested_by": "a.mortensen",
  "airport_icao": "EGLL",
  "reserve_for_new_entrants": true,
  "allow_retiming": true
}'
```

Query parameters for `GET /api/v1/slots/requests`:

* filters: `airport_icao`, `airline_id`, `aircraft_type`, `priority`, `service_type`, `flag`,
  `severity` (all repeatable), `movement`, `weekday`, `is_series`, `allocatable`,
  `within_capacity`;
* `sort_by`: `time` (default), `occurrences`, `utilisation`, `holding` or `request_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/airports/capacity` takes `airport_icao`, `weekday`, `oversubscribed`, `stream` and
`min_utilisation_pct`, and sorts by `utilisation`, `movements`, `oversubscribed` or `airport`.

Errors:

* 404 `AIRPORT_NOT_FOUND`, `AIRLINE_NOT_FOUND`, `AIRCRAFT_TYPE_NOT_FOUND`, `FLAG_NOT_FOUND`;
* 409 `ALLOCATION_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_REQUESTS`;
* 422 `NO_REQUESTS_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* A slot allocation is a commercial decision with a legal basis. Keep the request, the
  entitlement it was judged against, the capacity that refused it and the reason, for as long as
  the appeal window and the next season's historic claim require — which is longer than one
  season.
* The submitted schedule is commercially sensitive before it is published. Who is asking for what
  at a congested airport is route intelligence, and a coordinator who leaks it has no job.
* Keep the historic series separately from the requests that claim them. A claim is an assertion;
  the series is the evidence, and the two should not be editable in the same place.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 12. Production hardening

* Count the dates. Every bug in a slot system that matters comes from treating a series as a
  pattern rather than as the set of dated slots it actually is, and the eighty per cent test is
  taken on that set.
* Test capacity on rolling windows and publish the window lengths. A carrier that knows only the
  hourly limit will fill one ten-minute bucket and be surprised.
* Separate the two night regimes in the data model, not in a comment. A ban and a quota share a
  clock window and nothing else, and conflating them lets a movement through at an airport that
  takes none.
* Make the allocation deterministic and reproducible from the file. A coordinator has to be able
  to show, two seasons later, why a particular request was refused — which means the order, the
  tie-breaks and the binding limit all have to be recorded, not recomputed.
* Validate the aerodrome reference code before the capacity. An aircraft that cannot use the
  aerodrome is not a congestion problem, and refusing it for the wrong reason wastes a
  coordination round.
* Monitor slot performance in both dimensions. An operator that is reliably twenty minutes early
  is not late, and treating it as a punctuality problem will never fix it.
