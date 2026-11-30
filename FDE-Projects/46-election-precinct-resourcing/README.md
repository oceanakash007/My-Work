# Election Precinct Resourcing & Queue Modelling

A FastAPI + Pydantic v2 service for a fictional county election office. It models the queue at
each of 500 polling places half-hour by half-hour, and it allocates the warehouse's spare machines,
poll books, scanners and standby workers to the precincts where they remove the most waiting.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `polling_places.json`: the election and its arrival profile, 6 jurisdictions, 24 ballot styles, 8 equipment models, the warehouse inventory, 3,600 poll workers, and the 500 precincts with their registration, turnout, equipment, staffing, accessibility, language requirement and ballot order. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for local poll hours. |

---

## 1. Demand

```
in-person voters = registered x turnout x (1 - mail share - early share)
arrivals in half-hour i = voters x profile[i]
```

Arrivals are a non-homogeneous Poisson process, so every half-hour is modelled at its own rate.
The profile carries the real shape of a poll day: a morning peak around 07:30, a lunch shoulder, a
second peak from 17:00, and quiet middle hours.

## 2. Service: three stations in tandem

| Station | Service time |
|---|---|
| Check-in | the poll book's own rate, plus half the same-day-registration penalty |
| Booth | `base + per-contest × contests + per-page × (pages − 1)`, multiplied up for the assistance rate and loaded with the provisional and same-day-registration penalties |
| Scanner | the scanner model's rate |

A poll book nobody is standing at is **not a server**: the check-in line is bounded by the crew,
less the workers on the door, the ballot table and the scanner. That is why understaffing shows up
as a queue and not merely as a paperwork finding. Equipment out of service is removed from the
model, not just flagged.

## 3. The queue

Each station is an **M/G/c** queue, evaluated with **Erlang C** and the **Allen-Cunneen**
correction for service-time variability:

```
offered load A = lambda / mu                    utilisation rho = A / c
Erlang C       = (A^c/c! . c/(c-A)) / (sum_{k<c} A^k/k! + A^c/c! . c/(c-A))
Wq (M/M/c)     = C / (c.mu - lambda)
Wq (M/G/c)     = Wq(M/M/c) . (ca^2 + cs^2) / 2
P(Wq > t)      = C . exp(-(c.mu - lambda).t)    so the 90th percentile is ln(C/0.1)/(c.mu - lambda)
```

Erlang C is computed from the iterative Erlang B recursion rather than the factorial series, so it
stays stable at large server counts; the test checks it against the textbook series anyway.

**A stationary formula is not enough.** As utilisation approaches one the stationary wait runs off
to infinity, but a polling-place peak lasts thirty minutes, not forever. So each interval is also
run through a deterministic queue-accumulation (fluid) pass that carries the queue forward:

```
closing queue = max(0, opening queue + arrivals - capacity)
fluid wait    = mean queue / service rate                       (Little's law on the interval)
upper bound   = (opening queue + arrivals) / service rate       (serve everyone who is here)
interval wait = max(fluid wait, min(upper bound, stationary tail at this interval's rate))
```

The upper bound is what keeps the stationary number honest: nobody can wait longer than it takes
to serve everybody already in the room plus everybody who turns up in that half-hour. The headline
`peak_wait_minutes` is the worst of those interval waits; the per-station Erlang C figures stay in
the response as the steady-state view.

Two consequences worth knowing:

* With half-hour intervals and a thirty-minute standard, **breaching the standard and
  oversubscribing a half-hour are the same event** — the interval bound is exactly
  `30 × utilisation`. Ask for a different standard and they separate.
* A **short surge can saturate without breaching the standard** once the standard is relaxed: a
  precinct at 1.2× capacity for one half-hour builds a queue and clears it. That is why the model
  reports the overloaded intervals, the sustained ones, the longest queue of the day, the time it
  clears, and the voters still in line at close — who must still be allowed to vote.

## 4. The standards

| Check | Authority |
|---|---|
| No voter waits more than 30 minutes | Presidential Commission on Election Administration (2014) |
| Minimum booths, poll books and scanners per registered voter | State ratios |
| Minimum poll workers, and per 1,000 registered | State ratios |
| At least one accessible voting system per polling place | Help America Vote Act section 301(a)(3) |
| Bilingual support where the determination applies | Voting Rights Act section 203 |
| Ballots ordered at expected turnout plus the contingency | State ballot-order rule |

A precinct resourced at the **bare statutory ratio is not thereby safe**: on this county's ballot,
the minimum ratio alone leaves the booth station over 100 per cent utilisation at the peak. That is
the single most useful thing the model says, and the test asserts it.

**Measured against the seeded ground truth**: all six structural findings are detected on 100 per
cent of the precincts that carry them, with no finding raised that was not seeded, and no clean
precinct is called over the standard or saturated. Of the seeded capacity scenarios, the
saturated-peak, high-turnout and long-ballot precincts saturate in 100 per cent of cases and the
under-machined ones breach the standard in 96 per cent.

## 5. Allocation

The objective is stated, and the algorithm follows it:

```
phase zero   hard floors: an accessible system everywhere there is stock, then the statutory
             minimum booths, poll books and scanners
phase one    buy compliance where it is cheapest -- for each precinct over the standard, binary
             search the fewest units at the binding station that bring it under, then fund them
             cheapest first. Maximising minutes saved would pour everything into the largest
             precincts and rescue almost none of them
phase two    lazy greedy on the remainder: the next unit goes where it removes the most expected
             waiting-voter-minutes, with stale heap entries re-queued at their true value
phase three  local improvement: move a unit to the station that binds now
workers      language cover first, then the statutory staffing floor, from the standby list,
             preferring a worker from the precinct's own jurisdiction
```

Hard constraints: the plan never hands out more than the warehouse holds, never books a worker who
is already on a precinct or on another line of the same plan, and never reports a precinct as
improved when it is not. What it cannot fix it returns in `unresolved`, with the binding
constraint and the number of further units that would bring the wait under the standard.

On the bundled county the full plan brings **85 of 159** over-standard precincts under the
standard, closes every accessibility gap, and removes about 8.3 million waiting-voter-minutes.

## 6. Equity

A county can hit its average and still fail the voters who wait longest, so the response reports
the median wait, the 90th percentile and the share over the standard **by jurisdiction and by
precinct size**, plus the spread between jurisdiction medians. Groups below a minimum size are
withheld rather than reported on three precincts.

---

## 7. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `ELECTION_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-election-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `ARRIVAL_CV_SQUARED` | `1.0` | Squared coefficient of variation of arrivals (1.0 is Poisson) |
| `WAIT_PERCENTILE` | `0.90` | Percentile of the stationary waiting-time distribution |
| `SATURATION_RHO` | `0.995` | Utilisation at which the stationary formulas are abandoned |
| `WORKERS_OFF_CHECK_IN` | `2` | Crew on the door, the ballot table and the scanner |
| `EQUITY_GROUP_MINIMUM` | `12` | Smallest group the equity report will speak about |
| `MAX_ALLOCATION_UNITS` | `4000` | Units one plan may place |
| `DATASET_PATH` | `./polling_places.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-election-key-change-me"

# The precincts that will fail the 30-minute standard, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/precincts/wait-times?meets_standard=false&sort_by=wait"

# Where the check-in desk, not the booth, is the bottleneck
curl -s -H "$KEY" "http://localhost:8000/api/v1/precincts/wait-times?binding_station=CHECK_IN"

# Allocate the warehouse against the whole county
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/resources/allocate -d '{
  "request_id": "9f8e7d6c-5b4a-4938-8271-6a5b4c3d2e1f",
  "mode": "COMMIT",
  "plan_name": "Election day resourcing",
  "improvement_passes": 2
}'
```

Query parameters for `GET /api/v1/precincts/wait-times`:

* filters: `jurisdiction`, `district`, `risk_band`, `flag` (all repeatable), `binding_station`,
  `meets_standard`, `saturated`, `allocated`, `min_wait_minutes`, `min_registered`;
* `sort_by`: `wait` (default), `waiting_voter_minutes`, `utilisation`, `registered`,
  `voters_in_line` or `precinct_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `JURISDICTION_NOT_FOUND`, `DISTRICT_NOT_FOUND`, `FLAG_NOT_FOUND`, `PRECINCT_NOT_FOUND`,
  `NO_PRECINCTS_IN_SCOPE`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_UNITS`;
* 422 `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 8. Data lifecycle

* Poll-worker records are employee data: names, languages and availability. Keep them under the
  same retention as any other staffing record, and keep them out of the public precinct feed.
* Keep the model's inputs and its output for the retention period that applies to election
  records in the jurisdiction — commonly 22 months for federal elections. A wait-time complaint
  after the fact is answered with the resourcing that was planned, not with a recollection.
* Publish the wait-time model and the allocation rule **before** election day. An allocation
  nobody can audit is an allocation that will be litigated.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 9. Production hardening

* Fit the arrival profile and the service times from your own precincts: timestamped check-ins
  from the electronic poll books give the arrival process directly, and a sample of
  stopwatch-timed booth sessions gives the service distribution and its variability.
* Model early voting and vote centres as their own queues with their own catchments; a county that
  moves half its voters to early sites changes the election-day profile, not just its height.
* Run the model on the morning of, from live check-in counts, and re-allocate the rovers; the
  standby list and the rover van are the only levers left once the polls open.
* Add the tabulation and provisional-ballot stations when they bind, and model the accessible
  system as its own low-occupancy queue rather than as one more booth.
* Keep the statutory ratios and the wait standard in configuration with an effective date, and
  report both the ratio compliance and the modelled wait — a legislature that sets a ratio has not
  thereby set a wait.
