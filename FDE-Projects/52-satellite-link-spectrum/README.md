# Satellite Constellation Link Budgets, Interference Coordination & Pass Scheduling

A FastAPI + Pydantic v2 service over a week of network operations: **5,000 planned contacts**
between 520 spacecraft and 48 ground stations across 7 frequency bands and 16 DVB-S2X modulation
and coding schemes, with 3,893 interference entries behind them. It closes each link, works out
how much of the year it stays closed, decides whether the neighbours oblige anyone to coordinate,
checks the contact against the Radio Regulations, and then fits what is left onto the antennas
that exist.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `constellation_ops.json` (~5.7 MB): the operator's and the regulator's policy, 7 bands with their ITU-R P.838 rain coefficients and Article 21 flux limits, 16 modcods, 520 spacecraft, 48 stations with their climate and apertures, and 5,000 contacts with geometry, losses, rain, interferers and the data each is meant to move. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

A link budget is arithmetic anyone can do. What makes a real one hard is that four different
authorities each get a say — the propagation model, the interference environment, the Radio
Regulations and the ground segment's calendar — and they disagree about what a good contact is.

---

## 1. Rain is not a loss term

The commonest way to get a link budget wrong is to look up the fade exceeded 0.01 per cent of an
average year and subtract it. That quietly designs every link for 99.99 per cent availability.
Above Ku band in the tropics that fade is tens of decibels, so nothing closes, and the engineer
concludes the band is unusable.

The honest order is the other way round. Close the link in clear sky:

```
C/N0 = EIRP - FSPL - (pointing + polarisation + gases) + G/T - k
Es/N0 = C/N0 - 10log10(symbol rate)
margin = Es/N0 - required Es/N0 - implementation loss
```

then ask what share of the year that margin covers the fade. The fade distribution comes from
ITU-R P.838 for the specific attenuation, P.839 for the rain height, and P.618 for the path
reduction and the exceedance scaling:

```
gamma   = k R^alpha
A_0.01  = gamma * slant path * horizontal reduction factor
A_p     = A_0.01 (p/0.01)^-(0.655 + 0.033 ln p - 0.045 ln A_0.01 - beta(1-p) sin theta)
```

`A_p` is monotone in `p` over the range that matters, so the service **bisects it**: the
availability is the exceedance at which the fade is exactly the margin. A link with twenty
decibels of margin can still miss a 99.9 per cent target, and the service says so rather than
hiding it in a loss term.

## 2. A figure of merit is not a constant

`G/T` is quoted as though it were a property of a station. It is not: the aperture gain rises
twenty-six decibels between L band and Ka, so the same dish is a far better receiver at the top of
its range than at the bottom. The service therefore computes it at the frequency in use,

```
G/T = 10log10(eta * 4 pi A / lambda^2) - 10log10(T_sys)
```

from the aperture and the station's published system noise temperature. Carrying a single quoted
figure instead contradicts the noise temperature at every band but one — and then the interference
arithmetic, which is written in kelvin, disagrees with the budget it is being subtracted from.

## 3. The victim is whoever is receiving

Interference is apportioned at the receiver, and the receiver of a neighbouring satellite's
transmission is the earth station. Each entry is a space station heard off the boresight of the
victim's own antenna, through the ITU-R S.465 reference pattern:

```
G(theta) = 32 - 25 log10(theta)   for 1 <= theta < 48 degrees, -10 dBi beyond
```

The contributions are summed in power, and the rise in the victim's noise temperature is that
aggregate over Boltzmann's constant — nothing else:

```
delta_T = I0 / k        delta_T/T = delta_T / T_sys
```

Dividing by the system temperature twice, once inside `delta_T` and again in the ratio, is an easy
mistake to make and produces numbers in the hundreds of millions of per cent, which look like
physics and are not.

The 6 per cent trigger of Appendix 8 then has an exact meaning in the budget:

```
margin cost = 10 log10(1 + delta_T/T)
```

so **coordination begins at a quarter of a decibel**. It is a noise-budget rule, not a
link-failure rule, which is why `COORDINATION_REQUIRED` fires long before
`INTERFERENCE_DEGRADES_MARGIN` and why every contact carrying the second also carries the first.

The Earth-to-space case — other earth stations heard by a spacecraft receiver — needs the space
station's own pattern and the interferers' geometry at the satellite. That is a different
coordination case and not the one this dataset carries, so uplinks have no interferers and say so
rather than borrowing the ground antenna's pattern.

## 4. The regulator's tests, as written

* **Power flux-density, Article 21.** The flux at the surface is the EIRP spread over the sphere,
  measured in the band's own reference bandwidth (4 kHz below Ku, 1 MHz above):

  ```
  pfd = EIRP - 10log10(4 pi d^2) + 10log10(reference bandwidth / occupied bandwidth)
  ```

  The limit is not a single number. It is flat below 5 degrees of arrival angle, flat above 25,
  and **ramps ten decibels between them** — so the same carrier can be legal at one elevation and
  not at another, which is a scheduling constraint disguised as a regulatory one.
* **Licensed EIRP.** A licence is written for a reference carrier, so the comparison is made at
  that width rather than at whatever width the carrier happens to be. Carriers are planned at
  constant power density, which is both how a payload is operated and what keeps the flux inside
  the limit.
* **The geostationary arc.** A non-geostationary transmission inside the exclusion angle of the
  arc, in a band shared with it, is a violation whatever its margin.

## 5. What the modulation should have been

The service does not just check the modcod in the plan; it finds the fastest one the link would
still support with the policy margin **at the target availability**, and compares. Two findings
come out of it, and they are opposites:

* `MODCOD_TOO_AGGRESSIVE` — the plan does not hold up at the availability the station is held to,
  and something slower would;
* `MODCOD_TOO_CONSERVATIVE` — there are at least two more bits a symbol available and more than
  twelve decibels of headroom going spare, which is capacity bought and not used.

The second is the one nobody looks for, and across this network it is the most common finding
there is.

## 6. The calendar is part of the link budget

Two contacts that each close perfectly cannot both happen if the station has one antenna, and no
spacecraft can talk to two stations at once. Those are read off the contact calendar, not
declared.

`POST /api/v1/passes/schedule` then fits what it can. Contacts that would not work even with an
antenna free — a negative margin, a flux violation, a band the station cannot receive — are set
aside first, because contention is not their problem. The rest are placed greedily by value, with
an antenna free only once the setup and slew time has passed since its last booking, and a
spacecraft never in two places at once. `allow_infeasible` puts the broken ones back in the
running, and they then compete for antennas like anything else — which can leave *fewer* good
contacts scheduled, and is why it is not the default.

## 7. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator runs the same budget over the record's own
numbers: the spherical geometry, the four propagation recommendations, the availability bisection,
the reference pattern and the power sum, the modulation search, the flux limit with its ramp, and
the contact calendar.

The seeded interference cases are built backwards from the harm they are meant to do. A power
density drawn out of a hat is harmless at Ka band and ruinous at L, because the path loss between
them differs by twenty-six decibels; so the scenario states the harm — a noise-temperature rise,
or a cost in decibels of margin — and the off-axis angle that would produce it is solved for
against that contact's own geometry.

The service computes its flags independently from the dataset. **The two agree exactly on all
5,000 contacts across all 20 flags: nothing predicted is missed, and nothing is raised that was
not predicted.**

The engine never reads either synthetic field.

---

## 8. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes constellation_ops.json (5,000 contacts)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `SATLINK_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-satlink-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_SCHEDULE_CONTACTS` | `2000` | Contacts in one plan |
| `MAX_COORDINATION_ROWS` | `400` | |
| `DATASET_PATH` | `./constellation_ops.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The margin floor, the coordination trigger, the arc exclusion angle, the flux limits and their
ramp, the Doppler tracking range, the keyhole angle and the antenna setup time live in the
dataset, not in the environment, because they are what the operator and the regulator agree rather
than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-satlink-key-change-me"

# Contacts that do not close at all, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/links/budget?flag=LINK_MARGIN_NEGATIVE&sort_by=margin"

# Links that close but miss the availability the station is held to
curl -s -H "$KEY" "http://localhost:8000/api/v1/links/budget?meets_availability=false&sort_by=availability"

# Capacity being left on the table
curl -s -H "$KEY" "http://localhost:8000/api/v1/links/budget?flag=MODCOD_TOO_CONSERVATIVE&sort_by=margin&sort_dir=desc"

# Who is raising whose noise temperature, and by how much
curl -s -H "$KEY" "http://localhost:8000/api/v1/spectrum/coordination?coordination_required=true&sort_by=delta_t_over_t"

# Fit one station's week onto the antennas it has
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/passes/schedule -d '{
  "request_id": "6f1d9c72-5b84-4e13-9a07-2c5d8e0b41f6",
  "mode": "SIMULATE",
  "plan_id": "PASS-2026-W43-SVALBARD",
  "plan_name": "Week 43, Svalbard",
  "requested_by": "n.okoye",
  "station_id": ["GS-8001"],
  "objective": "DATA_VOLUME"
}'
```

Query parameters for `GET /api/v1/links/budget`:

* filters: `station_id`, `spacecraft_id`, `constellation`, `operator`, `band`, `flag`, `severity`
  (all repeatable), `direction`, `geostationary`, `closes`, `meets_availability`,
  `coordination_required`, `schedulable`, `min_margin_db`;
* `sort_by`: `margin` (default), `availability`, `delta_t_over_t`, `volume`, `elevation` or
  `link_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/spectrum/coordination` takes `band`, `station_id`, `interferer_operator`,
`geostationary_interferer`, `coordination_required` and `max_separation_deg`, and sorts by
`delta_t_over_t`, `separation`, `interference` or `victim_link`.

Errors:

* 404 `STATION_NOT_FOUND`, `SPACECRAFT_NOT_FOUND`, `BAND_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `CONSTELLATION_NOT_FOUND`, `LINK_NOT_FOUND`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_CONTACTS`;
* 422 `NO_CONTACTS_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 9. Data lifecycle

* A contact plan is operational intelligence. Who is talking to which spacecraft, from where and
  when, is exactly what an adversary wants, and the pattern is more revealing than any single
  pass.
* Keep the interference entries with the link they were computed against. A coordination case
  argued a year later without the geometry that produced it cannot be reproduced, and the
  regulator will ask.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 10. Production hardening

* Measure the rain rate, do not assume it. The 0.01 per cent rate is the single largest term in
  any Ka or Q band budget, and a climate map is a starting point, not a site survey.
* Recompute the figure of merit per band and per antenna, from the measured noise temperature.
  A quoted G/T that nobody has checked since commissioning is the most expensive number in the
  network.
* Treat the flux limit as a function of elevation, because it is one. A carrier cleared at a
  twenty-degree pass is not thereby cleared at a three-degree one.
* Log the off-axis angle with every interference case. The power density is what gets argued
  about and the angle is what settles it.
* Schedule against the real setup and slew time. An optimiser given zero turnaround returns a plan
  that is perfect and cannot be flown.
* Report the modulation that the link would have supported, every pass, not just the one that was
  used. Capacity left on the table is invisible unless something looks for it.
