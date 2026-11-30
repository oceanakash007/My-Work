# Collaborative Robot Cell Safety: ISO/TS 15066 Contact Limits, Separation Monitoring & Performance Levels

A FastAPI + Pydantic v2 service over a validation campaign across **120
collaborative robot cells**: **6,500 motion segments** on **26 cobot models in
current production**, each assessed against the biomechanical limits of the
**29 body areas** of ISO/TS 15066 Annex A, the protective separation distance
the cell's sensing can actually hold, and the performance level the safety
function behind it actually achieves.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `cobot_cell_safety.json` (~8.4 MB): the 29-row biomechanical limit table, 26 published robot specifications, the four collaborative operations, the five performance levels with their failure-rate bands, the five designated architectures, the 16-row simplified method, the 8-row risk graph, the lifetime and coverage bands, the five detection resolutions, 120 invented cells and the 6,500 motion segments. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. A collaborative application is not a robot

The question the standards ask is never "is this robot safe". It is:

> At what speed does *this* motion stop being safe for *this* part of *this*
> body, given *this* tool, *this* payload and *this* sensing?

That question has an exact answer, and three different things can be the one
that binds:

```
                 +-- contact model ------> fastest approach this body area allows
motion segment --+-- separation model ---> fastest speed this separation allows
                 +-- robot rating -------> fastest the arm will go
                        |
                        +-- all of it beside the point if the safety function
                            does not reach the performance level required
```

The service computes all three for every segment and reports which one binds.
Across the dataset, the contact model binds on 2,669 of the 3,881
power-and-force-limited segments — about seven in ten — and the separation model
on 449 of the 1,616 segments under separation monitoring. The robot's own rating
is the binding constraint on the rest. That split is the whole point of a
collaborative application: on most segments the datasheet speed is not the
number the cell is allowed to run at, and on the rest it is, and nothing about
the robot tells you which kind of segment you are looking at.

## 2. The contact model: a collision is two masses meeting

The force a free impact applies does not come from the robot's mass. It comes
from the **reduced mass** of the two bodies,

```
          1                                 M
mu = -------------        where  m_R  =  ----- + m_L
     1/m_H + 1/m_R                          2
```

with `m_H` the effective mass of the body region (0.6 kg for a finger, 75 kg
for a thigh), `M` the moving mass of the arm and `m_L` the payload. Only part
of the arm is behind the tool at the moment of contact, so half the moving mass
is counted; the payload is counted whole.

The reduced mass is dominated by whichever side is smaller. A 64 kg UR20
striking a finger has a reduced mass under 0.6 kg — the finger, not the robot,
sets the scale. **A light robot is not automatically a safe one, and a heavy
one is not automatically dangerous.** What makes a cell dangerous is the
combination of speed, stiffness and the smallest body part the motion can reach.

The tissue over the bone is modelled as a spring of constant `k`, and equating
the kinetic energy with the energy stored in the spring gives

```
F = v * sqrt(mu * k)        E = 1/2 * mu * v^2        F = sqrt(2 * k * E)
```

Force rises with the **square root** of mass and stiffness and **linearly**
with speed; energy rises with the **square** of speed. Halving the speed halves
the force and quarters the energy. Both have published limits, and the service
reports utilisation against both.

Inverting the force model gives the number a cell is actually designed to:

```
v_max = F_max / sqrt(mu * k)
```

Pressure is force over the contact area, and on a small tool tip it binds long
before force does. The service computes a separate speed ceiling from the
pressure limit — `p_max * A` substituted for `F_max` — and takes the slower.

Three regions in the table — the skull and forehead, the face and the neck —
carry no permitted contact at all. A motion that can reach them is not a motion
to be slowed down; it is a motion that must not run in a power-and-force-limited
operation.

### Transient and quasi-static

A **transient** contact is a free impact the body can recoil from, and it is
allowed **twice** the quasi-static limit, for contacts under half a second. A
**quasi-static** (clamping) contact traps the body part against something, and
the limit is the full-pressure one.

The distinction is worth a factor of two on every number, which is why
`CLAMPING_ASSESSED_AS_TRANSIENT` is reported as a finding in its own right: a
geometry that can trap a finger, assessed as a free impact, is a cell running at
twice the speed its own geometry permits.

## 3. The separation model: six terms, and nobody standing still

Speed and separation monitoring lets the robot and the operator move at the same
time, provided the separation never drops below

```
S_p = v_h (T_r + T_s)   <- the operator keeps walking through the whole of it
    + v_r  T_r          <- the robot keeps moving through the reaction time
    + v_r  T_s / 2      <- and decelerates through the stopping time
    + C                 <- the sensing cannot see a limb until it is this deep in
    + Z_d + Z_r         <- and neither position is known exactly
```

Every term is somebody moving or somebody not knowing exactly where anybody is.
Leave one out and the distance comes out short in a way that only shows up when
somebody is hurt. Note that a *stationary* robot still needs a separation,
because the operator is still walking.

The useful direction is the inverse. A cell does not choose a separation and ask
what speed it allows; it measures a separation every control cycle and has to
know, at once, what speed that measurement permits:

```
                    S - [ v_h (T_r + T_s) + C + Z_d + Z_r ]
v_r,max  =  max(0, ----------------------------------------- )
                              T_r + T_s / 2
```

The service implements both directions and the test suite asserts they are exact
inverses on all 6,500 segments: feed the permitted speed back into the distance
formula and the measured separation comes back out.

The stopping time in that formula is the robot's **declared** category 1 stopping
time. If the measured stopping time has drifted above it — bearings, a heavier
tool, a worn brake — every separation distance in the cell was computed from a
number that is no longer true, which is why `STOPPING_TIME_EXCEEDS_DECLARED` is
reported against every segment in every collaborative operation, not only under
separation monitoring.

## 4. The functional safety model: a table with holes in it

ISO 13849-1's simplified method takes the architecture (category B, 1, 2, 3 or
4), the channel lifetime band and the diagnostic coverage band, and gives a
performance level. The service carries all 16 valid rows and **nothing else**:

| | DC none | DC low | DC medium | DC high |
|---|---|---|---|---|
| **Cat B** | a (low lifetime), b (medium) | — | — | — |
| **Cat 1** | c (high lifetime only) | — | — | — |
| **Cat 2** | — | a / b / c | b / c / d | — |
| **Cat 3** | — | b / c / d | c / d / d | — |
| **Cat 4** | — | — | — | e (high lifetime only) |

The gaps are the point. A category 4 architecture with medium diagnostic
coverage is not a design that scores a bit lower — it is a design the method
declines to score at all, and the service reports it as reaching no level rather
than inventing one. The same holds below the lowest lifetime band: a mean time
to dangerous failure under three years is unscored, not scored badly.

Three further rules bite independently of the table:

* **The cap.** A declared channel lifetime above 100 years is reduced to 100
  before the band is taken, whatever the component data says. Three hundred
  years scores exactly what a hundred does.
* **The ceiling.** Each category has a highest level it can ever reach. If the
  risk graph asks for more than the chosen architecture's ceiling, no amount of
  component quality will get there — the architecture itself has to change, and
  that is a different finding from "the components are not good enough".
* **Common cause.** A redundant architecture whose common cause failure score is
  under 65 is not redundant in any way that counts, because the thing that takes
  out one channel takes out the other.

What the application *needs* comes from the risk graph: severity (reversible or
not), frequency of exposure, and whether the harm can be avoided. Eight rows,
and it never asks for less as the risk rises.

## 5. Speed zones: the part that is an optimisation

A safety-rated speed limit is a configured value in the safety controller, and a
cell has a handful of them, not one per motion. Every segment has its own
permitted speed, but it has to run inside one of the configured zones, and that
zone has to be at or below what the segment permits — otherwise the zone is not
a safety measure at all.

`POST /api/v1/cells/speed-zones` solves this exactly. Sort the segments by
permitted speed ascending and the problem collapses: an optimal set of zones
always partitions that sorted order into contiguous runs, and a run must be
configured at its own first (slowest) permitted speed, because anything faster
breaks the segment that permits least and anything slower is pure loss. The only
remaining choice is where to cut, which is a one-dimensional partition:

```
best[j][t] = min over m of  (distance of segments j..m-1) / speed[j] + best[m][t-1]
```

in O(n² · budget). It is the shortest cycle time any arrangement of that many
zones can achieve, not a greedy pass that looked plausible. The test suite
verifies it against **exhaustive enumeration over every cut position**, on 140
random instances and on real cells.

The response prices the budget: the cycle time with the budget, the floor (a zone
per segment), the ceiling (one zone for the whole cell), and the marginal gain of
buying one more zone. Across the 120 cells the second zone takes a median of 58%
off the cycle time while the sixth takes a median of 2.2% off it — which is the
conversation to have about a controller licence, rather than a number to guess
at. It is also strongly cell-dependent: the second zone is worth 35% on one cell
and 97% on another, so there is no general answer to how many zones a cell needs.

Segments barred from their collaborative operation outright are excluded from the
plan and listed separately. Slowing a motion that may reach the face does not
make it permissible, and leaving it in would drag the whole cell's cycle time
down for a motion that is not going to run.

## 6. The 22 findings

| Finding | Severity |
|---|---|
| `CONTACT_WITH_PROHIBITED_REGION` | CRITICAL |
| `SHARP_EDGE_IN_CONTACT_PATH` | CRITICAL |
| `QUASI_STATIC_FORCE_EXCEEDED` | CRITICAL |
| `QUASI_STATIC_PRESSURE_EXCEEDED` | CRITICAL |
| `TRANSIENT_FORCE_EXCEEDED` | CRITICAL |
| `TRANSIENT_PRESSURE_EXCEEDED` | CRITICAL |
| `SEPARATION_DISTANCE_INSUFFICIENT` | CRITICAL |
| `PERFORMANCE_LEVEL_BELOW_REQUIRED` | CRITICAL |
| `RESTART_NOT_PREVENTED` | CRITICAL |
| `HAND_GUIDING_WITHOUT_ENABLING_DEVICE` | CRITICAL |
| `SPEED_ABOVE_BIOMECHANICAL_LIMIT` | HIGH |
| `ARCHITECTURE_CANNOT_REACH_LEVEL` | HIGH |
| `CCF_SCORE_BELOW_MINIMUM` | HIGH |
| `DIAGNOSTIC_COVERAGE_INSUFFICIENT` | HIGH |
| `SPEED_LIMIT_NOT_SAFETY_RATED` | HIGH |
| `STOPPING_TIME_EXCEEDS_DECLARED` | HIGH |
| `PAYLOAD_EXCEEDS_RATING` | HIGH |
| `CLAMPING_ASSESSED_AS_TRANSIENT` | HIGH |
| `MTTFD_ABOVE_CAP` | MEDIUM |
| `MEASUREMENT_DISAGREES_WITH_MODEL` | MEDIUM |
| `REACH_EXCEEDED` | MEDIUM |
| `REPEATABILITY_OUT_OF_SPECIFICATION` | LOW |

Two of these deserve a note.

`SPEED_ABOVE_BIOMECHANICAL_LIMIT` is raised against the **configured safety-rated
speed limit**, not against what today's programme happens to run at. A cell whose
programme is slow but whose limit is high is a cell one programme edit away from
hurting somebody, and the limit is the thing that was supposed to prevent that.

`SPEED_LIMIT_NOT_SAFETY_RATED` is raised wherever a reduced speed is a programme
setting rather than a safety-rated function. A number in a programme is changed by
anyone who can edit the programme; the whole argument for the cell depends on it
not being.

`MEASUREMENT_DISAGREES_WITH_MODEL` is the one finding that does not say who is
wrong. A validation measurement and the model disagreeing by more than 20% means
one of them is wrong, and which one it is cannot be settled from the record.

## 7. Ground truth

The generator derives every expected finding for each segment from **that
segment's own numbers**, through the formulae above, and stores them in
`synthetic_expected_flags`. The service recomputes its findings from the record
alone and never reads that field. The two agree **exactly** on all 6,500
segments — 22 of 22 findings exercised, no misses and no extras.

The test suite then derives them a **third** time, from the raw JSON, in a
separate implementation written from the published formulae rather than by calling
the service. It also checks the algebra from a different direction wherever there
is one: `F = sqrt(2kE)` against `F = v·sqrt(mu·k)`, the separation inverse against
the separation formula, the reduced mass as a harmonic mean against the
reciprocal-sum form, and the zone optimiser against exhaustive enumeration. 103
checks, all green.

One detail that came out of writing those checks: the permitted speed is floored
to the hundredth of a millimetre a second it is reported at, never rounded to the
nearest. A speed limit rounded up is a speed limit above the limit, and a zone
configured at it is a zone that breaks the segment it was sized for — by a
vanishing amount, which is exactly the kind of error that survives review.

## 8. What is real and what is invented

**Real, published material:**

* The 29-row biomechanical limit table of ISO/TS 15066 Annex A — body regions,
  specific areas, maximum quasi-static pressures and forces, spring constants and
  effective masses.
* The reduced-mass contact model, the transient-to-quasi-static factor of two, and
  the protective separation distance formula.
* The four collaborative operations of ISO/TS 15066 clause 5 and the stop
  categories of ISO 10218.
* ISO 13849-1: the five performance levels with their failure-rate bands, the five
  designated architectures and their ceilings, the simplified method, the risk
  graph, the lifetime and coverage bands, the 100-year cap and the common-cause
  minimum of 65.
* The intrusion distances of ISO 13855 by detection resolution.
* Published specifications for 26 cobots in current production — Universal Robots
  UR3e through UR30, Franka Emika Panda, KUKA LBR iiwa 7 and 14, ABB GoFa and
  SWIFTI, FANUC CRX and CR-35iB, Doosan, Techman, AUBO, Kassow and Yaskawa:
  reach, rated payload, mass, ISO 9283 repeatability, maximum tool centre point
  speed, axes and category 1 stopping performance.

**Invented:** the 120 cells and their names, the tasks and motion segments, the
sensing parameters, the safety function parameters, every measurement, and every
finding in the file. No real installation, operator or incident is represented.

## 9. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes cobot_cell_safety.json
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `COBOT_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-cobot-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_ZONE_SEGMENTS` | `400` | Segments in one speed-zone plan |
| `DATASET_PATH` | `./cobot_cell_safety.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The biomechanical limits, the transient factor, the walking speed, the lifetime
cap, the common-cause minimum and the measurement tolerances live in the dataset
and not in the environment, because they are what the standards set rather than
knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-cobot-key-change-me"

# Motions that can reach the head, the face or the neck
curl -s -H "$KEY" "http://localhost:8000/api/v1/operations?flag=CONTACT_WITH_PROHIBITED_REGION"

# Segments over the force limit, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/operations?min_force_utilisation_pct=100&sort_by=force_utilisation&sort_dir=desc"

# Cells running closer than the separation formula allows
curl -s -H "$KEY" "http://localhost:8000/api/v1/operations?flag=SEPARATION_DISTANCE_INSUFFICIENT&sort_by=separation_margin"

# Safety functions that cannot reach the level required by architecture alone
curl -s -H "$KEY" "http://localhost:8000/api/v1/operations?flag=ARCHITECTURE_CANNOT_REACH_LEVEL"

# Segments programmed above the speed the assessment permits
curl -s -H "$KEY" "http://localhost:8000/api/v1/operations?over_speed=true&sort_by=speed_margin"

# Cells paying the most for too few speed zones
curl -s -H "$KEY" "http://localhost:8000/api/v1/cells/validation?sort_by=zoning_penalty&sort_dir=desc"

# Fit a cell's speed zones, then commit the plan
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/cells/speed-zones -d '{
  "request_id": "6b1f0c84-5a3e-4f27-9d10-7c2ea9b35408",
  "mode": "SIMULATE",
  "plan_id": "SZP-CELL-0500-R3",
  "plan_name": "Aldgate assembly, revision 3",
  "requested_by": "r.okonkwo",
  "cell_id": "CELL-0500",
  "zone_budget": 4
}'
```

Query parameters for `GET /api/v1/operations`:

* filters: `cell_id`, `robot_model`, `manufacturer`, `collaborative_mode`,
  `body_area_id`, `body_region`, `safety_function_category`, `flag`, `severity`
  (all repeatable), `binding_limit`, `contact_type`, `surface_geometry`,
  `assessed_on`, `assessed_from`, `assessed_to`, `runnable`, `has_findings`,
  `contact_permitted`, `measurement_performed`, `over_speed`,
  `min_force_utilisation_pct`, `min_pressure_utilisation_pct`,
  `max_permitted_speed_mm_s`;
* `sort_by`: `operation_id` (default), `assessed_on`, `permitted_speed`,
  `force_utilisation`, `pressure_utilisation`, `speed_margin` or
  `separation_margin`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

`GET /api/v1/cells/validation` takes `cell_id`, `process`, `robot_model`,
`detection_resolution`, `flag`, `worst_severity`, `compliant`,
`has_unrunnable_segments`, `min_segments`, `max_permitted_speed_mm_s` and
`min_zoning_penalty_pct`, and sorts by `cell_id`, `findings`,
`lowest_permitted_speed`, `cycle_time`, `zoning_penalty` or `segments`.

Errors:

* 404 `CELL_NOT_FOUND`, `ROBOT_MODEL_NOT_FOUND`, `MANUFACTURER_NOT_FOUND`,
  `MODE_NOT_FOUND`, `BODY_AREA_NOT_FOUND`, `BODY_REGION_NOT_FOUND`,
  `CATEGORY_NOT_FOUND`, `PROCESS_NOT_FOUND`, `DETECTION_RESOLUTION_NOT_FOUND`,
  `FLAG_NOT_FOUND`, `SEVERITY_NOT_FOUND`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_SEGMENTS`;
* 422 `NO_SEGMENTS_IN_SCOPE`, `NO_RUNNABLE_SEGMENTS`, `DATE_RANGE_INVALID`,
  `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 10. Data lifecycle

* A validation record is the evidence behind a CE marking. Keep the measurement,
  the instrument, the body area assumed, the tool fitted and the programme version
  for the life of the installation and well beyond it.
* Keep the *declared* stopping time alongside the measured one. A separation
  distance recomputed later from the current measurement gives a different answer
  from the one the cell was commissioned against, and the difference is the whole
  question.
* Re-validate on change, and record what changed. A new gripper changes the
  payload, the contact area and the moving mass, and therefore every number on
  every segment that gripper touches.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic
  dataset, for validation. The engine never reads them.

## 11. Production hardening

* Assess the **application**, never the robot. A model that is safe in one cell is
  unsafe in the next one with a sharper tool or a smaller body part in reach, and a
  per-model verdict is the most common way that gets missed.
* Compute the contact limit against the **smallest** body part the motion can
  reach, not the most likely one. The hand is six hundred grams of effective mass
  and dominates the reduced mass of any arm in production.
* Compare against the **configured safety-rated limit**, not the programmed speed.
  The programmed speed is what the cell does today; the limit is what it is allowed
  to do tomorrow.
* Treat a prohibited region, a sharp edge and a short performance level as bars on
  running the motion, not as inputs to a speed calculation. A slower motion into a
  face is still a motion into a face.
* Keep the gaps in the simplified method as gaps. A system that interpolates them
  into "nearly level d" reports a number no standard supports, and reports it with
  the same confidence as the rows that are real.
* Separate the architecture ceiling from the component shortfall. "Performance
  level below required" sends an engineer to buy better components; the fix is
  often a second channel, and nothing on the datasheet will tell them that.
* Solve the speed zones exactly. The greedy answer is usually close and
  occasionally badly wrong, and the cells where it is wrong are the ones with a
  single very slow segment — which are exactly the cells where somebody will be
  tempted to raise a zone speed by hand.
