# SLO Error Budgets & Incident Escalation

A FastAPI + Pydantic v2 reliability service over a synthetic platform: 500 service-level
objectives across 60 services, 12 teams, 8 critical user journeys and 180 on-call engineers.
It computes error budgets, evaluates the SRE Workbook's multiwindow multi-burn-rate alert
conditions, says which objectives are not achievable at all given what they depend on, and
assembles the escalation for an incident.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `service_slos.json`: the window conventions, the burn-rate alert policy, the error-budget policy and its consequences, the paging rules, 12 teams, 60 services with their dependency graph, 8 journeys, 180 engineers with their shifts, the pages raised over the window, and the 500 objectives with their event counts over the window and over each of the seven alerting windows. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. The error budget

An SLO is a ratio of good events to valid events over a rolling window. The budget is what the
objective leaves over:

```
budget events    = (1 - objective) x valid events
consumed         = bad events
remaining %      = 100 x (budget events - consumed) / budget events
burn rate        = (bad / valid) / (1 - objective)
```

A burn rate of 1 spends the budget exactly over the window; 14.4 spends 2 per cent of a 30-day
budget in an hour. Hours to exhaustion is the remaining share of the window divided by the burn
rate, and is reported as null once the budget is gone — a number there would be a lie.

**Approved maintenance leaves the denominator.** Both the valid and the bad events inside an
approved window come out before the ratio is taken, which is the only honest way to exclude it:
dropping the errors but keeping the traffic would quietly inflate the achieved ratio.

## 2. Alerting: multiwindow, multi-burn-rate

From the SRE Workbook, *Alerting on SLOs*. Each condition pairs a long window with a short
confirmation window at the same burn rate, and fires only when **both** agree:

| Condition | Long window | Confirmation | Burn rate | Budget at the threshold | Severity |
|---|---|---|---|---|---|
| C1 | 1 h | 5 min | 14.4x | 2 % | page |
| C2 | 6 h | 30 min | 6x | 5 % | page |
| C3 | 24 h | 2 h | 3x | 10 % | ticket |
| C4 | 3 d | 6 h | 1x | 10 % | ticket |

The long window decides whether enough budget has gone to be worth an alert; the short one
decides whether the burn is **still happening**. Without it, an alert that fired on a one-hour
window keeps firing for an hour after the incident is over — the reset time problem. With it, the
reset time is the confirmation window.

A short window screaming while the long window stays quiet, with nothing firing anywhere, is
exactly the five-minute spike the confirmation window exists to filter out. That is reported as
`NOISY_SLO` rather than suppressed silently, so the people who own the objective can see what
nearly woke them. A short window that is loud **while a condition is firing** is not noise — it is
the condition reporting a real burn — and is not labelled as such.

Each condition also reports what the Workbook's arithmetic says about itself: the share of the
budget already spent at the moment it would fire, the detection time at the burn actually
observed, and its reset time.

## 3. What the dependencies allow

An objective is a promise, and a service cannot promise more availability than what it is built
on can deliver. Walking the dependency graph gives the ceiling:

```
serial dependency     contributes its own objective
redundant dependency  contributes P(at least k of n replicas up)
                      = sum over i>=k of C(n, i) p^i (1-p)^(n-i)
ceiling               = the product over the dependencies
```

Three serial dependencies at 99.9 per cent cap the caller at 99.7 per cent, so a 99.95 per cent
objective above them is unachievable however well the service itself behaves. Two independent
replicas of a 99.9 per cent dependency, one of which is enough, are worth 99.9999 per cent. This
is the common and rarely noticed failure the `UNACHIEVABLE_TARGET` flag exists for: the team is
held to a number no amount of their own work can reach.

The graph is acyclic by construction and the recursion is depth-limited, so the walk terminates
on any dataset.

## 4. Journeys

A critical user journey is a weighted set of objectives, and its composite is the
request-weighted mean of its components' achieved ratios. The roll-up names the worst component
and counts how many are alerting, because a journey that misses its objective is argued about
component by component.

## 5. Alert fatigue

Pages raised over the window are counted per objective, with the share that turned out to be
actionable and the pages per on-call shift. An objective that raised at least the policy's
minimum number of pages and whose actionable share is below the policy's floor is `NOISY_SLO` on
those grounds too: a pager that is wrong more often than it is right stops being read, and that
is a reliability problem, not a people problem.

## 6. Escalation

`POST /api/v1/incidents/escalate` assembles the response to an incident over a set of objectives.

**Severity** comes from the worst burn rate among them, the tier involved and the blast radius:
14.4x on a tier-one service or across five objectives is a SEV1; 14.4x anywhere, or 6x on a
tier-one service, is a SEV2; 3x, or five objectives, is a SEV3; anything else is a SEV4. A human
may override it, and the basis records that they did and who.

**Who is woken.** The policy names the roles each severity requires. Responders are picked from
the engineers actually on shift at the moment the window is measured, preferring the owning team,
then by who has been paged least. Nobody is called out twice in one incident, nobody already
paged for another is called again, and the chain walks one step further for every
acknowledgement timeout that has passed.

**Who is spared.** An objective already covered by another incident is deduplicated; everything
under a parent incident is suppressed; an objective with nothing firing is not paged for at all,
and the escalation says so rather than waking somebody for it. The page budget per incident caps
how many people are woken — the rest are notified without a page, with a warning that says so.

**The budget policy** is a consequence, not a punishment. A release freeze may only be applied
when at least one objective has actually spent its budget; asking for one over healthy objectives
is a 422 that shows how much budget each still has. Declining to apply one over a spent budget is
allowed, with a warning that the policy calls for it.

`SIMULATE` is the default and changes nothing. `COMMIT` records the incident, marks the
objectives as covered and marks the responders as paged. Both modes are idempotent on
`request_id`: the same key replays the first answer, and the same key with a different payload is
a 409.

## 7. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator derives them from the record's own numbers
using the published policy: the burn rate in each window against each alert condition, the budget
left after the maintenance exclusion, the objective against the dependency ceiling, the
dependencies' own burn, the measurement gap against the tolerance, and the pages raised against
the actionable floor.

The service computes its flags independently from the dataset. **The two agree exactly on all
500 records: nothing predicted is missed, and nothing is raised that was not predicted.** The
seeded scenarios place the conditions that make each flag reachable — an unachievable objective
is placed on a service whose dependencies genuinely cap it below the catalogue's top objective,
and a degraded-dependency record on a service that depends on one that has actually spent its
budget — so each scenario is true of the data rather than true by luck.

`DEPENDENCY_DEGRADED` is common in this dataset (it lands on roughly four objectives in ten).
That is what a dense dependency graph with a realistic number of unhealthy services implies, and
it is the point: in a real platform most teams are downstream of somebody else's bad week.

The engine never reads either synthetic field.

---

## 8. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes service_slos.json (500 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `SLO_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-slo-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `DEPENDENCY_DEPTH` | `4` | How far the achievability walk recurses |
| `UNACHIEVABLE_MARGIN` | `1e-9` | Tolerance before an objective is called unachievable |
| `MAX_AFFECTED_SLOS` | `200` | Objectives in one incident |
| `MAX_RESPONDERS` | `12` | Responders listed for one incident |
| `DATASET_PATH` | `./service_slos.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The alert conditions, the at-risk threshold, the freeze consequences, the page budget, the
actionable floor and the measurement-gap tolerance live in the dataset, not in the environment,
because they are policy the organisation agrees rather than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-slo-key-change-me"

# What would page right now, worst burn first
curl -s -H "$KEY" "http://localhost:8000/api/v1/slos/budget?alert_state=PAGE&sort_by=burn_rate"

# Objectives nobody can meet, however well they work
curl -s -H "$KEY" "http://localhost:8000/api/v1/slos/budget?achievable=false"

# Budgets about to run out
curl -s -H "$KEY" "http://localhost:8000/api/v1/slos/budget?max_remaining_pct=10&sort_by=hours_to_exhaustion&sort_dir=asc"

# One journey, end to end
curl -s -H "$KEY" "http://localhost:8000/api/v1/slos/budget?journey_id=CUJ-01"

# Model an escalation without paging anybody
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/incidents/escalate -d '{
  "request_id": "7f3a1c90-5d24-4e18-9b6a-2c7d8e1f4a05",
  "mode": "SIMULATE",
  "incident_id": "INC-2026-0417",
  "title": "Checkout latency breaching across the basket journey",
  "slo_ids": ["SLO-10001", "SLO-10002"],
  "declared_by": "a.okafor",
  "acknowledgement_delay_minutes": 25
}'
```

Query parameters for `GET /api/v1/slos/budget`:

* filters: `service_id`, `team`, `tier`, `sli_type`, `alert_state`, `flag` (all repeatable),
  `journey_id`, `min_burn_rate`, `max_remaining_pct`, `achievable`, `in_incident`;
* `sort_by`: `burn_rate` (default), `remaining`, `hours_to_exhaustion`, `pages` or `slo_id`, with
  `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `SERVICE_NOT_FOUND`, `TEAM_NOT_FOUND`, `FLAG_NOT_FOUND`, `JOURNEY_NOT_FOUND`,
  `SLO_NOT_FOUND`, `PARENT_INCIDENT_NOT_FOUND`;
* 409 `INCIDENT_ALREADY_ESCALATED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_SLOS`;
* 422 `BUDGET_NOT_EXHAUSTED`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 9. Data lifecycle

* Keep the SLI event counts at the resolution the shortest alerting window needs, and only for as
  long as the longest one does. A five-minute confirmation window needs five-minute buckets; a
  three-day window does not need them kept for three years.
* Keep the budget position and the alert history for longer than the event counts. The questions
  asked at a quarterly review are about budgets spent and pages raised, not about raw events.
* The on-call roster is personal data about when named people were awake. Keep it in the system
  that owns the rotation, retain it on that system's schedule, and keep the reliability service's
  copy to the window it reports on.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 10. Production hardening

* Measure the SLI where the user is, not where the server is. A request that timed out at the
  edge is a bad event even if the backend logged a 200.
* Exclude an approved maintenance window from both sides of the ratio at ingestion, with the
  approval recorded, rather than adjusting the budget afterwards. An adjustment nobody can trace
  to an approval is how a budget stops meaning anything.
* Alert on the burn rate, never on the raw error ratio, and keep the confirmation window. The
  reset-time problem is the single most common reason an SLO alert gets muted.
* Publish the dependency ceiling next to every objective. A target above it should be rejected at
  review, not discovered during an incident, and the fix is a conversation about redundancy or
  about the promise — not about the team's effort.
* Review the actionable share of pages as seriously as the budget itself, and retire or re-tune
  any objective below the floor. An alert that is usually wrong costs more reliability than the
  condition it watches.
* Make the error-budget policy's consequences automatic and visible — the freeze, the reliability
  allocation, the revert — and let them lift on their own when the budget recovers. A consequence
  that needs a manager's permission is not a policy.
