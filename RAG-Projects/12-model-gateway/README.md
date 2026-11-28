# mgate — a model gateway whose canary decisions are honest about evidence

[![ci](https://github.com/example/mgate/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Routing traffic between model versions is easy. Deciding whether the new one is better
is the part that goes wrong, and it goes wrong in a specific, measurable way:

```python
if canary.error_rate <= baseline.error_rate:
    promote()
```

With two **identical** models and a few hundred requests each, that comparison is true
about half the time. Add "and at least 200 requests" and it is still true about half the
time. A gateway using it promotes noise and rolls back noise, and its deployment history
looks like diligence while containing no information.

## The demonstration

`scripts/aa_demo.py` runs deployments in which the canary *is* the baseline — the same
parameters, the same behavioural fingerprint. Any verdict other than "hold" is a decision
made about nothing:

```
$ python scripts/aa_demo.py

  400 deployments in which the canary IS the baseline.
  Any verdict other than 'hold' is a decision made about nothing.

  rule                         promote  rollback    hold
  naive inequality                60%       40%      0%
  sequential, corrected            0%        0%    100%
```

The naive rule concluded something in **every single deployment**. Not because the
arithmetic is wrong — `canary <= baseline` is exactly what it says — but because it has
no notion of evidence.

And the other half of the argument, because a rule that always held would pass that
test too (`scripts/ab_demo.py`):

```
  scenario                 rates  expected   naive  corrected  requests
  catastrophic            5%→25%  rollback    100%       100%        20
  genuinely_worse         5%→11%  rollback     85%        91%     1,650
  within_margin            5%→6%   promote     26%        72%     3,600
```

Read the last column. **Rolling back is cheap and promoting is expensive** — twenty
requests to stop a catastrophe, thousands to establish that a candidate is not worse than
the declared margin. That asymmetry is the right risk posture for a system that changes
what production does, and it is the opposite of the naive rule, which does both instantly
and neither reliably.

The middle row is worth a second look, because it is the honest cost of the design. An
11% error rate against a 5% baseline is a doubling, and it still takes about 1,650 requests
to act on: 11% is only just over the 10% absolute limit, so the guardrail has to accumulate
evidence before its *lower* bound clears the threshold, and the statistical test cannot run
until the derived sample has arrived. A gateway claiming to catch a regression like that in
tens of requests is a gateway that has skipped one of those two steps.

---

## Five minutes

```bash
git clone <this repo> && cd 12-model-gateway
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

scripts/demo.sh                          # the whole tour
# or, a piece at a time:
mg models                                # what is registered, and which versions are identical
mg boundary                              # what the sequential correction actually costs
mg routing req-12345                     # which variant this request goes to, computed not looked up
mg simulate -n 200 --canary fraud:v3-flaky --weight 0.5
mg replay fraud:v4-drifted               # the check that finds a wrong model, not a broken one
mg eval --env test                       # the quality gate
```

Everything runs offline. The models are deterministic pure functions from an allow-list,
so the tests are about routing and decisions rather than about somebody else's uptime.

---

## The three mechanisms, kept separate

**Guardrails are absolute and immediate.** A quarter of requests failing does not need a
p-value. They compare against a fixed threshold rather than against the baseline — a
baseline that is *also* broken must not license a broken canary — and they fire on tens of
requests.

But an absolute threshold is still a statistic. Comparing the observed rate against the
limit fires on three errors in twenty requests, which a variant with a true 5% rate
produces about one time in thirteen. So a guardrail fires when the *lower confidence
bound* on the rate clears the limit. That one change took this repository's false-rollback
rate from 11.7% to 0.0%.

**The comparison is a test with stated properties.** A non-inferiority margin, a
false-positive rate, a power, and a correction for looking repeatedly. Sample sizes are
*derived* from those rather than configured as "1000 requests", because detecting a
one-point degradation from a 1% error rate needs an order of magnitude more traffic than
from a 20% one.

**Peeking is corrected for.** A gateway evaluates continuously, which means testing the
same hypothesis many times. The per-look boundary comes from a Pocock-style constant
boundary, and the boundary actually applied is recorded on every decision:

```
$ mg boundary

alpha 0.05 spread over 40 planned looks
  per-look boundary: 0.004663
  naive alternative: 0.05 at every look, which is not an alpha at all

    requests needed per arm, by baseline error rate
  0.1%  →    336     5.0%  →  1,743    20.0%  →  5,128
  1.0%  →    605    10.0%  →  3,026
```

A gateway that tests at 0.05 forty times and writes "p < 0.05" in its log is not lying
about the arithmetic. It is lying about what the arithmetic means.

## Shadow isolation

A shadow receives copies of traffic and its answers are discarded. Three properties, each
easy to lose in a refactor and invisible when lost:

* its result is never returned to a caller;
* its exception can never fail a request;
* **its latency is never in the caller's.**

The third is the one that gets lost. An `await shadow(...)` in the request path is a
shadow that has silently become a dependency, and it is discovered during the first
incident where the shadow is the slow thing. The gate tests it with a shadow that sleeps
120ms against a 5ms budget on the caller's latency, and with one that fails a quarter of
its requests.

A shadow also gets no weight. `Deployment` refuses a weighted shadow with a message
saying why: a weighted shadow is a canary nobody declared.

## Rollback that cannot deadlock

The last known good deployment is held **in memory**. Rolling back needs no registry read,
no file, and no network:

```
$ mg rollback
fraud:v1 baseline 50%, fraud:v3-flaky canary 50% → fraud:v1 baseline 100%
registry read: False
```

"We could not roll back because the bad deploy had taken down the control plane" is a real
outage shape, and the fix is one field. The gate asserts `used_registry` is false.

`last_known_good` is only updated when the *current* deployment has no canary: a
deployment under judgement is by definition not yet known to be good, and recording it as
the rollback target means rolling back to the thing that was breaking.

## Replay: the check that finds a wrong model

```
$ mg replay fraud:v4-drifted
replayed 60 requests through fraud:v4-drifted
  agreement:                0.0%
  mean absolute difference: 0.205401153
```

`fraud:v4-drifted` never errors, is never slow, and passes every guardrail. Its latency
histogram is healthy. Only a comparison of *outputs* notices, and replay runs before it
serves any traffic at all.

The comparison has to hold the architecture still, which is a mistake this repository made
first and fixed second. `fraud:v4-drifted` is `fraud:v2` shifted by 0.25, so replaying it
against traffic logged by the *rules* baseline also disagrees — and it disagrees because a
threshold rule and a logistic model are different models, which is not drift. `mg demo`
therefore replays the serving version first and shows 100% agreement: a log that is not
reproducible makes every subsequent difference meaningless.

## What it does

| Part | What it guarantees | Where |
|---|---|---|
| Registry | Implementations resolved through an allow-list, so a registry write is not code execution | `registry.py`, `predictors.py` |
| Router | Assignment is a hash of a stable key: reproducible from the request, balanced, salted per experiment | `router.py` |
| Gateway | Shadow isolation, attribution, in-memory rollback | `gateway.py` |
| Decision | Guardrails with confidence bounds, sequential non-inferiority testing | `decide.py` |
| Replay | Logged traffic scored by a candidate before it serves any | `gateway.py` |
| Gate | 33 cases with verdicts known from their definitions | `eval/harness.py` |

## The decisions worth arguing about

**`hold` is the common answer, and that is the point.** A rule that mostly declines to
conclude is the price of a rule whose conclusions mean something.

**The margin is not zero.** Zero says no regression however small is acceptable, which
means never promoting anything, which means the test gets switched off and somebody
promotes by hand on a Friday. The golden set contains a case where a within-margin
candidate *must* be promoted, so the margin cannot quietly become zero.

**Sample sizes are sized from an upper bound on the baseline rate, not the point
estimate.** A run of luck that makes the baseline look cleaner than it is both shrinks the
required sample and inflates the apparent difference — the two errors compound, and the
rule reaches its most confident conclusions from its least informative data.

**The comparison waits for a minimum number of *errors*, not just requests.** The normal
approximation behind every number needs a handful of events to mean anything.

**`per_request` assignment by default.** `sticky` is needed when a user seeing two versions
would be visibly inconsistent, and it makes the comparison one between two different sets
of users — a real confound with few entities. The default is the statistically honest one,
and choosing otherwise should be a decision somebody made.

## The gate

```
metric                       score   threshold
assignment_balance           1.000       0.950  ok
decision_accuracy            1.000       1.000  ok
false_rollback_rate          0.017       0.100  ok
replay_fidelity              1.000       1.000  ok
rollback_integrity           1.000       1.000  ok
shadow_isolation             1.000       1.000  ok

33 cases, 33 passed, 6.3s
GATE PASSED
```

Every expected verdict follows from its scenario's definition rather than from a recorded
run. `false_rollback_rate` counts **rollbacks only**: in an A/A test a promotion is a
correct answer, because the candidate genuinely is non-inferior — a distinction it took a
failing gate to notice.

`tests/unit/test_ablations.py` removes one property at a time — the sequential correction,
the guardrail's confidence bound, the event-count floor, shadow isolation — and asserts the
gate fails and names the right metric.

## The API

| Endpoint | Scope | For |
|---|---|---|
| `POST /predict` | `predict` | A prediction, with the variant that served it |
| `GET /deployment` `/routing/{id}` | `predict` | What is serving, and where a request would go |
| `POST /deploy/canary` `/deploy/shadow` `/evaluate` | `deploy` | Changing what production serves |
| `POST /replay` | `admin` | A replay report quotes logged production features |
| `GET /status` | `admin` | Configuration and evidence |
| `GET /health` `/metrics` | — | Operations |

JWT with the algorithm from configuration, `exp` required, audience and issuer verified.
`predict` and `deploy` are separate scopes: anything that can score a transaction should
not also be able to promote a model.

## Where to look next

* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — the decision rule in full, why Pocock
  rather than Sidak, the sticky-assignment confound, and where this design stops working.
* [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — choosing a margin and an alpha, reading a
  decision, what to do when a canary holds forever, and a troubleshooting table.
* [`docs/examples/sample_session.md`](docs/examples/sample_session.md) — a full session
  captured from a real run.
* [`CONTRIBUTING.md`](CONTRIBUTING.md) — including how to add a golden case without
  weakening the gate.

## Licence

MIT. See [LICENSE](LICENSE). The models are synthetic and score invented transactions.
