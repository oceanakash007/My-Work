# A session, captured

Every block below is real output, copied from a run of the committed code
(`mg --env dev`, terminal width 96, log level raised to `ERROR` so the structured log lines
do not crowd the tables). Nothing here is illustrative. The only editing is line wrapping:
a few long `detail` strings are folded to fit this page.

---

## 1. What is registered, and which versions are the same model

```
$ mg models --env dev

                           registered model versions
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ reference     ┃ implementati… ┃ fingerprint  ┃ identical to  ┃ tags          ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ fraud:v1      │ rules         │ 3b72a27838cb │ —             │ incumbent,    │
│               │               │              │               │ rules         │
│ fraud:v2      │ logistic      │ 102d60c3532c │ fraud:v2-copy │ candidate     │
│ fraud:v2-copy │ logistic      │ 102d60c3532c │ fraud:v2      │ aa-control    │
│ fraud:v2-ret… │ logistic      │ 9e14cd7e6366 │ —             │ candidate,    │
│               │               │              │               │ retrain       │
│ fraud:v3-fla… │ flaky         │ d9e0c94084a1 │ —             │ broken,       │
│               │               │              │               │ guardrail-fi… │
│ fraud:v3-slow │ slow          │ 4507ee80950c │ —             │ slow,         │
│               │               │              │               │ guardrail-fi… │
│ fraud:v4-dri… │ drifted       │ 9f9336edd449 │ —             │ drifted,      │
│               │               │              │               │ replay-fixtu… │
└───────────────┴───────────────┴──────────────┴───────────────┴───────────────┘
allow-listed implementations: drifted, flaky, logistic, rules, slow
```

The `identical to` column is the fingerprint doing work. `fraud:v2-copy` has byte-identical
parameters to `fraud:v2`, so deploying one against the other is an A/A test in which the
right answer is known in advance to be "no difference" — and that is the only way to find
out whether a decision rule is measuring anything.

The last line is the allow-list. `implementation` is resolved through it rather than
imported by name, which is what keeps a registry write from being code execution.

## 2. What the correction costs, before committing to it

```
$ mg boundary --env dev

alpha 0.05 spread over 40 planned looks
  per-look boundary: 0.004663
  naive alternative: 0.05 at every look, which is not an alpha at all

    requests needed per arm, by
        baseline error rate
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ baseline rate ┃ required sample ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ 0.1%          │ 336             │
│ 1.0%          │ 605             │
│ 5.0%          │ 1,743           │
│ 10.0%         │ 3,026           │
│ 20.0%         │ 5,128           │
└───────────────┴─────────────────┘
at a 2.0% non-inferiority margin. A rarer failure needs more traffic to measure,
which is why this is derived rather than a constant.
```

Read the table before choosing a margin. Those numbers are per arm, and they are the whole
reason a "1000 requests then promote" constant is wrong in both directions at once.

## 3. Where a request goes, computed rather than looked up

```
$ mg routing req-12345 --env dev

request req-12345 → fraud:v1
  assignment: per_request on key 'req-12345' (salt 'mgate')
  position:   0.467193
                  buckets
┏━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓
┃ reference ┃ role     ┃ range            ┃
┡━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━┩
│ fraud:v1  │ baseline │ [0.0000, 1.0000) │
└───────────┴──────────┴──────────────────┘
  shadows (copies, never returned): fraud:v2
```

`position` is `SHA-256(salt|key)` mapped into `[0, 1)`. It is the same number in every
process, on every machine, after every restart — which is why this question can be answered
about a request that was served last week.

## 4. A shadow, serving nobody

```
$ curl -s localhost:8000/health
{
    "env": "dev",
    "deployment": "fraud:v1 baseline 100%, fraud:v2 shadow",
    "canary_under_judgement": [],
    "rollbacks": 0,
    "last_rollback": null,
    "observations": 0
}

$ curl -s -o /dev/null -w "%{http_code}\n" -XPOST localhost:8000/predict \
    -H 'content-type: application/json' \
    -d '{"features":{"amount":420.0,"velocity_24h":3,"is_new_device":true},"request_id":"txn-88f1"}'
401

$ curl -s -XPOST localhost:8000/predict -H "authorization: Bearer $TOKEN" \
    -H 'content-type: application/json' \
    -d '{"features":{"amount":420.0,"velocity_24h":3,"is_new_device":true},"request_id":"txn-88f1"}'
{
    "request_id": "txn-88f1",
    "served_by": "fraud:v1",
    "role": "baseline",
    "score": 1.0,
    "label": "yes",
    "latency_ms": 0.023,
    "shadows_dispatched": 1
}
```

`shadows_dispatched: 1` and `served_by: fraud:v1`. The shadow ran on a copy of this request
and its answer went nowhere; `latency_ms` is the caller's, and it does not contain the
shadow's.

`/health` needs no token — a load balancer cannot hold one — and returns no predictions and
no features.

## 5. Scopes are separate

```
$ curl -s -XPOST localhost:8000/deploy/canary -H "authorization: Bearer $TOKEN" \
    -H 'content-type: application/json' -d '{"reference":"fraud:v2","weight":0.1}'
{
    "deployment": "fraud:v1 baseline 90%, fraud:v2 canary 10%"
}

# the same call with a token carrying only `predict`
$ curl -s -o /dev/null -w "%{http_code}\n" -XPOST localhost:8000/deploy/canary \
    -H "authorization: Bearer $PREDICT_ONLY" \
    -H 'content-type: application/json' -d '{"reference":"fraud:v2","weight":0.2}'
403
```

Anything that can score a transaction must not also be able to promote a model.

## 6. A canary with weight and no traffic is reported, not ignored

```
$ curl -s -XPOST localhost:8000/evaluate -H "authorization: Bearer $TOKEN"
{
    "verdict": "hold",
    "reason": "guardrail_no_traffic",
    "detail": "fraud:v2 has a weight of 10% and has served nothing. Either the router is
               not reaching it or the deployment was just made.",
    "looks_taken": 0,
    "required_sample": 0,
    "p_value": null,
    "boundary": null,
    "baseline": null,
    "candidate": null
}
```

A canary at 10% that has served nothing is a routing bug, and the quiet version of this is a
deployment that looks healthy for an hour because nothing is reaching the thing under test.

## 7. A broken canary, stopped by the guardrail

```
$ mg simulate -n 200 --canary fraud:v3-flaky --weight 0.5 --env dev

  200 synthetic requests
┏━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ variant        ┃ served ┃
┡━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ fraud:v1       │ 128    │
│ fraud:v3-flaky │ 57     │
│ failed         │ 15     │
└────────────────┴────────┘
deployment now: fraud:v1 baseline 100%, fraud:v2 shadow
rollback — guardrail_errors
  candidate error rate 20.8% over 72 requests, with a lower bound of 13.1%, clears the
absolute limit of 10.0%. No comparison with the baseline and no waiting for the full test:
a rate this high does not need one.
rolled back fraud:v1 baseline 50%, fraud:v3-flaky canary 50%, fraud:v2 shadow → fraud:v1
baseline 100%, fraud:v2 shadow (registry read: False)
```

Three things to read here.

*The lower bound, not the rate.* 20.8% observed with a **13.1% lower bound** against a 10%
limit. Comparing the observed rate against the limit instead fires on three errors in twenty
requests, which a variant with a true 5% rate produces about one time in thirteen — that one
line was an 11.7% false-rollback rate.

*72 requests, not 1,743.* The guardrail needed no derived sample and ran no test, because a
fifth of requests failing is not a hypothesis.

*`registry read: False`.* The rollback used the deployment held in memory. It would have
worked with the registry, the database and the control plane all unavailable, which is the
situation a rollback is usually needed in.

## 8. A clean candidate, and the event floor holding

```
$ mg simulate -n 4000 --canary fraud:v2-copy --weight 0.5 --env dev

 4000 synthetic requests
┏━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ variant       ┃ served ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ fraud:v1      │ 1946   │
│ fraud:v2-copy │ 2054   │
└───────────────┴────────┘
deployment now: fraud:v1 baseline 50%, fraud:v2-copy canary 50%, fraud:v2 shadow
hold — insufficient_events
  0 baseline and 0 candidate errors; 5 per arm are needed before a two-proportion test
means anything. The guardrails are still active.
```

This is the most instructive output in the file, and it looks at first like a failure.

Four thousand requests, a realised split within a percent of the configured one, and the
gateway promotes nothing. Neither of these two models ever fails, so the metric being
compared has **zero events in both arms**. A two-proportion test on zero and zero is
arithmetic on nothing, and without the floor it would happily "conclude" — a zero-error
baseline also shrinks the required sample, so the rule would reach its most confident verdict
from its least informative data.

`insufficient_events` is a distinct reason from `insufficient_sample` precisely because the
remedy is different: more traffic fixes one, and this one means the failure being measured is
too rare to measure this way at all. The right next steps are a metric with events, or a
replay plus a shadow period as the evidence for a manual promotion. The wrong next step is
lowering `min_events`.

## 9. Replay: the check that finds a wrong model

```
$ mg replay fraud:v2-copy --log traffic.jsonl --env dev
replayed 60 requests through fraud:v2-copy
  agreement:                100.0%
  mean absolute difference: 0.0

$ mg replay fraud:v4-drifted --log traffic.jsonl --env dev
replayed 60 requests through fraud:v4-drifted
  agreement:                0.0%
  mean absolute difference: 0.213125272
  r-0: served 0.415809477 → replayed 0.665809477 (Δ 0.25)
  r-1: served 0.296921658 → replayed 0.546921658 (Δ 0.25)
  r-2: served 0.60252569 → replayed 0.85252569 (Δ 0.25)
  r-3: served 0.473524785 → replayed 0.723524785 (Δ 0.25)
  r-4: served 0.763506335 → replayed 1.0 (Δ 0.236493665)
```

The first command is not a formality. It establishes that the log is reproducible — that
scoring it again with the version that served it gives the same answers — and without that,
the second command's disagreement could mean anything, including that the log came from a
different model.

The second is the whole point of replay. `fraud:v4-drifted` never errors, is never slow, and
passes every guardrail; its latency histogram is healthy. Every answer is shifted by exactly
0.25 (the last row shows 0.236 because the score clips at 1.0), and nothing in the live path
would have noticed.

## 10. Configuration and evidence in one place

```
$ mg status --env dev
env: dev
deployment:      fraud:v1 baseline 100%, fraud:v2 shadow
last known good: fraud:v1 baseline 100%, fraud:v2 shadow
decision rule:   alpha 0.05 over 40 looks → per-look boundary 0.004663, margin 2.0%,
                 evaluating every 20 requests
routing:         per_request (sticky key entity_id)
shadow:          enabled=True sample_rate=1.0 max_concurrency=8
observations:    0  decisions: 0  rollbacks: 0
```

The per-look boundary is on the status page rather than in a comment somewhere, because the
number nobody believes until they see it is the difference between the nominal alpha and the
level actually applied.

## 11. Metrics

```
$ curl -s localhost:8000/metrics | grep -E '^mgate_(requests|decisions)_total'
mgate_requests_total{outcome="ok",reference="fraud:v1"} 1.0
mgate_requests_total{outcome="shadow",reference="fraud:v2"} 1.0
mgate_decisions_total{reason="guardrail_no_traffic",verdict="hold"} 1.0
```

The shadow's request is counted with `outcome="shadow"`, not `outcome="ok"`. Pooling the two
would put a variant that answers nobody into the same series as the one serving production.

## 12. The gate

```
$ mg eval --env test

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

`false_rollback_rate` is 1.7%, not 0%: one A/A case out of the four still rolls back
occasionally, against a 10% threshold. It is aggregated by **worst case** rather than
averaged, because one case at 16.7% behind three at 0% averages to 4% and passes — which is
how a broken case hides.
