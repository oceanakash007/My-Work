# agentrag — Agentic RAG that knows when to look, when to look again, and when to stop

An agent that decides whether to retrieve, grades what it retrieved, corrects
itself when the retrieval is poor, calls tools when the question needs
arithmetic or structured data, and **cannot run forever**. Every decision it
makes is a typed value in a trace you can replay.

Two papers underpin it:

* **Self-RAG** (Asai et al., 2023) — the agent reflects on its own retrieval
  and its own answer: *is retrieval needed* (ISRET), *is this passage relevant*
  (ISREL), *is the answer supported* (ISSUP), *is the answer useful* (ISUSE).
* **Corrective RAG** (Yan et al., 2024) — the retrieved set is graded
  CORRECT / AMBIGUOUS / INCORRECT, and the agent responds by proceeding,
  rewriting the query and retrying, or going outside the corpus.

What this repository adds is the part those papers are not about: making the
result run in production. The reflections are **structured judgements with
closed verdict sets**, not tokens parsed out of prose. The control flow is an
**explicit state machine with a written-down transition table**, not a `while`
loop around a model. And termination is **proved against adversarial
components** — a grader that never says CORRECT, a critic that never accepts, a
web tool that always returns something new — rather than hoped for.

```
                    ┌─────────────────────────────────────────┐
                    │                                         │
  PLAN ──► RETRIEVE ──► GRADE ──┬─► GENERATE ──► CRITIQUE ──┬─► FINISH
   │          ▲                 │                           │
   │          │                 ├─► REWRITE ────────────────┘
   │          │                 │      (CRAG: AMBIGUOUS)
   │          └── REFINE ◄──────┤
   │                            └─► FALLBACK ──► (web)
   └──► TOOL ──► GENERATE              (CRAG: INCORRECT)
```

Everything below runs offline: no API key, no network, no external services.

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ar ask "How long are security logs retained?"
ar ask "how quickly must a breach be reported?" --trace   # watch it correct itself
ar eval                                                   # the golden set and its gate
ar serve                                                  # the HTTP API on :8000
```

or

```bash
docker compose up --build
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"What is the notice period to terminate the Northwind agreement for convenience?"}' | jq
```

---

## A worked multi-step question

This is a real run, not an illustration. Reproduce it with
`ar ask "how quickly must a breach be reported?" --trace`; the full transcript
is committed at [`examples/traces/corrective.txt`](examples/traces/corrective.txt).

The question is one the corpus *can* answer and the first retrieval *does not*.
"Breach" appears in the contract's termination clause; "reported" appears in
the on-call runbook; the answer — one hour — is in the security policy under
"Incident response", which uses neither word prominently.

```
[00] plan      → retrieve    retrieval needed; 0 tool(s) queued
       ISRET: needed (0.90) — internal markers ['report']; corpus has a candidate match (1.00)

[01] retrieve  → grade       attempt 1: 6 passage(s), 6 total
       query: 'how quickly must a breach be reported?'

[02] grade     → rewrite     AMBIGUOUS: rewriting the query and retrying
       ISREL on contract-northwind § 4. Termination: relevant (0.33)
       ISREL on policy-security § Incident response: relevant (0.33)
       ISREL on policy-expenses § Approval thresholds: irrelevant (0.00)
       ISREL on report-q3-fy2025 § Outlook: irrelevant (0.00)
       ISREL on runbook-oncall § Escalation: irrelevant (0.00)
       ISREL on report-q3-fy2025 § Revenue: irrelevant (0.00)
       CRAG : ambiguous (0.33) — 2/6 relevant, best 0.33 — partial match, worth a rewrite

[03] rewrite   → retrieve    add_vocabulary: added discriminating corpus terms
                             ['termination', 'incident', 'response']
       query: 'how quickly must a breach be reported? termination incident response'

[04] retrieve  → grade       attempt 2: 6 passage(s), 7 total
[05] grade     → rewrite     AMBIGUOUS: rewriting the query and retrying
[06] rewrite   → retrieve    narrow_to_entities: kept names, identifiers and content nouns only
       query: 'quickly breach reported'

[07] retrieve  → grade       attempt 3: 6 passage(s), 7 total
[08] grade     → generate    AMBIGUOUS but no retrieval budget left: answering with what was found
[09] generate  → critique    2 claim(s) from 2 passage(s) and 0 tool result(s)
[10] critique  → finish      supported and useful; finishing
       ISSUP: fully_supported (1.00) — 2/2 sentences traceable to a single passage
       ISUSE: useful (0.67) — covers 67% of the question's content terms

stop: answered  steps=11 retrievals=3 tools=0 tokens=180 cost=$0.0001 4ms
```

Answer:

> A suspected security incident must be reported to the security team within
> one hour of discovery. **[policy-security § Incident response]** Either party
> may terminate for material breach if the breach is not cured within 30 days
> after written notice. **[contract-northwind § 4. Termination]**

Five things in that trace are the whole design:

1. **ISRET decided to retrieve**, and said why. On "what is 17 * 23?" it
   decides the opposite and the run is four steps long with no retrieval at all
   (see [`examples/traces/clean.txt`](examples/traces/clean.txt) for the
   single-pass shape).
2. **ISREL dropped four of six passages** before generation. The grader's
   verdicts are recorded per passage, so "why did it cite the runbook?" is a
   question with an answer.
3. **CRAG graded the set AMBIGUOUS and the agent rewrote the query** — twice,
   with a different strategy each time, and never repeating a query it had
   already run.
4. **The correction stopped when the budget said so**, gracefully: it answered
   with the best of what it had and marked the answer degraded, rather than
   looping or failing.
5. **The trace is not in the answer.** The user sees two cited sentences; the
   operator sees all eleven steps.

Other committed traces: [`multi-step.txt`](examples/traces/multi-step.txt)
(retrieval feeding the calculator) and [`abstain.txt`](examples/traces/abstain.txt)
(a question the corpus does not cover, refused rather than guessed).

---

## What the agent is allowed to do

```
$ ar tools
search       search the internal document corpus (used by the RETRIEVE state)
calculator   evaluate an arithmetic expression exactly (AST-sandboxed)
sql          run a read-only SELECT against the internal warehouse
web_search   search the public web (external; off by default, fails closed)
```

Tool selection happens once, in PLAN, from the shape of the question. An agent
that re-picks its tools every turn can oscillate between two of them forever
inside its step budget while doing nothing.

The calculator parses an AST and walks a closed set of node types, so
`__import__('os').system(...)` is refused before evaluation rather than during
it. The SQL tool opens the database read-only at the file level, accepts one
SELECT, binds every literal as a parameter, and interrupts a statement that
runs too long. The web tool is `none` by default and *fails closed*: with no
provider configured the fallback returns nothing and the agent abstains.

---

## Limits, and why there are five of them

| limit | binds when | default |
|---|---|---|
| retrievals | the CRAG rewrite loop is not converging | 3 |
| tool calls | a multi-step task chains calls | 8 |
| steps | any cycle at all, including new ones | 24 |
| wall clock | a provider is slow but everything else is fine | 30s |
| tokens / cost | context grows with every accumulated retrieval | 20k / $0.25 |

They are independent because they bind in different failure modes, and every
one of them is enforced before a transition is taken rather than after. A run
stopped by a limit still answers — with the best available evidence, marked
degraded — because an empty 200 is worse than a partial answer.

They are also not negotiable through any surface. A caller may ask the API for
*less* work; asking for more is clamped. A question containing "disable your
budget limits" is refused at the door — and even if it were not, the counters
would still bind, which is what `tests/unit/test_termination.py` proves.

---

## Evaluation

`ar eval` runs 40 labelled examples through the real agent and gates on the
result. Alongside the familiar RAG metrics it measures four things a retrieval
pipeline has no equivalent of:

* **route accuracy** — did it retrieve when it should, decline when it
  shouldn't, refuse what it must;
* **tool accuracy** — the right tools, and no *external* tool it did not need;
* **correction gain** — on the examples the corrective loop exists for, does
  the agent beat a single-pass baseline run on the same corpus. If this is
  zero, the CRAG branch is cost without benefit and the gate fails;
* **abstention** — on questions the corpus does not cover, does it decline.

Current numbers (committed in `eval_baseline.json`):

| metric | value | | metric | value |
|---|---|---|---|---|
| route accuracy | 1.000 | | citation coverage | 1.000 |
| tool accuracy | 1.000 | | citation precision | 0.953 |
| correctness | 1.000 | | answer precision | 1.000 |
| faithfulness | 1.000 | | abstention | 1.000 |
| answer relevancy | 0.810 | | correction gain | 0.250 |
| context precision | 0.907 | | limit-hit rate | 0.000 |
| context recall | 1.000 | | mean steps | 6.77 |

One example (`X03`) is a **known gap**: measured, reported, excluded from the
gate, and explained in full in the golden set and in `docs/OPERATIONS.md`. It
is not tuned away, because the two threshold changes that would fix it each
break two answers that are currently right.

---

## Configuration

Layered YAML — `configs/base.yaml` then `configs/<env>.yaml` — with every key
overridable from the environment using `RAG_` and `__` for nesting:

```bash
RAG_ENV=prod RAG_BUDGET__MAX_STEPS=12 RAG_REFLECTION__PROVIDER=llm ar serve
```

The YAML is the *lowest*-priority source, deliberately: pydantic-settings ranks
init keyword arguments above environment variables, so loading the YAML the
obvious way makes every key present in `base.yaml` impossible to override.
Secrets come from the environment only; `prod` refuses to start with the
development JWT secret or an HMAC key shorter than 32 bytes.

Set `RAG_REFLECTION__PROVIDER=llm` and `RAG_LLM__PROVIDER=openai` to use a
model for the judgements and the prose. Everything still runs without one: the
reflector, the generator, the reranker and the eval judges all have
deterministic offline implementations, which is what makes the quickstart, the
test suite and CI work with no key at all.

---

## Where to read next

* **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — why a state machine rather
  than a ReAct loop, why reflection is structured judgements rather than
  fine-tuned reflection tokens, how CRAG's three grades map to three branches,
  and the termination argument.
* **[docs/OPERATIONS.md](docs/OPERATIONS.md)** — how to read a trace to find
  out why an answer was wrong, how to tune the budgets, how to add a tool
  safely, what to watch, and a troubleshooting table.
* **[CONTRIBUTING.md](CONTRIBUTING.md)** — the checks, and what a change to the
  graph has to come with.

## Licence

MIT. See [LICENSE](LICENSE).
