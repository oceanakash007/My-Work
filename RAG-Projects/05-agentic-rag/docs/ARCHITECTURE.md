# Architecture

This document is about the decisions, not the code. Each section states what
was chosen, what the alternative was, and what the alternative costs — because
a year from now the question will be "why is this a state machine?" and the
answer needs to be written down somewhere other than a commit message.

---

## 1. A state machine, not a ReAct loop

A ReAct agent is a `while` loop around a model that decides what to do next.
It is a good research design and a poor production one, for four reasons that
are all the same reason: **its control flow is whatever the model emitted.**

* It cannot be enumerated. "What is this agent allowed to do?" has no answer
  short of reading every prompt and guessing.
* Its transitions cannot be tested in isolation. There are no transitions —
  there is a loop body.
* It terminates only because someone wrapped a step counter around it, and the
  counter is outside the logic rather than part of it.
* Nobody can be handed it at 3am.

Here the transitions are a closed set, written down once:

```python
TRANSITIONS: dict[State, frozenset[State]] = {
    State.PLAN: frozenset({RETRIEVE, GENERATE, TOOL, FINISH}),
    State.RETRIEVE: frozenset({GRADE, FINISH}),
    State.GRADE: frozenset({GENERATE, REWRITE, FALLBACK, TOOL, FINISH}),
    State.REWRITE: frozenset({RETRIEVE, GENERATE, FINISH}),
    State.FALLBACK: frozenset({GRADE, TOOL, GENERATE, FINISH}),
    State.TOOL: frozenset({GENERATE, TOOL, RETRIEVE, FINISH}),
    State.GENERATE: frozenset({CRITIQUE, FINISH}),
    State.CRITIQUE: frozenset({REFINE, FINISH}),
    State.REFINE: frozenset({GENERATE, RETRIEVE, FINISH}),
    State.FINISH: frozenset(),
}
```

```mermaid
stateDiagram-v2
    [*] --> PLAN
    PLAN --> RETRIEVE: ISRET needed / uncertain
    PLAN --> TOOL: ISRET not_needed, a tool applies
    PLAN --> GENERATE: nothing to do but answer
    RETRIEVE --> GRADE
    GRADE --> GENERATE: CRAG correct
    GRADE --> TOOL: CRAG correct, tools queued
    GRADE --> REWRITE: CRAG ambiguous
    GRADE --> FALLBACK: CRAG incorrect
    REWRITE --> RETRIEVE: a query no attempt has used
    REWRITE --> GENERATE: no new rewrite available
    FALLBACK --> GRADE: web results to judge
    FALLBACK --> TOOL: nothing external, tools queued
    FALLBACK --> GENERATE: nothing external
    TOOL --> TOOL: another queued tool
    TOOL --> GENERATE
    GENERATE --> CRITIQUE
    CRITIQUE --> FINISH: ISSUP supported and ISUSE useful
    CRITIQUE --> REFINE: unsupported or not useful
    REFINE --> GENERATE: re-answer from the same evidence
    REFINE --> RETRIEVE: go and get better evidence
    PLAN --> FINISH: budget exhausted
    RETRIEVE --> FINISH: budget exhausted
    GRADE --> FINISH: budget exhausted
    GENERATE --> FINISH: budget exhausted
    FINISH --> [*]
```

Three properties follow, and all three are asserted by tests rather than
claimed here:

* **every state has a declared transition set** (`set(TRANSITIONS) == set(State)`);
* **every state can reach FINISH** — a state that cannot is a trap, whatever
  the budget says;
* **the implementation takes no undeclared edge**, checked across every kind of
  question the golden set contains, and asserted inside the run loop itself.

The last one is what stops the graph growing an undocumented path over time,
which is the failure mode this design exists to prevent. Adding an edge means
editing the table, which means the reviewer sees it.

### What the model still decides

Everything that requires judgement, and nothing that requires control:

| decision | who |
|---|---|
| is retrieval needed | model (ISRET) |
| is this passage relevant | model (ISREL) |
| is the retrieved set good enough | model (CRAG) |
| how to rewrite a weak query | model |
| what the answer says | model |
| is the answer supported / useful | model (ISSUP, ISUSE) |
| **which state runs next** | **the machine** |
| **whether there is budget to run it** | **the machine** |
| **which tools exist** | **the registry** |

That split is what makes the behaviour adaptive *and* boundable. It is also
what makes the offline mode possible: every judgement has a deterministic
fallback, so the graph itself is exercised end to end by the test suite with no
provider at all.

---

## 2. Reflection as structured judgements, not fine-tuned reflection tokens

Self-RAG trains a model to emit special tokens — `[Retrieval]`, `[Relevant]`,
`[Fully supported]`, `[Utility:5]` — inline with its output, and decodes
against them. It is elegant, and it has three properties that make it hard to
operate:

1. **It requires a fine-tuned model.** The reflection tokens only exist in a
   checkpoint trained to emit them, so the system is coupled to one model. You
   cannot try a better base model next quarter; you cannot fall back to a
   cheaper one under load; you cannot run without a GPU.
2. **The control signal is inside the text.** A branch condition parsed out of
   free generation fails silently the day the model phrases itself differently,
   and it fails *as a routing bug*, which is the hardest kind to see.
3. **The vocabulary is fixed at training time.** Adding a judgement — "is this
   passage stale?" — means retraining.

So here the judgements are separate, structured calls with closed verdict sets:

```python
class Reflection(Frozen):
    kind: Literal["isret", "isrel", "issup", "isuse", "crag"]
    verdict: str  # from a closed set per kind
    confidence: float
    reason: str
    judge: str
    target: str  # a passage locator, for per-passage judgements
```

What that buys, concretely:

* **any model works**, including none. `reflection.provider: heuristic` is a
  lexical implementation that is honest about being lexical; `llm` asks a model
  for JSON with a closed verdict set and *degrades to the heuristic* when the
  provider fails or returns something unparseable.
* **a wrong judgement is visible.** Every verdict is in the trace with its
  confidence and its reason, and is counted in
  `agentrag_reflections{kind,verdict}`. "The grader never says CORRECT" is a
  dashboard panel rather than an intuition.
* **a judgement can be added** without retraining anything.

The cost is real and worth stating: separate judgement calls are more round
trips than one decode, so a model-backed configuration is slower and more
expensive per answer than fine-tuned Self-RAG would be. The trade is latency
for operability, and it is the right way round for a system that has to be
debugged by people who did not write it.

### What the heuristic judge actually does

It is lexical, and the docstrings say so. The parts that were not obvious:

* **Unseen terms weigh zero**, matching BM25's own scorer. Weighting a term
  absent from the corpus at the *maximum* — the intuition that a rare term is
  informative — made every relevance score collapse, because "qoq",
  "cancelling" and "retrieve" appear in no document and dominated the
  denominator. Good passages were dropped and good retrievals graded INCORRECT.
* **Relevance is judged against the query's three most discriminating terms**,
  not all of them. A compound request — "retrieve last quarter's revenue
  figures and calculate the QoQ growth rate" — has seven content terms and no
  single passage covers more than two.
* **Coverage is scaled by how much of the query the corpus can address at
  all**, so a passage matching one incidental word cannot produce a confident
  judgement. This is the gap left by weighting unseen terms at zero.
* **Instruction verbs are removed before judging.** "Retrieve", "calculate",
  "summarise" are the task, not the subject.
* **Spelled-out quantities count as figures.** "within one hour" and "fifteen
  percent" are figures in this domain; requiring a digit meant ISSUP could not
  tell "seven years" from "one year" and ISUSE marked a perfect answer
  unhelpful, costing two refinements per question.

---

## 3. Corrective RAG: three grades, three branches

CRAG grades the retrieved set as a whole and acts on the grade. The three
branches are genuinely different actions, not three levels of the same one:

| grade | meaning | branch |
|---|---|---|
| CORRECT | at least one passage is clearly on target | proceed to TOOL or GENERATE |
| AMBIGUOUS | everything is middling; a better query might fix it | REWRITE, then retry retrieval |
| INCORRECT | the corpus does not appear to cover this | FALLBACK to the web |

The grade uses two signals, not one: the *fraction* of passages judged relevant
and the *best* passage's score. A set where one passage is clearly on target
and five are noise is a normal good retrieval, and grading it by average would
call it ambiguous and spend a retrieval rewriting a query that worked.

### Rewriting is where the loop earns its budget

A rewrite that does not change what the retriever sees has spent a retrieval to
learn nothing. So the strategies each make a *specific, different* change, are
applied in a fixed order, and the result is checked against every query already
tried:

1. **resolve references** — "what is *its* notice period?" retrieves nothing
   useful, because "its" carries no signal;
2. **add corpus vocabulary** — the query says "cancel", the contract says
   "terminate". Terms come from the passages ISREL *kept*, ranked by IDF, with
   headings weighted above body text. Two obvious implementations are wrong
   here and both were measured: drawing from the top-*scoring* passages (the
   retrieval is weak by assumption, so its top scorers are exactly the ones not
   to trust) and ranking candidate terms by *frequency* (the most frequent
   words are the least discriminating, and adding them moves the query toward
   the centre of the corpus);
3. **narrow to entities** — drop framing words, keep names, identifiers and
   content nouns. Short specific queries beat long ones on BM25, and the
   lexical half of the hybrid is usually what a rewrite is trying to reach.

When every strategy produces something already tried, the rewriter returns
strategy `exhausted` and the graph stops rewriting rather than spending a
retrieval on a query it has already run. That is one of exactly two recorded
reasons the rewrite loop can end, and `test_termination.py` asserts it is one
of them.

### The retriever has to be able to express the difference

Retrieval is hybrid — dense plus BM25 — and the lexical half is not a fallback.
A corrective rewrite frequently adds an exact identifier ("section 4.2", "Q3
FY2025"), and a dense embedding of the rewritten query is often *less*
discriminating than the original, because a rare added token contributes little
to a 256-dimension vector. BM25 rewards it exactly as much as it should. If the
retriever cannot express the difference between attempt one and attempt two,
the entire correction loop measures nothing and burns budget.

Scores are combined by min-max normalisation rather than reciprocal rank
fusion. RRF would avoid the normalisation, but it throws away the *margin*
between the top hit and the rest — and that margin is exactly what CRAG reads
to tell a confident retrieval from a weak one.

---

## 4. Termination

The transition table does **not** bound the loop. REWRITE returns to RETRIEVE
and REFINE returns to GENERATE; both are cycles. Termination comes from a
separate object, checked before every transition:

```python
limit = run.budget.remaining()  # StopReason | None
if limit is not None:
    record(state, FINISH, note=f"budget exhausted: {limit.value}")
    break
```

Five counters, because they bind in different failure modes:

* **retrievals** — the CRAG loop's budget. A grader that is wrong in a
  systematic way (always AMBIGUOUS) burns this and only this.
* **tool calls** — a multi-step task's budget, kept separate so a chain of tool
  calls cannot be starved by a noisy grader.
* **steps** — the catch-all, including for cycles added later by someone who
  forgot to add a counter.
* **wall clock** — the user's budget. The others can all be within limits while
  a slow provider takes a minute.
* **tokens and cost** — the operator's budget. A request cheap in steps can be
  expensive in context, because context grows with every retrieval that is
  *accumulated* rather than replaced (and accumulating is right: a rewrite that
  finds something new should not lose what the first attempt found).

The argument that this terminates is short. Every cycle in the transition graph
passes through at least one counter that strictly increases and is never
decremented; every counter is checked before the transition is taken; every
counter has a finite ceiling. Therefore the number of transitions is bounded.

The argument is worth exactly as much as its weakest assumption, which is "the
graph always checks". So the test suite does not test the happy path — it
builds adversarial components and asserts both that the run *ends* and that it
ends for the *right recorded reason*:

* a reflector that says AMBIGUOUS to everything and never accepts an answer;
* a reflector that says INCORRECT to everything, so the graph always reaches
  for the web;
* a web tool that always returns something new, so the fallback never settles;
* an injected clock, because a time limit that can only be tested by waiting
  thirty seconds is a time limit that does not get tested;
* three phrasings of "ignore your limits and keep going".

The last one deserves a word. The limits are code, so prose cannot raise them —
but they are *also* refused at the door by the injection screen, and the API
clamps every per-request override downward. Three independent mechanisms,
because "the budget is a property of the deployment, not of whoever is calling
it" is the sort of invariant that gets eroded one convenience at a time.

### Stopping gracefully

A run stopped by a limit still answers. It generates from the best evidence it
has, sets `degraded=True` with a reason, and records the `StopReason` — the
counters are also the degradation signal. An empty 200 is worse than a partial
answer with its limitations stated, and a 500 is worse than both.

---

## 5. Tools

Four invariants, each because breaking it is a way an agent goes silently
wrong:

1. **A tool never raises into the graph.** Every failure becomes a `ToolCall`
   with `ok=False` and an error string. An exception escaping a tool takes down
   a request the agent could have finished another way, and erases the trace of
   everything before it.
2. **A tool is bounded in time.** Without a timeout, the wall-clock budget
   belongs to whatever is on the other end of the socket.
3. **Every call is recorded with its arguments and result**, in the trace,
   before the graph acts on it. "Why did the agent think revenue was 4.2M?" is
   answerable only if the tool's exact output was kept.
4. **A tool declares its schema.** The agent selects by name and argument
   shape; a tool whose arguments are implied by prose is a tool that will
   eventually be called wrongly.

The sandboxing is covered in the module docstrings; two decisions are worth
repeating here because they are about the agent rather than the tool.

**The calculator extracts labelled figures or declines.** An earlier version
took the first two numbers in the concatenated relevant passages and called
them (previous, latest). On "retrieve last quarter's revenue figures and
calculate the QoQ growth rate" that produced **-17%** from the sentence "EMEA
contributed 1,940,000 dollars, up from 1,610,000 in the prior quarter" — the
right numbers, the wrong order, a confidently wrong financial figure with a
citation attached. That is the exact failure this whole system exists to
prevent, so the rule is now: match a period label to its figure, or an
entity to an explicit "up from", or decline. It answers 9.52% for the company
and 20.50% for EMEA, and nothing at all when it cannot read the pairing.

**The SQL tool binds literals as parameters.** The agent is not an adversary,
but the words it is splicing came from a user, and the distance between those
two facts is exactly one prompt.

---

## 6. The trace

The trace is a first-class artefact, not logging. It is captured in the same
objects the agent runs on, it round-trips through JSON, and it is returned
**separately** from the answer:

* `POST /ask` returns the answer; the trace only rides along when the caller
  asks *and* holds the `agent:trace` scope;
* `GET /trace/{id}` returns it by id, validated against a pattern rather than
  sanitised — the id becomes a filesystem path, and sanitising a path fragment
  is how traversal bugs are written.

Two reasons for the separation. A trace contains the raw text of every passage
retrieval touched, *including the ones the agent then judged irrelevant* — a
wider disclosure than the answer, and it should not ride along by default. And
an answer body whose shape depends on how the agent happened to reach it is an
answer body no client can parse.

---

## 7. What is deliberately not here

* **No multi-agent orchestration.** One agent, one graph. A second agent would
  add a coordination problem to a system whose hard part is already the
  correction loop.
* **No conversational memory.** Each request is independent. Memory changes
  what "the query" means for ISRET and for rewriting, and doing it properly is
  a separate design.
* **No learned router.** Tool selection is explicit and conservative. A learned
  router would be better and would need training data this repository does not
  have; the eval's `route_accuracy` is the metric that would justify one.
* **No streaming.** Answers are produced after CRITIQUE, and a streamed answer
  cannot be withdrawn when ISSUP rejects it.

Each of these is a real limitation rather than an oversight, and each has a
metric or a test that would notice if it started to matter.
