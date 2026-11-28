# Architecture

Why this agent is a `StateGraph` rather than an `AgentExecutor`, how the
retriever is assembled out of LangChain parts, how memory actually persists,
and where all of it stops working.

---

## 1. The graph

This is `graph.get_graph().draw_mermaid()` from the compiled graph, tidied only
by removing LangGraph's styling lines. `tests/unit/test_graph_and_nodes.py`
fails if the edges below stop matching the code.

```mermaid
graph TD;
    __start__([start]);
    call_tools(call_tools);
    retrieve(retrieve);
    grade_documents(grade_documents);
    rewrite_query(rewrite_query);
    web_search(web_search);
    generate(generate);
    grade_answer(grade_answer);
    finish(finish);
    __end__([end]);

    __start__ --> call_tools;
    call_tools -.->|arithmetic only| generate;
    call_tools -.->|everything else| retrieve;
    retrieve --> grade_documents;
    grade_documents -.->|a relevant document| generate;
    grade_documents -.->|nothing relevant, budget left| rewrite_query;
    grade_documents -.->|nothing relevant, budget spent| web_search;
    rewrite_query --> retrieve;
    web_search --> generate;
    generate --> grade_answer;
    grade_answer -.->|ungrounded, budget left| generate;
    grade_answer -.->|grounded but off topic| web_search;
    grade_answer -.->|good, or out of budget| finish;
    finish --> __end__;
```

Eight nodes, five conditional edges, three bounded loops. The dotted edges are
the product; everything else is plumbing.

---

## 2. Why `StateGraph` and not `AgentExecutor`

The older LangChain agent is a `while` loop: prompt the model, parse its
choice, run a tool, append the result, repeat until the model emits a final
answer. It works, and it fails in four specific ways that this system cannot
afford.

**Termination depends on the model.** The loop ends when the model decides to
stop. `max_iterations` exists, but it is a blunt outer bound, not a policy —
you cannot say "rewrite the query at most twice, then try the web once, then
refuse". Here every loop is bounded by a counter in typed state, checked by a
function you can read: `route_after_grading` is eleven lines and contains the
entire retry policy. `tests/unit/test_graph_and_nodes.py` drives each branch
directly.

**The decision is invisible.** In a ReAct loop the choice lives inside the
model's output. You can log it, but you cannot *test* it without running a
model, and you cannot count it without parsing prose. Here each decision is a
named edge, incremented into `lcagent_route{decision=...}`. "How often does the
agent leave the corpus?" is a Prometheus query rather than a log-mining
exercise.

**State is a message list.** `AgentExecutor` carries its working set as
accumulated chat messages, so anything the agent knows has to be re-derived
from text on every step. Here `AgentState` is a `TypedDict` with fields:
`documents`, `relevant_fraction`, `groundedness`, `rewrites`, `trail`. The
grading node writes a number; the routing function reads a number.

**Correction is not expressible.** The Self-RAG and CRAG patterns are
conditional: *if* the retrieved documents grade badly, *then* reformulate and
retrieve again; *if* the answer is ungrounded, *then* regenerate. In a single
ReAct loop these become prompt instructions and the model may or may not follow
them. As edges they either fire or they do not, and the eval asserts which.

The cost is honest: more code, and a graph you have to design rather than a
loop you can instantiate. For a demo, `AgentExecutor` is less work. For
something that has to be debugged at 3am by someone who did not write it, the
edges are worth it.

### What `total=False` buys

`AgentState` is `total=False` so every node returns a *partial* update. A
TypedDict requiring every key would force each node to restate the whole state,
which is how one node silently reverts another's work. The cost is that a
mistyped key is not an error — it just does nothing, which is the most common
LangGraph bug there is. Two defences: every field is declared and `mypy
--strict` checks the constructor calls, and every node appends to `trail`, so a
node that ran but did nothing is visible in the output.

### The reducer on `messages`

```python
messages: Annotated[list[BaseMessage], add_messages]
```

`add_messages` appends. Without the annotation the field *replaces*, and a
conversation remembers only the previous turn — which looks like working memory
until the third one. `tests/integration/test_memory_across_requests.py`
asks a third question specifically to catch that.

---

## 3. The retriever

```
HybridRetriever                      (ours: provenance, metrics, top_k)
└── ContextualCompressionRetriever   (LangChain)
    ├── PairwiseReranker             (ours: a BaseDocumentCompressor)
    └── EnsembleRetriever            (LangChain)
        ├── Chroma(...).as_retriever()   dense
        └── BM25Retriever                lexical
```

**Why hybrid.** Dense retrieval matches meaning and misses exact rare tokens:
ask for `413` or `50,000 series` and you get passages about the right *topic*.
BM25 matches exact terms and misses paraphrase: ask "what does it cost to keep
data longer" and it never reaches "Retention pricing". The failure modes are
complementary, which is the only honest reason to run two retrievers.

**Why `EnsembleRetriever` rather than a weighted score sum.** A cosine
similarity and a BM25 score are not the same quantity and share no scale.
Adding them is a category error that happens to produce a number.
`EnsembleRetriever` fuses by reciprocal rank:

```
score(d) = Σ  weight_i / (k + rank_i(d))          k = 60
```

Only positions within a single list are ever compared, so `dense_weight` and
`bm25_weight` answer a question that has an answer: how much is a dense rank
worth against a lexical rank. The defaults are 0.6/0.4 because this corpus is
prose; a corpus of error codes and identifiers would want the reverse.

One property worth knowing: at k = 60 the curve is nearly flat across the first
few ranks, so RRF rewards *agreement between retrievers* far more than a
slightly better position in one of them. A document returned by both at ranks 2
and 1 scores 0.0163; one returned by a single retriever at rank 1 scores
0.0082. `tests/integration/test_smoke_after_upgrade.py` pins exactly that.

**Why the reranker is a `BaseDocumentCompressor`.** Because then the whole
stack is still one `BaseRetriever`. It can be handed to LangGraph, to
LangServe, to `create_retrieval_chain`, or to anything else in the ecosystem,
and every one of them gets the hybrid *and* the rerank. A pipeline that reranks
in application code has a retriever that is a lie to every other consumer.

**What the reranker adds.** Retrieval scores query and document independently —
the document's vector was computed before the question existed. A cross-encoder
scores the *pair*, so it can tell that a passage containing "$0.03 per GB per
month" answers "what does retention cost" while a passage using the word "cost"
three times in another sense does not. Far too expensive over a corpus, exactly
right over twelve candidates.

**And it drops, not just reorders.** `rerank_min_score` removes documents below
the floor entirely. A compressor that only reorders still hands the generator
its worst candidate; dropping is what leaves the graph with *nothing* on an
out-of-corpus question, which is the signal the corrective branch needs.

**`matched_on`.** Every returned document says which branch could have produced
it: `dense`, `lexical`, `both`, or `fused`. When a retrieval looks wrong, "the
embedding is not working" and "the query shares no term with the corpus" are
different bugs with different fixes, and they are indistinguishable from a
ranked list alone.

### Chunking: why `MarkdownHeaderTextSplitter` first

The corpus is structured documentation whose author already drew the semantic
boundaries. The alternatives:

* `RecursiveCharacterTextSplitter` alone cuts on a token budget. It will split
  "Retention pricing" from the sentence giving the rate, and then neither chunk
  answers the question. The split point is chosen by arithmetic, and arithmetic
  does not know that the heading is what makes the paragraph findable.
* `SemanticChunker` finds boundaries by embedding distance. Often good,
  occasionally surprising, costs an embedding call per sentence at ingest, and
  is not reproducible across embedding-model versions. For a corpus that
  *declares* its boundaries in the markup, it is paying to infer something the
  document already states.
* `MarkdownHeaderTextSplitter` splits on headers and — the part that matters —
  promotes them to metadata. `_finalise` then prefixes the heading trail onto
  `page_content`, so it reaches the **embedding**. A chunk reading "It divides
  the whole-life cost of a system by the energy it delivers" is unretrievable
  alone and obvious once prefixed with "Meridian Platform Pricing > Retention
  pricing". Metadata a retriever never reads cannot help it find anything.

The recursive splitter still runs, but only as a second pass over sections too
long to embed well. Structure first; arithmetic only where structure runs out.

The prefix is stripped again in `render_context` before the text reaches the
generator — it is there for the embedder, and leaving it in produces answers
that say the same heading three times before reaching the content.

---

## 4. Memory and checkpointing

LangGraph checkpoints the whole state after every node, keyed by `thread_id`.
That single mechanism is what makes multi-turn work across separate HTTP
requests, including requests that land in different processes: request two
resumes from what request one wrote.

```
POST /ask {"question": "...", "thread_id": "abc"}   →  checkpoint written
POST /ask {"question": "...", "thread_id": "abc"}   →  resumed from it
```

`tests/integration/test_memory_across_requests.py` proves it against a live
server with a SQLite saver, with a follow-up — *"What is the time limit for the
same thing?"* — that names neither queries nor limits and is answerable only if
the first turn was remembered.

**Savers.** `InMemorySaver` for tests (no file to leak between them),
`SqliteSaver` for single-node deployments, `PostgresSaver` for anything with
more than one replica. `prod` refuses to start with the in-memory saver:
conversations would vanish on restart and would not be shared between replicas,
so half of a user's requests would find no history.

**Three things checkpointing does not do for you.**

*Reset per-turn state.* Resuming means everything left in state carries into
the next turn. `generations` did, so the second question on any thread began
with its correction budget already spent and its reported `trail` was both
turns concatenated. `AgentService._turn_input` now resets every per-turn field
explicitly and leaves exactly one alone: `messages`.

*Trim the history.* An unbounded conversation grows until it costs more than
the answer, and it degrades retrieval long before that because the question is
diluted by everything before it. `memory.max_turns_in_context` bounds what
reaches the model.

*Expire anything.* The savers delete nothing, ever. `memory.py` implements
retention — by thread rather than by row, because half a conversation is worse
than none — and `docs/OPERATIONS.md` covers running it.

### Follow-ups and retrieval

Checkpointed history reaches the *generator*, but the retriever is handed a
query. "Can an account administrator delete it?" retrieves nothing useful
because the subject of the question is in the previous turn.

LangChain's `create_history_aware_retriever` solves this with an LLM call that
rewrites the question. `contextualise()` does the cheap lexical half: when a
question contains a pronoun or opens like a continuation, the previous
question's content words are appended to the **search query**. Two deliberate
limits — it never edits the question the user asked (a contextualiser that did
would change what the user is told they asked), and it runs only on the first
attempt, because once `rewrite_query` has produced a reformulation, stacking
history terms on top drifts away from both.

---

## 5. Self-RAG and CRAG, as edges

| Pattern | Paper idea | Here |
|---|---|---|
| CRAG | Grade retrieved documents; correct when they are poor | `grade_documents` → `rewrite_query` (bounded) → `web_search` |
| Self-RAG | Grade the generated answer for support; regenerate | `grade_answer` → `generate` (bounded) → `finish` |
| Both | Refuse rather than answer unsupported | `finish` composes a refusal naming what was tried |

Neither is the fine-tuned reflection-token model of the original papers; both
are the prompted/graded equivalent, which is what is actually deployable
against a hosted model.

**Relevance is a count, not a fraction.** `route_after_grading` generates when
*at least one* document graded relevant. A fraction was tried first and is
wrong in an instructive way: with `top_k=5` and one perfect document the
fraction is 0.2, below any sensible floor, so the graph rewrote a query that had
just worked, twice, and then went to the web. Precise retrieval was punished for
being precise. `relevant_fraction` is still computed — it is a good metric, a
corpus-wide drop in it is a real signal — it is just a bad gate.

**Ungrounded and off-topic are different failures.** An answer that says
things the context does not support can be fixed by generating again.
An answer that is perfectly grounded in the wrong documents cannot: the context
is the problem. So the first routes to `generate` and the second to
`web_search`. Collapsing them into one "bad answer" branch means regenerating
from the same wrong documents until the budget runs out.

**Tool calls happen before retrieval, and never instead of it.** Both tools are
bound to the model through real tool-calling (`AIMessage.tool_calls`, not
parsed prose). The offline model only ever reaches for the calculator, and the
restraint is deliberate: the corpus is free and authoritative, the web is
neither, so *leaving* the corpus is a decision the graph makes on an edge after
grading, not a consequence of which tool a model happened to pick first. A real
model may well call `web_search` early — `route_after_tools` still sends it
through retrieval, so a premature call costs one tool call and skips nothing.

The single exception is a question that is purely a sum. "What is 4500 * 0.18"
is answered by the calculator, and retrieving five documents to sit beside the
result only gives the groundedness grader five irrelevant paragraphs to judge
arithmetic against.

---

## 6. Streaming and cancellation

`GET /stream` emits server-sent events, one per graph node, then the answer,
then the completed turn. Node events rather than raw tokens because they are
what a caller can use: "retrieving", "grading documents", "rewriting the query"
is a progress indicator that says something true about a graph that may loop.

The property that matters is that hanging up stops the work. Three mechanisms,
layered:

1. `graph.astream` is a **pull-based** async generator. Nothing advances unless
   something consumes it. This is the one that does most of the work, and it is
   why the endpoint must never materialise the answer before streaming — an
   endpoint that computes first and streams second is a streaming endpoint in
   name only, and every token is paid for before the first byte leaves.
2. Starlette cancels the response task on disconnect, and the explicit
   `is_disconnected()` poll stops the loop between chunks, bounding how long
   the in-flight node can run.
3. `finally: await agen.aclose()` runs the generator's cleanup immediately
   rather than waiting for the garbage collector.

`tests/integration/test_streaming_cancellation.py` asserts the outcome, not the
mechanism: it counts executed graph nodes, disconnects, waits longer than the
rest of the run would have taken, and requires the count not to move. It also
builds a deliberately buffering endpoint and shows that it keeps running —
because a test that cannot tell the two apart is measuring nothing.

---

## 7. Observability

**Two tracing backends, config-selectable, because the choice is not a
preference.** LangSmith is the right answer inside the LangChain ecosystem when
you can send traces to a third party: it nests runs the way the graph nests and
shows retrieval results, grading decisions, tool calls and per-node token usage
with no instrumentation of ours. It is the wrong answer in an estate that runs
its own collector or cannot send prompt text off its network. So
`tracing.backend` is `langsmith | otel | none`, `configure_tracing` returns the
backend actually enabled, and `/health` reports a mismatch — a service that
believes it is tracing and is not is worse than one that knows it is not,
because the first time anyone looks for a trace is during an incident.

Metrics are chosen to answer specific questions rather than to be
comprehensive: `lcagent_node_seconds{node}` because "the agent is slow" is
never actionable and "grade_documents is slow" always is;
`lcagent_route{decision}` because it is the series that shows an agent that has
silently stopped correcting itself; `lcagent_tokens{node,kind}` because a
correction loop that ran twice should show up as cost, not only as latency.

---

## 8. Evaluation

The RAGAS quartet — faithfulness, answer relevancy, context precision, context
recall — implemented deterministically so the gate runs in CI with no key and
no spend, plus two metrics that exist because this is an *agent*:

* **routing accuracy** — did the graph take the path the question needed? This
  is gated at **1.0**, the only metric with no tolerance, because routing is
  structural and binary. That was learned the hard way: at 0.9 across 35
  examples the gate tolerates three failures, and there are exactly three
  web-route examples, so disabling the entire corrective branch scored 0.914
  and passed.
* **correction rate** — of the questions that should trigger a correction, how
  many did.

Every example runs the **whole graph**. An eval that calls the retriever and
the generator directly measures a system nobody deploys and cannot measure
routing at all. The same golden set is exported to LangSmith
(`lca eval --push-dataset`) so a hosted dataset run and the CI gate measure one
definition of correct; two sets would be two definitions.

`context_precision` is reported and gated loosely on purpose: precision trades
against recall, and a threshold high enough to be interesting would push the
graph toward retrieving less and refusing more — better on the metric, worse
for users.

---

## 9. The offline model, and what it is not

`DeterministicChatModel` is a real `BaseChatModel`: it implements
`bind_tools`, `with_structured_output` and streaming, and the graph cannot tell
the difference. Its outputs are a deterministic function of its inputs, which is
what lets the conditional edges, the loops, the cancellation and the memory be
tested at all — against a hosted model the suite would need a key, cost money
per run, and return something different every time, so in practice it would be
run once.

It is **not a language model**. It extracts and assembles sentences from the
context it is given; it cannot paraphrase, reason or summarise, and it never
invents a fact the context does not contain. `prod` refuses to start with it.

The rule it follows absolutely — never state anything not in the context — is
what makes the groundedness grader meaningful. A fixture that hallucinated
would make the grader pass on nonsense; so `tests/unit/test_grading.py` runs
every judge against deliberately corrupted answers instead.

---

## 10. Where this design stops working

* **Corpus size.** Chroma in-process with an in-memory BM25 index is right for
  tens of thousands of chunks. Beyond that, BM25 has to move to a real search
  engine and Chroma to a server; `HybridRetriever` is the seam, and nothing
  above it changes.
* **The offline embedder.** It matches character n-grams, not meaning: it finds
  "Retention pricing" from "retention charges" and not from "what does it cost
  to keep data for longer". That gap is recorded as `G02` in the golden set
  rather than papered over, and `LCA_EMBEDDINGS__PROVIDER=openai` closes it.
* **Rate limiting is in-process.** With N replicas the effective limit is N
  times the configured one. Real shared limiting belongs at the gateway.
* **The web-search fallback is one call.** No crawling, no multi-hop, no
  verification of what comes back beyond sanitisation and the groundedness
  grader. Fetched text is treated as untrusted data and fenced as such, never
  merged into the corpus context as though a trusted document had said it.
* **Single-tenant assumptions.** `thread_id` is validated and namespaced but
  there is no tenant boundary in the index; a multi-tenant deployment needs
  filtering at the retriever, not at the API.
* **The graph is fixed at compile time.** Adding a node means editing
  `graph.py` and redeploying. That is a feature — the control flow is
  reviewable — but it rules out per-request graph shapes.
