# A worked session, captured from a real run

Produced offline by `scripts/demo.sh` against the committed corpus: no API key,
no network, no spend. Every line below is reproducible with `lca demo --env test`.

## The installed versions

```
langchain                   1.4.2
langchain-core              1.6.5
langchain-classic           1.0.8
langchain-community         0.4.2
langchain-text-splitters    1.1.2
langgraph                   1.2.12
langgraph-checkpoint        4.2.0
langchain-chroma            1.1.0
chromadb                    1.5.9
```

## Every path through the graph

```
───────────────────────────────── 1. what was indexed ──────────────────────────────────
  7 documents, 35 chunks
  retriever: hybrid (dense + BM25) → rerank, top 5
────────────────────────────────── 2. a direct answer ──────────────────────────────────
  Q: What does retention cost per GB per month beyond the included days?
  A: [pricing > Retention pricing] Retention beyond the included 15 days is billed at 
**$0.03 per GB per month**, charged on the compressed stored size. [pricing > Retention 
pricing] Archived tiers held in
  path: call_tools:none → retrieve → grade_documents → generate → grade_answer → 
finish:answered
  outcome: answered, tools: none

───────────────────── 3. a tool call, skipping retrieval entirely ──────────────────────
  Q: What is 4500 * 0.18?
  A: 4500 * 0.18 = 810
  path: call_tools:calculator → generate → grade_answer → finish:answered
  outcome: answered, tools: ['calculator']

─────── 4. a question the documentation does not answer → the corrective branch ────────
  Q: How do I deploy collectors on Kubernetes with a DaemonSet?
  A: [web] [web: https://example.org/guidance/k8s-collectors] Deploying telemetry 
collectors on Kubernetes. [web] Collectors are usually deployed as a DaemonSet so that 
one agent per node tails container l
  path: call_tools:none → retrieve → grade_documents → rewrite_query → retrieve → 
grade_documents → rewrite_query → retrieve → grade_documents → web_search → generate → 
grade_answer → finish:web_assisted
  outcome: web_assisted, tools: ['web_search']

──────────────── 5. a question nothing answers → refusal, not invention ────────────────
  Q: What is the current market price of Bitcoin in US dollars?
  A: I could not find support for an answer to that in the indexed documentation. I 
reformulated the query 2 time(s), and searched outside the documentation. Rather than 
answer from something I cannot cite
  path: call_tools:none → retrieve → grade_documents → rewrite_query → retrieve → 
grade_documents → rewrite_query → retrieve → grade_documents → web_search:empty → 
generate → grade_answer → finish:refused
  outcome: refused, tools: ['web_search']

───────────────────────── 6. memory across turns on one thread ─────────────────────────
  Q1: What is the maximum query scan size?
  A1: [runbook-query > Triage] Read the query plan first. `EXPLAIN` on a Meridian query 
reports the estimated scan size from partition statistics;
  Q2: What is the time limit for the same thing?   (names neither queries nor limits)
  A2: [limits > Query limits] Queries that exceed either limit are cancelled and return 
a partial-result warning rather than an error, which means
  the thread now holds 4 messages
──────────────────────── 7. the graph that produced all of that ────────────────────────
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	call_tools(call_tools)
	retrieve(retrieve)
	grade_documents(grade_documents)
	rewrite_query(rewrite_query)
	web_search(web_search)
	generate(generate)
	grade_answer(grade_answer)
	finish(finish)
	__end__([<p>__end__</p>]):::last
	__start__ --> call_tools;
	call_tools -.-> generate;
	call_tools -.-> retrieve;
	generate --> grade_answer;
	grade_answer -.-> finish;
	grade_answer -.-> generate;
	grade_answer -.-> web_search;
	grade_documents -.-> generate;
	grade_documents -.-> rewrite_query;
	grade_documents -.-> web_search;
	retrieve --> grade_documents;
	rewrite_query --> retrieve;
	web_search --> generate;
	finish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

───────────────────────────────── 8. the quality gate ──────────────────────────────────
  faithfulness 1.000, routing 1.000, answer accuracy 1.000
  GATE PASSED
```
