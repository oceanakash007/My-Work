# RAG & LLM Engineering Projects

Retrieval-augmented generation and LLM-platform engineering: from a framework-free RAG system to GraphRAG, agentic and live RAG, multimodal and document intelligence, a LangGraph agent, a feature store, a model gateway and a labelling pipeline. Each is a packaged Python project with tests, CI config, Docker setup and evaluation.

**13 projects.** Every project folder has its own README with setup and usage.

**Run any project:** `cd NN-project && cp .env.example .env && pip install -e ".[dev]" && pytest`. See each README for the API and the evaluation commands.

| # | Project | What it does |
|---|---|---|
| 01 | [RAG From Scratch](01-rag-from-scratch/) | A production-grade Retrieval-Augmented Generation system in Python, built without orchestration frameworks — no LangChain, no LlamaIndex, no Haystack. |
| 02 | [Enterprise RAG Platform](02-enterprise-rag-platform/) | A governed, multi-tenant RAG platform — the kind other teams inside a company build on, rather than a single pipeline. |
| 03 | [kgrag — GraphRAG with local and global retrieval](03-graphrag/) | Retrieval-augmented generation grounded in a knowledge graph built from an unstructured document corpus, with two genuinely different retrieval modes: |
| 04 | [docrag — multi-document RAG at scale](04-multidoc-rag/) | A retrieval system for corpora where the documents look alike: five hundred vendor contracts on one template, a shelf of policies that all cite the same regulation, quarterly reports that differ by four numbers. |
| 05 | [agentrag — Agentic RAG that knows when to look, when to look again, and when to stop](05-agentic-rag/) | An agent that decides whether to retrieve, grades what it retrieved, corrects itself when the retrieval is poor, calls tools when the question needs arithmetic or structured data, and cannot run forever. |
| 06 | [liverag — RAG over data that is still changing](06-live-rag/) | A retrieval system whose corpus is never finished. |
| 07 | [researchagent](07-research-agent/) | An autonomous research agent that plans an investigation, reads full sources across three kinds of provider, works out where those sources agree, disagree and say nothing, and writes a report in which every sentence resolves to a source… |
| 08 | [multirag — retrieval over documents that are not only text](08-multimodal-rag/) | Most RAG systems read a PDF by flattening it to a string. |
| 09 | [lcagent — a production RAG agent on LangChain and LangGraph](09-langchain-agent/) | Most LangChain RAG examples wire a retriever to a model and stop. |
| 10 | [docint — document intelligence for legal, financial and compliance work](10-document-analysis/) | Most PDF-RAG systems flatten a document to text and cite the page it came from. |
| 11 | [fstore — a feature store whose claim is that a training set cannot contain what was not knowable](11-feature-store/) | Most feature stores join features to labels on event time: take the latest row whose event_time is at or before the label's timestamp. |
| 12 | [mgate — a model gateway whose canary decisions are honest about evidence](12-model-gateway/) | Routing traffic between model versions is easy. |
| 13 | [labelq — an annotation pipeline whose agreement numbers mean something](13-labelling-pipeline/) | Almost every annotation tool reports this number, and almost every dataset card quotes it: |

See [TOPICS.md](TOPICS.md) for the one-line topic list.
