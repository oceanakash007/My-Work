# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-09-12

### Added

- Ingestion for `.txt`, `.md` and `.pdf` with page- and line-accurate chunk
  spans, plus PDF text normalisation that repairs hyphenated line breaks and
  hard-wrapped paragraphs.
- Three from-scratch chunking strategies: fixed sliding window, recursive
  structure-aware splitting, and semantic splitting by embedding-distance
  breakpoints.
- Pluggable embedding providers: a deterministic offline hashing embedder
  (default), OpenAI, and sentence-transformers.
- Persistent vector index on FAISS HNSW, with an exact flat index below a
  configurable corpus size where the ANN index would be both slower and lossy.
- BM25 over a hand-rolled inverted index, with per-term score explanation.
- Reciprocal Rank Fusion, Maximal Marginal Relevance and cross-encoder
  reranking, each implemented from first principles with derivations.
- Generation with citation markers, citation validation, a context-token
  budget, "lost in the middle" edge ordering, and token streaming.
- Evaluation harness with four from-scratch metrics, an LLM-as-judge
  alternative, a RAGAS cross-check, and a 47-example golden set.
- FastAPI service (`/ingest`, `/query` with SSE, `/explain`, `/health`,
  `/metrics`) and a Typer CLI sharing one code path.
- Structured JSON logging with request-id propagation, OpenTelemetry spans per
  pipeline stage, and Prometheus metrics.
- Retries with exponential backoff and jitter, circuit breakers, prompt
  injection screening for both queries and indexed documents, PII redaction
  with a Luhn check, sliding-window rate limiting, and bearer auth.
- Index manifest that refuses to serve vectors built by a different embedding
  model or chunking configuration.

### Notes

The default configuration is fully offline and deterministic so the quickstart
and CI need no API keys. It is explicitly not a production retrieval
configuration: see the "Offline defaults" section of the README.
