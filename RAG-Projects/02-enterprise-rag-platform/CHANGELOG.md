# Changelog

Format per [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning per [SemVer](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-09-13

### Added

- `AccessScope` as the single representation of "who is asking", required by
  every retrieval path; there is no unscoped read.
- `VectorStore` contract that makes the ACL **pre-filter** part of the
  interface, with Milvus, Elasticsearch and embedded backends.
- `run_conformance`: an importable ACL conformance suite every backend must
  pass, including recall-parity checks that detect a post-filter.
- Per-tenant PII governance with redact / tokenize / allow actions, stable
  tenant-scoped surrogates, and Luhn/IBAN checksum validation.
- Tamper-evident hash-chained audit log with verification, access review
  ("what did this person see"), per-tenant export and external checkpointing.
- Cost/latency model router with a documented six-signal scoring function and a
  moderate-band escalation path.
- Semantic response cache keyed on (tenant, role fingerprint) with
  document-level invalidation.
- Post-generation attribution checking and entity-scope verification.
- LLM failover chain with breaker-aware skipping and extractive last resort.
- JWT authentication with an explicit algorithm allow-list, issuer/audience
  validation and role degradation.
- Evaluation harness with `answerable` / `forbidden` / `cross_tenant` examples,
  an `isolation_rate` metric with a hard 1.0 threshold, and a prod promotion
  gate that compares against a committed baseline.

### Security notes

- `prod` refuses to start with the development signing or PII keys.
- Unknown tenants return 403, not 404, so tenant ids cannot be enumerated.
- The audit log is append-only; retention is implemented by rotation, never by
  deleting records from a hash chain.
