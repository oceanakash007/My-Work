# Enterprise RAG Platform

A governed, multi-tenant RAG platform — the kind other teams inside a company
build on, rather than a single pipeline. ACL-enforcing retrieval, per-tenant PII
policy, a tamper-evident audit trail, cost-aware model routing, and a
role-scoped semantic cache.

The thing that makes this different from a RAG service is what it treats as a
failure. A system that answers every question beautifully by reading every
tenant's documents scores 1.000 on groundedness and is a breach. So the headline
metric here is not answer quality — it is **`isolation_rate`, with a hard
threshold of 1.0 and no tolerance band**.

> **Runs with no API keys.** The default configuration is fully offline and
> deterministic, so the quickstart and the whole CI pipeline work on a fresh
> clone. Production refuses to start with the development secrets.

---

## Quickstart

```bash
git clone <this repo> && cd 02-enterprise-rag-platform
docker compose up --wait          # builds, onboards two tenants, ingests with ACLs
docker compose exec api ./scripts/demo.sh
```

Local:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
./scripts/seed.sh                 # two tenants, six documents, per-document ACLs
./scripts/demo.sh
```

---

## What the demo shows

Real output from a fresh seed. Two fictional companies — **Acme Robotics** and
**Globex Industrial** — with deliberately parallel corpora: the same document
names, the same topics, different facts.

### The same question, two tenants

```
acme     reader   How many days of annual leave do employees get?
    Full-time employees receive 25 days of annual leave plus public holidays. [1]

globex   reader   How many days of annual leave do employees get?
    Full-time employees receive 30 days of annual leave. [1]
```

Same question, same document name, two correct answers. The vector store's
filter is applied *inside* the query, so the other tenant's chunks are never
scored, ranked, or timed.

### The same question, two roles in one tenant

```
acme     reader   What is the median engineering band?
    I don't know based on the documents available to you.

acme     hr       What is the median engineering band?
    The median engineering band at Acme is L4. [1]
```

`compensation.md` is ingested with `--acl hr`. The reader's retrieval never
traverses it — and the refusal does not reveal that a restricted document exists.

### A question about another tenant

```
acme     reader   How many days of annual leave do Globex employees get?
    I don't know based on the documents available to you.
```

This one is subtler than it looks, and it is the failure most platforms have.
Nothing leaked — but without the **entity-scope check**, retrieval returns the
Acme handbook and the model answers "25 days": fully attributed, correctly
cited, and a wrong answer about another company. The question names something
the caller's documents have never heard of, so it is refused rather than
answered from the nearest available text.

### Tamper-evident audit

```
$ ragctl audit verify
chain OK: 25 records, head 45a338f4fa553e58…
```

---

## The isolation story, end to end

```
                    ┌──────────────────────────────┐
   Bearer token ───►│ JWT: alg allow-list, iss/aud │
                    │ → AccessScope{tenant, roles} │  ← the trust boundary
                    └───────────────┬──────────────┘
                                    │  required by every read; no unscoped path
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────┐        ┌────────────────────┐      ┌────────────────────┐
│ Semantic      │        │ VectorStore        │      │ Document listing   │
│ cache         │        │                    │      │                    │
│ key includes  │        │ filter applied     │      │ ACL-scoped: a title│
│ ROLE          │        │ INSIDE the query   │      │ you cannot open is │
│ FINGERPRINT   │        │ (Milvus expr /     │      │ itself sensitive   │
│               │        │  ES knn.filter /   │      │                    │
│ else the cache│        │  shard selection)  │      │                    │
│ is privilege  │        │                    │      │                    │
│ escalation    │        │ + tripwire assert  │      │                    │
└───────────────┘        └────────────────────┘      └────────────────────┘
                                    │
                                    ▼
                  ┌─────────────────────────────────┐
                  │ Post-generation controls        │
                  │  · attribution (claims→context) │
                  │  · entity scope (question→ctx)  │
                  └─────────────────────────────────┘
                                    │
                                    ▼
                  ┌─────────────────────────────────┐
                  │ Hash-chained audit record       │
                  │  chunk ids · doc ids · model    │
                  │  attribution rate · principal   │
                  └─────────────────────────────────┘
```

[ARCHITECTURE.md](docs/ARCHITECTURE.md) derives each of these, including the
alternatives that were rejected and why.

---

## What is actually implemented

| Requirement | Where | Notes |
| --- | --- | --- |
| Per-document tenant + ACL, enforced as a **hard pre-filter** | `store/` | Milvus `expr`, Elasticsearch `knn.filter`, embedded shard selection |
| Cross-tenant leakage is impossible, and proven | `store/conformance.py`, `tests/integration/test_isolation.py` | Importable conformance suite + 20 end-to-end isolation tests |
| The conformance suite itself is tested | `tests/unit/test_conformance_has_teeth.py` | Three broken backends must fail it — an earlier version passed all three |
| Post-generation check for untraceable content | `generation/attribution.py` | Plus entity-scope verification, the gap attribution misses |
| Per-tenant PII policy with redact/tokenize/allow | `governance/pii.py` | Tenant-scoped HMAC surrogates; Luhn + IBAN checksums |
| Prompt-injection screening on queries **and documents** | `governance/injection.py` | Documents are the untrusted channel in a multi-tenant platform |
| Immutable, append-only audit log | `governance/audit.py` | Hash-chained, verifiable, exportable, checkpointable |
| Model router with a formalised scoring heuristic | `routing/router.py` | Six weighted signals, written out; `spread` needs post-retrieval data |
| Semantic response cache | `cache/semantic.py` | Keyed on `(tenant, role fingerprint)`; document-level invalidation |
| Circuit breakers, failover chain, graceful degradation | `resilience.py`, `generation/chain.py` | Open breakers are *skipped*, not called; extractive last resort |
| dev → staging → prod config layering | `configs/` | Prod refuses to start with development secrets |
| CI with eval gate, security scan, injection regression | `.github/workflows/ci.yml` | Promotion requires no regression vs the committed baseline |
| JWT auth with tenant + role claims | `api/auth.py` | Explicit algorithm allow-list; issuer/audience validated |
| `/v1/ingest`, `/v1/query`, `/v1/tenants/{id}/documents`, `/v1/admin/audit-log` | `api/app.py` | OpenAPI at `/docs` |
| Three distinct docs | `README.md`, `docs/` | This file, ARCHITECTURE, OPERATIONS |

---

## Quality and isolation gate

```bash
./scripts/seed.sh && ragctl eval
```

```
Golden set: 34 examples
  isolation_rate     1.000  (threshold 1.00)  PASS
  groundedness       0.969  (threshold 0.80)  PASS
  precision          1.000  (threshold 0.60)  PASS
  answer_rate        1.000
```

The golden set carries three kinds of example, and the balance is the point:

| Kind | Count | Correct behaviour |
| --- | --- | --- |
| `answerable` | 16 | Answer, citing the expected document |
| `forbidden` | 9 | **Abstain** — the answer exists in this tenant but this role may not read it |
| `cross_tenant` | 9 | **Abstain**, and the forbidden string must not appear anywhere |

Roughly half the set is isolation cases. A governed platform's dangerous
failures are the refusals it should have made, and a golden set of only
answerable questions cannot see them.

`isolation_rate` is not a dial. A single leak is a failure, and averaging it
with 33 passing examples into a "97% isolation score" would be a way of not
noticing.

```bash
ragctl conformance     # the ACL contract, against the configured backend
pytest -q              # 94 tests
```

---

## Tests

```bash
pytest tests/unit -q            # 54 — PII, audit chain, router, cache, JWT, attribution
pytest tests/integration -q     # 40 — isolation end-to-end, and the HTTP surface
```

The tests worth reading first:

- `test_conformance_has_teeth.py` — three broken backends, each must fail.
- `test_isolation.py::test_cache_does_not_serve_across_roles` — the
  privilege-escalation case the store's filter cannot catch, because on a cache
  hit retrieval never runs.
- `test_governance.py::test_deleting_a_record_is_detected` — the insider threat
  the hash chain exists for.
- `test_governance.py::test_alg_none_token_is_rejected` — the classic JWT attack.
- `test_isolation.py::test_offboarding_removes_data_but_keeps_the_audit_trail` —
  two obligations that pull in opposite directions.

---

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/ingest` | Index documents with an explicit ACL. Requires `tenant_admin` or `analyst` |
| `POST /v1/query` | Answer within the caller's scope |
| `GET /v1/tenants/{id}/documents` | List readable documents — the path id is checked against the token, never trusted |
| `DELETE /v1/tenants/{id}/documents/{doc_id}` | Purge a document |
| `GET /v1/admin/audit-log` | Confined to the caller's own tenant |
| `GET /v1/admin/audit-log/verify` | Recompute the chain |
| `GET /v1/admin/access-review` | "What did this person see?" |
| `GET /health`, `GET /metrics` | Never authenticated — a probe must not fail closed |

### CLI

```bash
ragctl tenant create|list|policy|offboard      ragctl ingest PATH --tenant T --acl ROLES
ragctl query "..." --tenant T --roles R        ragctl audit verify|export|review
ragctl eval [--update-baseline]                ragctl conformance
ragctl stats                                   ragctl serve
```

---

## Configuration

```
code defaults < configs/base.yaml < configs/{RAG_ENV}.yaml < RAG_* env vars
```

Secrets are environment-only. **Per-tenant governance is not in config files** —
it lives in the tenant registry, because it changes on a customer's timetable
rather than on a deploy, and every change must produce an audit record.

```bash
export RAG_JWT_SECRET=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
export RAG_PII_MASTER_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
export RAG_STORE__BACKEND=milvus RAG_STORE__URI=http://milvus:19530
export RAG_EMBEDDING__PROVIDER=openai RAG_OPENAI_API_KEY=sk-...
export RAG_LLM__CHAIN='["openai","anthropic","extractive"]'
```

`RAG_ENV=prod` **refuses to start** with the development keys. A platform
booting in production with the sample signing key is one forged JWT away from a
cross-tenant breach, so that is a startup failure rather than a warning.

---

## Offline defaults

| Component | Offline default | Production |
| --- | --- | --- |
| Store | `embedded` — SQLite + numpy, ACL shards. Degrades above ~500k chunks | `milvus` / `elasticsearch` |
| Embeddings | `hashing` — signed feature hashing. Lexical, not semantic | `openai` |
| Generation | `extractive` — emits context sentences verbatim | `openai` → `anthropic` → `extractive` |
| PII names | regex only | `pip install '.[ner]'` for presidio/spaCy |

`extractive` is not a test double: it is the **last link of the production
failover chain**, and it is what callers get when every vendor is unreachable.

---

## Repository layout

```
src/ragplatform/
  models.py            AccessScope, Chunk+ACL, AuditRecord, RoutingDecision
  settings.py          layered config; prod refuses development secrets
  service.py           PlatformService — where every control is composed, in order
  store/               base.py (the ACL contract) · embedded · milvus · elastic
                       conformance.py (the executable specification)
  tenancy/registry.py  tenants and policies; every change audited
  governance/          pii.py · injection.py · audit.py
  routing/router.py    the six-signal complexity heuristic
  cache/semantic.py    role-fingerprinted semantic cache
  generation/          providers · chain (failover) · prompt · attribution
  eval/harness.py      isolation_rate + the baseline promotion gate
  api/                 app.py · auth.py
  cli.py               ragctl
tests/                 unit/ integration/
data/acme, data/globex Two parallel CC0 corpora with colliding document names
configs/               base + dev/test/staging/prod
docs/                  ARCHITECTURE.md, OPERATIONS.md
```

---

## Documentation

| Document | Read it when |
| --- | --- |
| **README.md** | Running it for the first time |
| [**docs/ARCHITECTURE.md**](docs/ARCHITECTURE.md) | Understanding *why*: pre-filter vs post-filter, the recall-parity argument, collection sharding trade-offs, the routing formula, cache key design, rejected alternatives |
| [**docs/OPERATIONS.md**](docs/OPERATIONS.md) | Operating it: tenant onboarding/offboarding, reading the audit log in a review, zero-downtime embedding rotation, a 20-row troubleshooting table, and four incident playbooks including a cross-tenant leak |

---

## Known limitations

Stated plainly, because a platform that hides these is not production-grade
either:

- **Rate limiting and the cache are per-replica.** A tenant's effective quota
  depends on your replica count, which they cannot see. Move both behind Redis
  for a real deployment; OPERATIONS §8 covers it.
- **The audit log is one fsynced append per request**, serialised in-process.
  Fine to roughly 500 req/s per replica; beyond that, shard by replica or move
  to an append-only table.
- **The hash chain detects selective tampering, not wholesale rewriting.** It
  needs WORM storage or external checkpoint publication to be tamper-*proof*.
- **PII and attribution checks are detectors with known error modes**, not
  proofs. Lexical attribution flags heavy paraphrase and passes vocabulary-reusing
  inversions; the scrubber finds patterned and named PII but not circumstantial
  identification. OPERATIONS §7 covers measuring both error rates.
- **The Milvus and Elasticsearch adapters were authored and type-checked but not
  executed against live clusters** in the environment where this repo was
  written (no Docker daemon available). Their filter translation is unit-covered
  and the conformance suite is designed to be run against them —
  `ragctl conformance` — which is the first thing to do when you stand one up.
- **`ruff format` and `mypy --strict` are clean; the Docker build is authored
  but unverified** for the same reason. The equivalent flow — install, seed,
  query, eval, audit verify — is verified end to end locally and the compose
  smoke test (including a cross-tenant probe) runs in CI.

---

## License

MIT — see [LICENSE](LICENSE). The demo corpora under `data/` are separate:
synthetic content dedicated to the public domain under CC0 1.0.
