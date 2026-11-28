# Architecture

Why this platform is shaped the way it is. For how to run it see
[README.md](../README.md); for how to operate it see [OPERATIONS.md](OPERATIONS.md).

---

## Contents

1. [The thesis](#1-the-thesis)
2. [Request lifecycle](#2-request-lifecycle)
3. [Access control: pre-filter, not post-filter](#3-access-control-pre-filter-not-post-filter)
4. [The conformance suite, and testing the test](#4-the-conformance-suite-and-testing-the-test)
5. [Collection layout and sharding trade-offs](#5-collection-layout-and-sharding-trade-offs)
6. [PII governance](#6-pii-governance)
7. [The audit chain](#7-the-audit-chain)
8. [The model router, formalised](#8-the-model-router-formalised)
9. [The semantic cache and its invalidation](#9-the-semantic-cache-and-its-invalidation)
10. [Three post-generation controls](#10-three-post-generation-controls)
11. [Failover and degradation](#11-failover-and-degradation)
12. [Environment promotion](#12-environment-promotion)
13. [Rejected alternatives](#13-rejected-alternatives)
14. [References](#14-references)

---

## 1. The thesis

A single-tenant RAG service is a retrieval problem. A multi-tenant governed
*platform* is an access-control problem that happens to involve retrieval, and
the failures that matter most look nothing like bad answers.

**The dangerous failures are invisible to quality metrics.** A system that
answers every question beautifully by reading every tenant's documents scores
1.000 on groundedness and is a breach. A system that quietly returns fewer
results to users with narrow permissions scores nothing unusual at all and has
silently degraded service for exactly the people whose access you were most
careful about. Neither shows up in faithfulness, relevance, or latency.

So the three things this repo is actually about:

1. **Access control is a property of the retrieval interface, not of application
   code.** `VectorStore.search()` requires an `AccessScope`; there is no
   overload without one, and every backend applies the filter inside its own
   query.
2. **Every control is measured, and the measurement is the deliverable.** The
   eval has an `isolation_rate` with a hard 1.0 threshold; the audit log answers
   "what did this person see"; the attribution check produces a number per
   answer. "We're careful about this" is not an artefact a compliance review can
   accept.
3. **The test suite is itself tested.** `run_conformance` is run against three
   deliberately broken backends and must fail on all three — because an earlier
   version of it passed all three, which is worse than having no suite.

---

## 2. Request lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller
    participant A as FastAPI
    participant J as JWT auth
    participant G as Governance
    participant K as Semantic cache
    participant S as VectorStore
    participant R as Router
    participant L as Provider chain
    participant V as Post-gen controls
    participant D as Audit log

    C->>A: POST /v1/query + Bearer token
    A->>J: decode (alg allow-list, iss, aud, exp)
    J-->>A: AccessScope{tenant_id, principal, roles}
    A->>A: tenant active? rate limit (tenant+principal)
    A->>D: QUERY_RECEIVED

    A->>G: screen_query()
    alt injection detected
        G->>D: QUERY_BLOCKED
        G-->>C: 400
    end

    A->>A: embed(query) once
    A->>K: get(bucket = tenant + ROLE FINGERPRINT)
    alt cache hit
        K->>D: CACHE_SERVED
        K-->>C: answer (retrieval never runs)
    end

    A->>S: search(vector, scope)
    S->>S: filter applied INSIDE the query
    S-->>A: authorised chunks only
    A->>A: tripwire: re-assert authorisation

    A->>V: unknown_entities(question, chunks)
    alt question names something absent from the context
        V->>D: ACCESS_DENIED (entity_scope_mismatch)
        V-->>C: refusal
    end

    A->>R: route(query, chunks)  %% spread needs the chunks
    R-->>A: tier + model + estimated saving
    A->>L: complete(prompt, preferred_model)
    L->>L: skip open breakers, fail over, extractive last
    L-->>A: text + usage + degraded[]

    A->>V: check_attribution(text, chunks)
    alt cheap tier, moderate band, flagged
        A->>L: retry on the capable model
    end

    A->>D: QUERY_ANSWERED (chunk ids, doc ids, attribution, model)
    A->>K: put(...) unless abstained or degraded
    A-->>C: answer + citations + diagnostics + attribution
```

Three orderings are load-bearing:

**The cache is consulted before retrieval, and its key includes a role
fingerprint.** Skipping retrieval is the point of a cache; doing it safely
requires the key to encode authorisation, because on a hit the store's ACL
filter never runs. Without the role in the key, the cache is a
privilege-escalation channel that no amount of pre-filtering closes.

**Routing runs after retrieval.** The strongest complexity signal — how many
distinct documents the evidence spans — does not exist until retrieval has run.
Retrieval had to happen anyway, so routing is free.

**The audit record is written before the answer is returned and before it is
cached.** An answer that reached a user without an audit record is the one thing
a compliance review cannot survive.

---

## 3. Access control: pre-filter, not post-filter

There are two places to enforce "this caller may not see that chunk", and only
one of them is a control.

### Post-filter (common, wrong)

Retrieve top-k, then drop unauthorised results in application code. Three
independent defects:

**It leaks through the next code path.** Filtering in the query handler does
nothing for the document lister, the cache, the debug endpoint, or the feature
someone adds next quarter. There is always a new code path.

**It silently destroys recall.** Unauthorised documents consume slots in the
top-k, so the authorised documents beneath them are never returned. A user with
narrow permissions does not get *fewer* results — they get *worse answers*, and
nothing anywhere reports it. This is the failure mode that no security test
detects, because nothing leaked.

**It is a timing and cardinality oracle.** Latency and result counts vary with
the existence of documents the caller cannot see.

### Pre-filter (this platform)

`tenant_id` and `acl` are pushed into the store's own filter expression, so the
ANN search only traverses authorised vectors:

| Backend | Mechanism |
| --- | --- |
| Milvus | `expr` argument to `search()`, evaluated during traversal; `tenant_id` is also the partition key, with `INVERTED` scalar indexes on every filter field |
| Elasticsearch | `knn.filter` — **inside** the kNN clause, not a surrounding `bool.filter`, which would post-filter |
| Embedded | Chunks partitioned into shards keyed `(tenant_id, frozenset(acl))`; only authorised shards are ever multiplied |

The interface enforces this. `SearchFilter` deliberately separates two
predicates:

- **`authorises(chunk)`** — tenant and ACL. A backend must satisfy this
  *structurally*, by choosing which vectors are eligible to be scored.
- **`narrows(chunk)`** — `doc_ids`, `classification`. Query refinement, not a
  security boundary; applying it after scoring is merely suboptimal.

That split is not cosmetic. An earlier version of the embedded store applied the
combined `matches()` predicate after scoring, which silently *rescued* a broken
shard selection — and made the conformance suite pass on a backend with no
filtering at all.

### The tripwire

`VectorStore.search()` re-checks every returned chunk against the scope in
application code and raises `AclViolationError` if one fails. This is deliberate
redundancy: the pre-filter is the control, the assertion is the tripwire that
turns a backend bug from a data breach into a loud, logged, testable failure.
`rag_acl_violations_total` is a page-immediately metric and must be zero.

### Tenant isolation is absolute

`AccessScope.may_read` checks the tenant **first**, and no role crosses it —
including `PLATFORM_ADMIN`. Platform administration is an operational role, not
a data-access role; a support engineer who can read every customer's documents
is precisely what regulators ask about. A cross-tenant read is a different
operation with a different audit trail, not a permission flag.

---

## 4. The conformance suite, and testing the test

`ragplatform.store.conformance.run_conformance` is importable production code,
not a test file, so "a backend must pass this before it holds multi-tenant data"
is an enforceable rule rather than a wiki paragraph.

The fixture contains two deliberate traps:

**The collision trap.** `acme:secret` and `globex:secret` occupy the *same point*
in the vector space and share a `doc_id`. A backend that fails to isolate returns
the wrong tenant's chunk with an identical score. A fixture whose tenants occupy
different regions would pass with no filtering at all.

**The recall trap.** For the probe `unit(0)`, the HR-only chunk is an *exact*
match (cosine 1.0) while the reader-visible chunk is a near match (≈0.954). A
reader asking for top-1 must receive the reader chunk. A post-filter retrieves
the HR chunk, discards it, and returns nothing.

The central check is **recall parity**: for every (scope, probe, k), the
backend's ranking must equal the brute-force ranking over that scope's
authorised chunks. A post-filter cannot satisfy this, and nothing else detects
it.

### The meta-test

`tests/unit/test_conformance_has_teeth.py` runs the suite against three broken
backends and asserts each one *fails*:

| Broken backend | Models | Caught by |
| --- | --- | --- |
| `NoFilterStore` | a "search everything" fast path | tenant + role leak assertions (180 failures) |
| `TenantOnlyStore` | tenant isolation built, document ACLs deferred — the most common half-finished version | role leak assertions (167 failures) |
| `PostFilterStore` | the textbook implementation | **only** recall parity (28 failures) |

An earlier version of the suite passed all three.

---

## 5. Collection layout and sharding trade-offs

### One collection partitioned by tenant (chosen)

Milvus routes and prunes by partition key, so a scoped search never touches
another tenant's segments. Tenant count is unbounded, memory behaves well with
many small tenants, and one index serves everyone.

Cost: a noisy tenant's writes share compaction with everyone else's, and
"delete this tenant" is a `delete_by_query` rather than a drop.

### Collection per tenant (rejected)

Stronger physical isolation and a trivial offboarding story — drop the
collection. Rejected on two grounds: Milvus has a practical ceiling on
collection count (low thousands), and each collection carries fixed memory and
segment overhead, so a platform with 5,000 small tenants spends most of its RAM
on empty structures.

**When to revisit:** a small number of large, regulated tenants who contractually
require physical separation. The `VectorStore` interface makes this a backend
choice rather than a rewrite — a `MilvusPerTenantStore` implementing the same
contract, verified by the same conformance suite.

### Embedded backend

Shards keyed `(tenant_id, acl)`. Honest limits: `health()` reports degraded above
~500k chunks, because the whole index is memory-resident and shard rebuilds are
O(corpus). It is a real deployment target for small single-node installations and
the always-available backend for CI.

---

## 6. PII governance

Scrubbing runs at **ingest**, before chunking and embedding. Once a value is in
a vector it is in the index, and "delete the PII" becomes "re-embed the corpus".

### Three actions, and why `tokenize` exists

| Action | Behaviour | When |
| --- | --- | --- |
| `redact` | Replace with a type marker. Irreversible | The value must not exist |
| `tokenize` | Replace with `HMAC(tenant_key, kind‖value)` | The value must not exist **but cross-references must survive** |
| `allow` | Leave in place, still counted and audited | Tenant policy permits it |

`tokenize` is the option most enterprise corpora need and most implementations
omit. Redaction destroys a document's internal consistency: two mentions of the
same person become indistinguishable, so "what did this person approve?" stops
working. A stable surrogate keeps the join and removes the value.

The surrogate is **tenant-scoped** — the key is derived per tenant, so the same
email address in two tenants yields two different surrogates and the vault
cannot be used to correlate individuals across customers.

### Detection

Regex for structured identifiers, with checksums where the pattern is otherwise
too broad: Luhn for cards, ISO 13616 mod-97 for IBANs. Without those, the card
pattern fires on order ids and ISBNs, and a scrubber that produces mostly false
positives is a scrubber operators switch off.

Names are unstructured, so `presidio`/spaCy is wired in as an optional extra for
`person` and `location`. Regex is the default because it is deterministic and
auditable.

**Honest scope:** this finds patterned and named PII. It does not find someone
identified by circumstance ("the engineer on call the night of the outage"). No
automated scrubber does.

---

## 7. The audit chain

Each record stores `prev_hash` and its own `entry_hash`, computed over its
content *and* `prev_hash`. Altering or removing any historical record
invalidates every hash after it, and `verify_chain()` names the exact sequence
number where the break starts.

**What this is:** detection of *selective* tampering — quietly deleting the one
record showing an unauthorised access. That is the realistic insider threat and
the thing reviewers probe.

**What it is not:** protection against someone with write access rewriting the
whole file with a recomputed chain. For that you need the chain plus one of:
object-lock/WORM storage, an append-only database role, or periodic publication
of the head hash somewhere the operator cannot rewrite. `checkpoint()` exists for
the last of those.

**Storage is JSON Lines, deliberately not SQLite.** An append-only text file can
be made genuinely immutable by the filesystem or object store: `chattr +a`, S3
Object Lock and append-only log shippers all work on it directly.

**`prune()` reports but never deletes.** Deleting from a hash chain breaks it,
and a broken chain is indistinguishable from tampering. Retention is implemented
by rotating to a new file with a fresh genesis and archiving the old one.

---

## 8. The model router, formalised

```
score = 0.22·length        query length vs a 40-token reference
      + 0.26·multi_hop     comparison / aggregation / causal / relational markers
      + 0.16·context       chunks retrieval returned
      + 0.14·spread        distinct DOCUMENTS those chunks span
      + 0.12·enumeration   "list", "all", "every"
      + 0.10·ambiguity     pronouns and underspecified references

score < 0.30          -> SIMPLE    -> cheap model
0.30 ≤ score < 0.58   -> MODERATE  -> cheap model, capable on retry
score ≥ 0.58          -> COMPLEX   -> capable model
```

**`spread` is the strongest predictor and only exists after retrieval.** A
question whose evidence sits in one document is almost always extractive however
it is phrased; one whose evidence is scattered across five requires synthesis
even if it is six words long. Routing before retrieval discards this.

**Markers, not an LLM classifier.** An LLM call to decide which LLM to call is
defensible only when the saving exceeds the classifier's own cost, which at
these price ratios it usually does not. Markers are free, deterministic and
auditable, and the MODERATE band's retry catches them when they are wrong.

**The retry is the safety net, and it is narrow.** Escalation happens only from
the cheap tier, only outside the SIMPLE band, and only when the answer abstained
or failed attribution. Retrying a genuinely simple question that legitimately
had no answer would double the cost of every out-of-scope query — the common way
this pattern goes wrong.

Escape hatches: `force_tier` per request (recorded as `overridden`), and
`allow_model_routing: false` per tenant, which is what a regulated tenant asks
for.

---

## 9. The semantic cache and its invalidation

The key is the design decision.

```
bucket  = (tenant_id, role_fingerprint)
within  = nearest cached query embedding above similarity_threshold
entry   also records chunk_set_hash and doc_ids, which drive invalidation
```

**Tenant is a namespace, not a checked field.** Entries live in per-tenant
buckets; a lookup cannot see another tenant's bucket at all.

**The role fingerprint is the privilege boundary.** Two users in the same tenant
asking the same question may be authorised for different documents. Without the
role in the key, an HR user's answer served to a reader is an ACL bypass that no
pre-filtering prevents, because retrieval never ran.

**The fingerprint is an exact set, not a subset test.** A reader's cached answer
is not reusable for a reader+legal user even though their permissions are a
superset, because the more privileged user should have received more evidence.
Reusing it silently under-answers them — a quieter bug than a leak, and harder
to notice.

**`similarity_threshold` is 0.94, high on purpose.** The hazard is not an
attack; it is a paraphrase close in embedding space and opposite in intent.
"Can I terminate early?" and "can they terminate early?" sit around 0.90 in most
embedding spaces and have different answers.

**Invalidation is document-level, with TTL as a backstop.** TTL alone is wrong
for a changing corpus: a policy is updated and the cache keeps answering from
the old one. Each entry records its evidence, so `invalidate_document` drops
everything that cited it. Policy changes invalidate the whole tenant, because
policy affects PII handling and context budget, which affect the answer.

**Abstentions and degraded answers are never cached.** Caching an abstention
freezes a temporary corpus gap into a 15-minute wrong answer. Caching a degraded
answer outlives the outage that produced it.

---

## 10. Three post-generation controls

The ACL pre-filter guarantees the model never *saw* an unauthorised chunk. It
guarantees nothing about what the model *says*.

### Attribution

What fraction of the answer's claims is traceable to the supplied context.
Catches pretraining leakage (answering from general knowledge of commercial
contracts when the retrieved chunk was unrelated) and over-synthesis (asserting
C from chunks stating A and B).

Two rules: **digit-bearing terms are mandatory** — a figure, date or reference
in a claim must appear in the context or the claim scores zero, because "the cap
is 9,000,000 USD" against a context saying 250,000 shares most of its terms and
is the most consequential error a contract-reading system can make — and
everything else is proportional, so a faithful paraphrase passes.

Claims are scored against the best *single* chunk, not the concatenation: a
claim assembled from fragments across five unrelated chunks is exactly the
synthesis-that-is-invention this exists to catch.

### Entity-scope verification

The gap attribution does not cover. Asked "how many days of leave do **Globex**
employees get?", an Acme user's retrieval returns the Acme handbook and the
model answers "25 days" — fully attributed, correctly cited, and a wrong answer
about another company. Nothing leaked and the user has been misinformed.

So proper nouns in the question are checked against the retrieved context, and a
question naming something the caller's documents have never heard of is refused
rather than answered from the nearest available text. Derived from the
**context**, not the corpus: checking against the tenant's whole corpus would
reveal through abstention behaviour that a term exists somewhere the caller
cannot read.

Mid-sentence capitalisation is a cheap, high-precision signal for "the asker
named a specific thing" — company names, places, contract references — which is
exactly the class where answering from the wrong source is harmful.

### Both are detectors with known error modes

Lexical attribution will flag a heavily reworded but faithful claim, and will
pass a claim that reuses the context's vocabulary while inverting its meaning.
The entity check will refuse a question that names a real entity the corpus
describes under a different name. These are measurable error rates, not proofs;
OPERATIONS.md covers measuring them on your own traffic.

---

## 11. Failover and degradation

Providers are tried in configured order. A provider whose breaker is open is
**skipped without being called**, so a dead vendor costs zero latency rather than
`max_attempts` timeouts per request.

The last link is `extractive`, which needs no network. When every vendor is
unreachable the platform returns retrieved passages verbatim, marked degraded,
instead of returning nothing. That ordering encodes a judgement: for an internal
knowledge platform a worse answer citing real documents beats an error page —
**provided the degradation is visible**. It is visible in `diagnostics.degraded`,
in `rag_degraded_responses_total`, and in the audit record, and degraded answers
are never cached.

**Failover happens on connection failures only.** Not after tokens have started
arriving (duplicate output, double cost), and not on a 4xx — a malformed request
or revoked key fails identically on the next provider, and the fast loud failure
is the useful one.

---

## 12. Environment promotion

```
PR → lint + mypy → unit + integration → ISOLATION → quality gate → security → docker
                                             ↑
                              never made optional, no tolerance band
```

Promotion requires absolute thresholds **and** no regression against the
committed `eval_baseline.json`. Absolute thresholds catch a system that is bad;
baseline comparison catches a change that made a good system worse — the far
more common case, and one that thresholds set months ago happily allow.

`max_regression` is 0.02 in staging and 0.01 in prod: small but non-zero,
because a strict equality gate fails on judge noise and a gate that fails for no
reason is one teams learn to bypass. **Isolation is exempt** — it may not
regress by any amount.

Prod additionally **refuses to start** with the development JWT or PII keys. A
platform booting in production with the sample signing key is one forged token
away from a cross-tenant breach; that has to be a startup failure, not a warning.

---

## 13. Rejected alternatives

| Choice | Rejected | Why |
| --- | --- | --- |
| ACL pre-filter in the store | Post-filter in the application | Leaks through new code paths, silently destroys recall, timing oracle (§3) |
| `authorises` / `narrows` split | One `matches()` predicate | A combined post-filter rescued a broken shard selection and made the suite pass on an unfiltered backend |
| Conformance suite as importable code | A document describing the requirement | A callable function is enforceable; a wiki page is not |
| One collection, tenant partition key | Collection per tenant | Collection-count ceiling, poor memory behaviour with many small tenants (§5) |
| Role fingerprint in the cache key | Tenant only | Same-tenant cross-role privilege escalation, invisible to the store's filter |
| Exact role-set fingerprint | Subset matching | A superset user should receive more evidence; reuse under-answers them |
| Hash-chained JSONL audit | SQLite audit table | A text file can be made immutable by the filesystem or object store |
| `prune()` reports only | Delete expired records | Deleting from a hash chain is indistinguishable from tampering |
| Marker-based routing | LLM complexity classifier | The classifier can cost more than the saving |
| Route after retrieval | Route before | `spread`, the strongest signal, does not exist before retrieval |
| Tenant-scoped PII surrogates | One global vault | A global vault correlates individuals across customers |
| Entity check from context | Entity check from corpus | Corpus vocabulary leaks the existence of unreadable documents |
| 403 for unknown tenants | 404 | 404 lets a caller enumerate tenant ids |
| Extractive last in the chain | Return 503 | A cited degraded answer beats an error page, if the degradation is visible |

---

## 14. References

- Weinberger, Dasgupta, Langford, Smola & Attenberg (2009). *Feature Hashing for
  Large Scale Multitask Learning.* ICML. (the offline embedder)
- Malkov & Yashunin (2016). *Efficient and robust approximate nearest neighbor
  search using Hierarchical Navigable Small World graphs.*
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and
  Beyond.*
- Es, James, Espinosa-Anke & Schockaert (2023). *RAGAS: Automated Evaluation of
  Retrieval Augmented Generation.*
- Greenberg (2015). *JSON Web Token Best Current Practices* (RFC 8725, later) —
  the algorithm-confusion attack the auth module's allow-list prevents.
- ISO 13616 (IBAN check digits); ANSI X4.13 (Luhn).
- NIST SP 800-53 AU-9 (*Protection of Audit Information*) — the requirement the
  hash chain partially satisfies and where WORM storage is still needed.
