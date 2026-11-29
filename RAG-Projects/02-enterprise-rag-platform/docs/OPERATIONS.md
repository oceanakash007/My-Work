# Operations Runbook

How this platform behaves at runtime, how to run it day to day, how to debug it,
and what to do when something goes wrong. This is what you read at 2am, and it
is the document a compliance reviewer will ask to see.

---

## Contents

1. [Runtime shape](#1-runtime-shape)
2. [Onboarding and offboarding a tenant](#2-onboarding-and-offboarding-a-tenant)
3. [What to monitor](#3-what-to-monitor)
4. [Reading the audit log](#4-reading-the-audit-log-during-a-compliance-review)
5. [Debugging a bad answer](#5-debugging-a-bad-answer)
6. [Rotating embedding models without downtime](#6-rotating-embedding-models-without-downtime)
7. [Tuning](#7-tuning)
8. [Scaling](#8-scaling)
9. [Troubleshooting table](#9-troubleshooting-table)
10. [Incident playbooks](#10-incident-playbooks)

---

## 1. Runtime shape

**Processes.** Stateless API replicas. Ingestion is a separate invocation
(`ragctl ingest` or `POST /v1/ingest`), not a daemon.

**State**, under `/var/lib/rag` in the container:

| Path | Contents | Rebuildable? |
| --- | --- | --- |
| `audit/audit.jsonl` | Hash-chained audit log | **No. This is the compliance artefact.** |
| `tenants.json` | Tenant registry and policies | No — restore from backup |
| `store/chunks.sqlite3` | Embedded backend index | Only by re-embedding (costs money) |
| `store/documents.json` | Per-document metadata and hashes | Yes, by re-ingesting |

With Milvus or Elasticsearch the index lives in the cluster; the audit log and
tenant registry still live here and **still need backing up**.

**Concurrency.** SQLite runs in WAL mode so the API reads while an ingest
writes. Two concurrent ingests against the same embedded store are not safe —
serialise them. Audit writes are serialised by an in-process lock and fsynced;
with several replicas, each needs its own audit file and the chain is per-file
(see §8).

---

## 2. Onboarding and offboarding a tenant

### Onboarding

```bash
ragctl tenant create acme --name "Acme Robotics"

# Per-document ACLs are set at ingest. This is where governance actually
# happens -- a document ingested with the wrong ACL is a permissions incident,
# not a retrieval bug.
ragctl ingest data/acme/hr-handbook.md  --tenant acme --acl reader
ragctl ingest data/acme/compensation.md --tenant acme --acl hr    --classification restricted
ragctl ingest data/acme/vendor-msa.md   --tenant acme --acl legal --classification confidential

ragctl tenant policy acme            # review the resulting policy
ragctl query "..." --tenant acme --roles reader   # verify a restricted doc is NOT reachable
```

**Always verify negatively.** Ask a reader for something only HR should see and
confirm the refusal. An ACL typo produces a system that works perfectly for
everyone and is a breach.

### Changing policy

```bash
ragctl tenant policy acme --set-pii ssn=tokenize,email=allow
```

Audited with before/after, and invalidates the tenant's cache — policy affects
indexed text and answers, so cached answers made under the old policy are wrong.

**Changing PII policy does not retroactively change indexed text.** Documents
ingested under the old policy keep the old treatment. To apply a new policy to
existing documents, re-ingest with `--force`.

### Offboarding

```bash
ragctl tenant offboard acme --yes
```

Deletes every chunk, invalidates the cache, marks the tenant inactive — and
**retains the audit trail**. A customer's right to deletion does not extinguish
the obligation to retain the record that the deletion happened, or the access
records preceding it. Those are different data with different retention rules,
and conflating them fails an audit in one direction or a privacy request in the
other.

Verify:

```bash
ragctl stats                                   # acme chunks == 0
ragctl audit export --tenant acme --out acme-final.jsonl   # records survive
```

---

## 3. What to monitor

### Page immediately

| Metric | Condition | Why |
| --- | --- | --- |
| `rag_acl_violations_total` | **any non-zero value** | A backend returned an unauthorised chunk. This is a data-isolation defect. Not a ticket. |
| `rag_audit_chain_valid` | `0` | The audit log no longer verifies. Treat as tampering until proven otherwise (§10 Playbook C). |
| `rag_circuit_breaker_open` | `1` for > 2 min | A provider is down; check degradation is working. |
| `rag_query_latency_seconds` p99 | > 5s for 5 min | Users are timing out. |

### Watch

| Metric | Healthy | A change means |
| --- | --- | --- |
| `rag_entity_scope_mismatch_total` | Low, stable | A spike means users are asking about things outside their corpus — a training gap, or a document that should have been ingested |
| `rag_attribution_flagged_total` | Low | Rising means the model is drifting off its evidence; check for a provider or prompt change |
| `rag_access_denied_total{reason="tenant_path_mismatch"}` | **0** | Non-zero means something is calling with a mismatched tenant. Could be a client bug; could be probing. Investigate every one. |
| `rag_cache_events_total{event="hit_semantic"}` | 30–60% of queries | A sudden fall means invalidation is over-firing; a rise past ~70% means the threshold may be too permissive |
| `rag_routing_savings_usd_total` | Grows with traffic | Flat means routing is not routing down — check `allow_model_routing` |
| `rag_pii_detected_total` | Steady per tenant | A drop to zero after an ingest usually means a policy or scrubber regression, not cleaner documents |
| `rag_degraded_responses_total` | 0 | Non-zero means a vendor is failing and users are getting extractive answers |

**The ratio that tells you most:** abstentions ÷ queries, per tenant. A rise
means retrieval quality fell or users changed what they ask. A fall toward zero
is equally alarming — it usually means an abstain path broke and the platform is
confidently answering questions it cannot.

---

## 4. Reading the audit log during a compliance review

### "What did this person see?"

```bash
ragctl audit review --tenant acme \
  --principal-hash 4f2a9c1b8e7d6a05 --days 90
```

Returns every document and chunk served to that principal in the window, with
the queries that produced them.

The principal is **hashed** in every record. To find the hash for a named user:

```bash
python -c "import hashlib; print(hashlib.sha256(b'dana@acme.example').hexdigest()[:16])"
```

That indirection is deliberate: audit records correlate a principal across
requests without storing the identifier in every line.

### Proving the log has not been edited

```bash
ragctl audit verify
# chain OK: 41823 records, head 45a338f4fa553e58…
```

Recomputes every hash. Publish the head hash somewhere you cannot rewrite (a
customer's bucket, a notary, a second account's WORM store) on a schedule —
everything before a published checkpoint becomes tamper-*proof* rather than
merely tamper-evident.

### Exporting for a request

```bash
ragctl audit export --tenant acme --out acme-2026-q3.jsonl
```

Carries the chain hashes so the recipient can verify integrity themselves.
Sequence numbers will be non-contiguous — the gaps are other tenants' records —
and the export includes the full chain hashes so that is verifiable rather than
looking like tampering. **Say this in the covering note**; it is the first
question a reviewer asks.

### Retention

Audit retention is per-tenant (`audit_retention_days`, default 2555 = 7 years).
`ragctl` reports records past retention but **never deletes them**, because
deleting from a hash chain breaks it.

To actually expire records: rotate. Move `audit.jsonl` to
`audit-<date>.jsonl`, record its final head hash in your checkpoint store,
restart the service so a new chain begins, and archive the old file under its
retention rule. Both files verify independently; the checkpoint store links
them.

---

## 5. Debugging a bad answer

### Step 1 — was it a refusal or a wrong answer?

```bash
ragctl query "the failing question" --tenant acme --roles reader --json | \
  jq '{abstained, attribution, diagnostics}'
```

### Step 2 — the decision tree

```
abstained == true
  ├─ audit shows ACCESS_DENIED / entity_scope_mismatch
  │     → the question named something absent from the caller's context.
  │       Either the document is not ingested, not ACL'd to this role, or the
  │       entity check is a false positive (§7).
  ├─ diagnostics.returned == 0
  │     → retrieval found nothing the caller may read. Check the ACL on the
  │       document: `ragctl query ... --roles tenant_admin` to see if it exists
  │       at all.
  └─ returned > 0 but still abstained
        → the generator could not answer from what it was given. Chunking or
          embedding problem, not permissions.

abstained == false, answer wrong
  ├─ attribution.flagged == true
  │     → the model asserted things not in the context. If tier == "cheap",
  │       check whether the retry fired; if not, the query scored SIMPLE and
  │       the escalation was suppressed by design (§7).
  └─ attribution.flagged == false
        → the answer IS grounded in what was retrieved, so retrieval returned
          the wrong evidence. Compare with a tenant_admin scope: if the admin
          gets the right answer, the document's ACL is too narrow.
```

### Step 3 — is it a permissions problem or a retrieval problem?

```bash
# Same question, widening scope. The first scope that answers correctly tells
# you which ACL is wrong.
for roles in reader hr legal tenant_admin; do
  echo "--- $roles"
  ragctl query "the question" --tenant acme --roles "$roles" 2>/dev/null | head -2
done
```

**Never debug by widening a real user's roles in production.** Use the CLI,
which leaves its own audit trail under the `ragctl` principal.

---

## 6. Rotating embedding models without downtime

Mixing embedding spaces is the nastiest failure available: nothing crashes,
scores look plausible, and answer quality quietly collapses.

```bash
# 1. Build the new index alongside the old. The old one keeps serving.
RAG_STORE__COLLECTION=rag_chunks_v2 \
RAG_EMBEDDING__PROVIDER=openai RAG_EMBEDDING__MODEL=text-embedding-3-large \
RAG_EMBEDDING__DIMENSIONS=1024 \
  ragctl ingest data --tenant acme --acl reader --force
# ... repeat per tenant/document with the SAME ACLs as the originals.

# 2. Verify isolation against the new index BEFORE cutting over. A re-ingest is
#    where ACLs get lost, and a leak introduced during a migration is the
#    worst-timed leak there is.
RAG_STORE__COLLECTION=rag_chunks_v2 ragctl conformance
RAG_STORE__COLLECTION=rag_chunks_v2 ragctl eval        # isolation_rate must be 1.000

# 3. Compare quality against the baseline. If groundedness dropped, stop.

# 4. Cut over: change the deployment's env, restart. KEEP the old collection.
```

**Rollback:** point back at the old collection *and* restore the old embedding
env vars together. They must move as a pair — an index built by one model and
queried by another is the failure this whole procedure exists to avoid.

**Retention:** keep the previous index for at least one full business cycle.
Re-embedding a large corpus to undo a bad migration is the slow expensive path
you are trying to avoid.

---

## 7. Tuning

Change one thing, run `ragctl eval`, keep it only if the numbers improve.
`isolation_rate` must stay at 1.000 for any change to be considered.

| Knob | Default | Raise when | Lower when |
| --- | --- | --- | --- |
| `cache.similarity_threshold` | 0.94 | Users report answers that do not match their question | Hit rate is low and answers are correct |
| `cache.default_ttl_seconds` | 900 | The corpus is stable and you want more hits | Documents change often and invalidation is missing edits |
| `routing.simple_below` | 0.30 | Too much traffic is escalating | Cheap-model answers are visibly worse |
| `routing.complex_at` | 0.58 | Cost is too high | Complex questions get shallow answers |
| `governance.attribution_threshold` | 0.70 (0.80 prod) | Ungrounded answers are reaching users | Faithful paraphrases are being flagged |
| `retrieval.candidates` | 30 | Answers miss evidence that exists | Latency is dominated by retrieval |
| `auth.rate_limit_per_minute` | 60 | Legitimate users are throttled | One user can exhaust shared capacity |

### Tuning the attribution threshold with evidence

The right number is corpus-specific. Measure both error rates rather than
guessing:

1. Sample 50 answers the checker flagged. Count how many are genuinely
   ungrounded (true positives) versus faithful paraphrases (false alarms).
2. Sample 50 it passed. Count how many contain an unsupported claim (misses).
3. Raise the threshold if misses dominate; lower it if false alarms do.
4. Record the sample and the decision. "We set it to 0.8" is not an answer to
   "how did you choose it"; a dated measurement is.

### Tuning the entity-scope check

False positives look like: a refusal on a question naming a real entity the
corpus describes under a different name ("the Northwind MSA" when documents say
"Master Services Agreement MSA-2024-0117"). Two fixes, in order of preference:

1. Make the document say both names — an alias line in the source is the honest
   fix and helps human readers too.
2. Add the term to `_NOT_ENTITIES` in `generation/attribution.py` if it is a
   generic capitalised word rather than an entity.

Measure the rate from `rag_entity_scope_mismatch_total` divided by queries, per
tenant. Above ~2% of traffic, investigate before lowering the control.

---

## 8. Scaling

### The audit log is the first thing that breaks

It is append-only, fsynced, and serialised by an in-process lock. One write per
request at ~1ms is fine to roughly 500 req/s per replica. Beyond that:

- Move to an append-only database table or a log-shipping pipeline with the same
  chaining, **or**
- Shard by replica: each replica keeps its own chain and its own checkpoint.
  Verification is then per-chain, and the reviewer needs all chains — say so in
  the covering note.

Do not "optimise" by disabling fsync in production. An audit record lost in a
page cache during the crash you are auditing is worthless.

### Rate limiting is per-replica

Three replicas allow 3× the configured rate, and a tenant's effective quota
depends on your replica count, which they cannot see. For a real limit, move
`SlidingWindowRateLimiter` behind Redis or enforce at the gateway. The interface
is narrow enough that only the constructor changes.

### The cache is per-replica

Lowers the aggregate hit rate proportionally to replica count. Move to Redis when
the hit rate matters more than the operational simplicity — **keeping the
`(tenant, role_fingerprint)` key structure**, which is a correctness property,
not an implementation detail.

### The vector store

The embedded backend reports degraded above ~500k chunks. Migrate to Milvus or
Elasticsearch before that, and **run `ragctl conformance` against the new
backend before it holds any real data**.

---

## 9. Troubleshooting table

| # | Symptom | Likely cause | Diagnosis | Fix |
| --- | --- | --- | --- | --- |
| 1 | `rag_acl_violations_total` > 0 | A backend's pre-filter is broken | Logs: `acl_violation_backend_returned_unauthorised_chunk` names the chunk and both tenants | **Incident.** §10 Playbook A |
| 2 | A user sees another tenant's content | ACL set wrong at ingest, or a backend bug | `ragctl eval` — `isolation_rate` will be < 1.0 with the leak named | §10 Playbook A |
| 3 | A user cannot see a document they should | ACL too narrow at ingest | `ragctl query ... --roles tenant_admin` finds it | Re-ingest with the right `--acl`; deleting first avoids stale chunks |
| 4 | `audit verify` fails | Records edited, deleted, or a torn write after an unclean shutdown | The error names the sequence number where the break starts | §10 Playbook C |
| 5 | Service refuses to start in prod | Development JWT/PII key still set, **or** one shorter than 32 bytes | Startup error lists which, and reports the length but never the value | Set `RAG_JWT_SECRET` and `RAG_PII_MASTER_KEY` to `python -c "import secrets; print(secrets.token_urlsafe(48))"` output. **This check is not to be bypassed** -- a short HMAC key is recovered offline from one captured token, and a forged token is a cross-tenant breach. |
| 6 | Everyone gets 401 | Token issuer/audience changed, or the key rotated on one side | Logs: `auth_failed` with the specific reason | Align `jwt_issuer`/`jwt_audience` with the IdP; for RS256 update `RAG_JWT_PUBLIC_KEY` |
| 7 | A user's roles silently shrank | IdP emits a role this platform does not model | Logs: `unknown_roles_dropped` | Add the role to `Role` and to document ACLs, or map it in the IdP |
| 8 | Answers stale after a document update | Cache invalidation missed it | `diagnostics.cache == "hit"` after re-ingest | Check the doc_id matched; `ragctl tenant policy <t>` forces a full tenant invalidation |
| 9 | Cache hit rate collapsed | Invalidation over-firing, or a policy change | `rag_cache_events_total{event="invalidated"}` | Expected after a bulk re-ingest; if persistent, check for churning content hashes |
| 10 | A user gets an answer about another company | Entity-scope check not firing | `rag_entity_scope_mismatch_total` flat | The entity may appear in the caller's corpus. Check with `grep`; consider a corpus fix |
| 11 | Legitimate questions refused | Entity-scope false positive | `rag_entity_scope_mismatch_total` high | §7 "Tuning the entity-scope check" |
| 12 | PII appearing in answers | Policy set to `allow`, or ingested before the policy changed | `ragctl tenant policy <t>`; check the document's `pii_found` | Fix policy, then **re-ingest with `--force`** — policy is not retroactive |
| 13 | PII detection dropped to zero | NER unavailable and silently degraded | `/health` reports "PII NER requested but unavailable" | `pip install '.[ner]'`; pre-download the model into the image |
| 14 | Costs climbing with flat traffic | Routing disabled, or escalation firing constantly | `rag_routing_decisions_total` by tier; `rag_routing_savings_usd_total` flat | Check `allow_model_routing`; if escalation is constant, retrieval quality is the real problem |
| 15 | All answers marked degraded | Every provider failing | `/health` shows breakers open | §10 Playbook B |
| 16 | 429s under normal load | Per-replica limiting with several replicas | `rag_queries_total{outcome="rate_limited"}` | §8; move the limiter to the gateway |
| 17 | Slow p99, normal p50 | Provider latency, or the rerank/attribution path on long answers | `rag_stage_latency_seconds` by stage | Lower `retrieval.candidates`; check provider status |
| 18 | Ingest fails on a PDF | Scanned/image-only | Log: `pdf_no_extractable_text` | OCR first (`ocrmypdf`), then ingest |
| 19 | Milvus queries slow | Missing scalar indexes on filter fields | Milvus query plan shows a full scan | Ensure `INVERTED` indexes on `tenant_id`, `doc_id`, `acl`, `classification` |
| 20 | Eval passes but users complain | The golden set does not cover the failing pattern | Collect 5–10 real failing queries | **Add them to the golden set.** The gap in the eval is itself the finding |

---

## 10. Incident playbooks

### Playbook A — suspected cross-tenant data leak

**This is the incident this platform exists to prevent. Treat it as a
confirmed breach until proven otherwise.**

**Immediate (first 15 minutes)**

1. **Do not restart the service.** You will lose the in-memory cache that may
   contain the evidence of what was served.
2. Capture the audit head hash: `ragctl audit verify`. Record it out of band.
3. Identify the blast radius from the audit log, not from memory:
   ```bash
   # Every answer served in the window, with the chunks that produced it.
   ragctl audit export --tenant <affected> --out incident-<date>.jsonl
   ```
   Each `QUERY_ANSWERED` record carries `chunk_ids` and `doc_ids`. Chunk ids are
   prefixed with their owning tenant, so a record whose chunk ids do not all
   start with the caller's tenant **is** the leak, and the record names exactly
   which documents and which principal.
4. If `rag_acl_violations_total` is non-zero, the backend filter is broken.
   Consider whether to take the affected backend out of service; the tripwire
   already fails those requests, so the exposure may already be contained.

**Containment (first hour)**

5. Reproduce with the CLI against a copy, not production.
6. Run `ragctl conformance` against the live backend configuration. If it fails,
   you have the defect and the failing check names it.
7. If conformance passes, the leak is above the store: check the cache
   (`role_fingerprint` in the key), the document lister, and any new endpoint
   added since the last isolation test. **Those are where leaks live**; the
   store is the part that is already covered.

**Notification**

8. The audit log gives you the exact set of affected principals, documents and
   timestamps — which is what a notification obligation requires and what you
   will otherwise spend days reconstructing. Involve legal with that export
   rather than with an estimate.

**Afterwards**

9. Add a golden example reproducing the leak as a `cross_tenant` case. It must
   fail before the fix and pass after.
10. Add the missing isolation test at the layer where the leak actually
    occurred. If conformance passed, the suite has a gap: extend it.

### Playbook B — every provider is down

1. Confirm it is them, not us: `kind="permanent"` in `rag_provider_errors_total`
   means a 4xx, which is our credentials or our request.
2. Expected behaviour to verify: breakers open, requests fail fast, answers come
   back from `extractive` marked degraded. If latency is *rising*, the breakers
   are not opening — check `breaker_fail_threshold`.
3. Degraded answers are not cached, so recovery is immediate once a provider
   returns. Breakers half-open on their own after `breaker_reset_s`.
4. Tell users. A degraded answer is visibly different and support will get
   tickets about it; a status-page note costs less than answering them.

### Playbook C — the audit chain does not verify

1. **Preserve the file before doing anything else.** Copy it read-only,
   off-host.
2. Read the specific failure — the three modes are distinguishable and mean
   different things:
   - *sequence gap* → records were **deleted**.
   - *chain break* → records were deleted or reordered.
   - *content tampered* → a record's content was **edited** in place.
3. A torn final line after an unclean shutdown produces a break at the very end
   only, and the service logs `audit_log_torn_line` at startup. That is
   recoverable and not tampering. A break in the **middle** is not.
4. Compare against your last published checkpoint. Everything before a
   checkpoint you published externally is provably intact; the break is after
   it, which bounds the investigation.
5. Treat as a security incident: audit logs are edited by someone who wants
   something not found. Preserve host logs, filesystem timestamps and access
   records for the audit volume.
6. Afterwards: if you were not publishing checkpoints externally, that is the
   remediation. The chain alone detects selective edits; the checkpoint is what
   makes the earlier history provable.

### Playbook D — a document was ingested with the wrong ACL

1. Determine exposure from the audit log — this is the question the audit log
   exists to answer:
   ```bash
   ragctl audit export --tenant <tenant> --out exposure.jsonl
   jq 'select(.action=="query.answered") | select(.doc_ids[]? == "<doc_id>")' exposure.jsonl
   ```
   Every principal in that output was served the document.
2. Fix the ACL by deleting and re-ingesting. Updating in place risks stale
   chunks carrying the old ACL:
   ```bash
   curl -X DELETE .../v1/tenants/<t>/documents/<doc_id> -H "Authorization: Bearer $ADMIN"
   ragctl ingest <path> --tenant <t> --acl <correct-roles>
   ```
3. Invalidate the cache for that tenant — answers served under the wrong ACL may
   still be cached for role sets that should not have them:
   ```bash
   ragctl tenant policy <t> --cache-ttl 900   # any policy write invalidates
   ```
4. Report exposure using the principal list from step 1, not an estimate.
