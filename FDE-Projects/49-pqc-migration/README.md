# Post-Quantum Cryptography Migration & Crypto-Agility

A FastAPI + Pydantic v2 service over a cryptographic inventory: **4,000 keys, certificates and
protocol endpoints** across 400 systems, a 42-algorithm catalogue spanning classical and
post-quantum standards, 36 hardware security modules and 44 software components. It scores
quantum exposure, applies Mosca's inequality, prices the migration on the wire and in the
module, and sequences the work into waves that respect the dependency graph.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `crypto_inventory.json`: the programme's policy, the algorithm catalogue with the real wire sizes from FIPS 203/204/205 and SP 800-208, 36 HSMs, 44 libraries, 400 systems with an acyclic dependency graph, and the 4,000 cryptographic assets. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

The hard part of a post-quantum migration is not choosing ML-KEM. It is knowing what you have,
which of it an adversary can already harvest, what each replacement costs, what order any of it
can be done in, and whether that order finishes before the data stops being worth protecting.

---

## 1. Two quantum attacks, two different answers

Shor's algorithm recovers a private key from a public one in polynomial time for anything built
on factoring or discrete logarithms. RSA-4096 is no better off than RSA-2048: both go to zero.
Grover's algorithm only halves a generic search space, so a symmetric key loses half its bits
and the remedy is a longer key.

```
RSA, DSA, ECDSA, EdDSA, ECDH, finite-field DH, SRP  ->  quantum strength 0
AES-128  ->  64 quantum bits   (below the 128-bit floor)
AES-256  ->  128 quantum bits  (at the floor; this is why CNSA 2.0 says AES-256)
SHA-256  ->  collision resistance is already half the digest, and that is the binding
             constraint; no meaningful quantum speed-up beyond it
```

The service reports `SHOR_BROKEN` and `GROVER_WEAKENED` separately, and never both, because they
lead to different work: one is a new algorithm and a new protocol shape, the other is a
configuration change.

## 2. Harvest now, decrypt later — and what it does *not* cover

Traffic recorded today is decrypted the day the machine exists. That makes it a
**confidentiality** problem, so it applies to key establishment and bulk encryption and not to
signatures: a signature forged in 2040 cannot retroactively sign a binary released in 2026. The
service refuses to flag `HNDL_EXPOSED` on a signature, which most inventory spreadsheets get
wrong.

A signature has its own version of the problem, and its own flag. A firmware key whose devices
are in the field for twenty years must still be *trusted* past the quantum horizon, which is
`LONG_LIVED_SIGNATURE`.

## 3. Mosca's inequality, with Y taken from the graph

```
X  how long this data must stay secret (or this signature must stay trusted)
Y  how long the migration takes
Z  how long until a cryptographically relevant quantum computer

X + Y > Z   =>   you are already late
```

The usual mistake is to set Y to one system's own effort. A system cannot migrate before the
systems it stands on, so **Y is the longest path through the dependency graph** to that system,
in engineer-days, divided by the working year. The service reports X, Y, Z, the sum, the
shortfall in years and the path length behind it, so a disputed verdict can be argued about in
terms of the inputs.

Z is an assumption, not a forecast. It is published in the dataset (`crq_year_estimate`) rather
than buried in the code, because every number downstream of it is a function of it.

## 4. What the migration costs on the wire

This is the part that breaks a migration in production, and it is arithmetic.

```
handshake = fixed overhead
          + key share(s)            (hybrid carries both, which is the point and the cost)
          + sum over the chain of (certificate overhead + public key + issuer signature)

initial congestion window = 10 segments x (path MTU - 40)
```

With real sizes from the standards:

| | public key | signature / ciphertext |
|---|---|---|
| Ed25519 | 32 B | 64 B |
| ECDSA-P256 | 65 B | 72 B |
| X25519 | 32 B | 32 B |
| ML-KEM-768 | 1,184 B | 1,088 B |
| ML-DSA-65 | 1,952 B | 3,309 B |
| ML-DSA-87 | 2,592 B | 4,627 B |
| SLH-DSA-SHA2-128s | 32 B | 7,856 B |
| LMS-SHA256-M32-H10-W8 | 56 B | 1,452 B |

A three-certificate chain on ML-DSA-65 is about 17 KB before the key exchange is counted. The
initial congestion window on a 1,500-byte path is 14,600 bytes. The handshake no longer fits, so
every fresh connection pays an extra round trip — `HANDSHAKE_EXCEEDS_INITCWND`, with the added
latency computed at that endpoint's own round-trip time, and `LATENCY_BUDGET_EXCEEDED` where
that breaks the budget.

## 5. Choosing the successor — one rule

> The smallest-on-the-wire **finished** NIST standard of the right kind whose quantum strength
> reaches what this data's classification calls for.

The classification sets a NIST security category (PUBLIC→1, INTERNAL→2, CONFIDENTIAL→3,
SECRET→5), the category sets a bit level, and the rule does the rest. Three consequences fall
out of it rather than being special-cased:

* **Ephemeral Diffie-Hellman becomes a KEM.** There is no post-quantum analogue of
  Diffie-Hellman, so key establishment moves to key encapsulation. That changes the *shape* of
  the handshake, not only the name of the algorithm, and the service says so in the rationale.
* **A draft is never recommended.** FN-DSA and HQC are in the catalogue and are never selected,
  because a migration onto a draft is a second migration.
* **Stateful hash-based signatures are offered only where nothing else fits.** LMS is approved
  by SP 800-208 for firmware signing and is 1,452 bytes against ML-DSA-44's 2,420, which is the
  difference between fitting a constrained part and not. It is never offered elsewhere, because
  key-state management is a real operational hazard.

Where a device still cannot take any of them, that is
`CONSTRAINED_DEVICE_SIGNATURE_TOO_LARGE` — a different finding from `NO_PQC_SUCCESSOR`, which
means the standards offer nothing for that primitive at all. A password-authenticated key
exchange is the honest example: the remedy is a protocol change, not an algorithm swap.

## 6. The modules and the libraries in the way

A key that lives in an HSM moves when that module can carry it. The service separates four
things that get conflated:

* `HSM_REPLACEMENT_REQUIRED` — the hardware has no post-quantum path. This is a purchase.
* `HSM_FIRMWARE_LACKS_PQC` — it can, but the installed firmware cannot. This is an upgrade.
* `HSM_CAPACITY_EXCEEDED` — the post-quantum operations per second asked of it exceed what it
  can do, summed across every migrating key bound to it.
* `HSM_SLOTS_EXHAUSTED` — post-quantum keys need more slots than are left.

The first is mutually exclusive with the others: hardware that cannot do the work at all is not
also judged on its throughput. `LIBRARY_LACKS_PQC` is the same idea one layer up.

## 7. Ordering the work

`POST /api/v1/migration/plan` turns findings into a sequence.

* Systems are levelled by their in-scope dependencies, then ordered by the worst priority score
  among their assets.
* Waves are quarters with an engineer-day budget. A system goes into the earliest wave that is
  after every dependency's wave and still has room. **No system is ever scheduled before
  something it depends on**, and no wave exceeds its budget unless one indivisible system is
  bigger than the whole quarter — in which case it gets a wave of its own and the plan says so.
* Module and library prerequisites are listed as work in their own right, with the number of
  assets each one blocks.
* Against a deadline, the answer names every asset that lands late, by how many years, and what
  its Mosca shortfall was.
* The **critical path** — the chain of systems that sets the floor on how fast anything can
  finish — is returned with every plan.

Priority is a published formula, not an opinion: harvest-now exposure 40, Mosca breach 30, a
long-lived signature 25, internet-facing 15, plus weights for criticality and classification.
Every row carries the basis it was scored on, so a disputed ranking is argued about in terms of
the weights.

## 8. The bill of materials

`GET /api/v1/inventory/cbom` is a CycloneDX-style cryptographic bill of materials: one component
per algorithm actually in use, with where it is used, what it would become, and whether it is
quantum-safe today; roll-ups by algorithm, system, business unit, asset type or standard; and
the programme's milestones measured against the engineer-years still outstanding.

## 9. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator derives all 21 of them from the record's own
numbers against the published policy: the strength tables, the retention and trust horizons, the
longest path through the graph, the certificate dates and crypto-periods, the chain, the
handshake arithmetic against the congestion window, the device's signature budget, and the
aggregate load on each module and library.

The service computes its flags independently from the dataset. **The two agree exactly on all
4,000 assets across all 21 flags: nothing predicted is missed, and nothing is raised that was
not predicted.** The seeded scenarios place the conditions that make each flag reachable — a
harvest-now record on a system whose retention genuinely outlives the horizon, a firmware key on
a part whose signature budget genuinely cannot take a lattice signature.

The engine never reads either synthetic field.

---

## 10. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes crypto_inventory.json (4,000 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `PQC_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-pqc-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_PLAN_ASSETS` | `4000` | Assets in one plan |
| `MAX_WAVES` | `40` | Waves returned for one plan |
| `DEFAULT_ENGINEER_DAYS_PER_WAVE` | `2000` | Quarterly budget when the request omits one |
| `QUARTERS_PER_YEAR` | `4` | How waves map onto the calendar |
| `DATASET_PATH` | `./crypto_inventory.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The quantum horizon, the strength floors, the target category per classification, the
crypto-periods, the congestion-window budget and the milestones live in the dataset, not in the
environment, because they are policy the organisation agrees rather than knobs an operator
turns.

### Examples

```bash
KEY="X-API-Key: dev-pqc-key-change-me"

# What an adversary can already be recording, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/assets/posture?harvest_now_decrypt_later=true&sort_by=priority"

# Where the inequality is already breached
curl -s -H "$KEY" "http://localhost:8000/api/v1/assets/posture?flag=MOSCA_BREACH&sort_by=mosca_shortfall"

# Endpoints whose handshake will stop fitting the first congestion window
curl -s -H "$KEY" "http://localhost:8000/api/v1/assets/posture?flag=HANDSHAKE_EXCEEDS_INITCWND&sort_by=handshake_growth"

# The bill of materials, grouped by the standard each algorithm comes from
curl -s -H "$KEY" "http://localhost:8000/api/v1/inventory/cbom?group_by=standard"

# Sequence the payments estate against a seven-year deadline
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/migration/plan -d '{
  "request_id": "5c1e9a40-77b2-4f31-8d6e-0a2b4c6d8e01",
  "mode": "SIMULATE",
  "plan_id": "PLAN-2026-PAYMENTS",
  "plan_name": "Payments estate, waves one to eight",
  "requested_by": "r.okonkwo",
  "business_unit": ["payments"],
  "engineer_days_per_wave": 1200,
  "deadline_year": 2033
}'
```

Query parameters for `GET /api/v1/assets/posture`:

* filters: `system_id`, `business_unit`, `criticality`, `data_classification`, `asset_type`,
  `algorithm_id`, `algorithm_family`, `flag`, `severity` (all repeatable), `hsm_id`,
  `quantum_exposed`, `harvest_now_decrypt_later`, `needs_migration`, `internet_facing`,
  `min_priority`;
* `sort_by`: `priority` (default), `effort`, `mosca_shortfall`, `handshake_growth`, `expiry` or
  `asset_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `SYSTEM_NOT_FOUND`, `ALGORITHM_NOT_FOUND`, `FLAG_NOT_FOUND`, `HSM_NOT_FOUND`,
  `BUSINESS_UNIT_NOT_FOUND`, `ASSET_NOT_FOUND`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_ASSETS`;
* 422 `NO_ASSETS_IN_SCOPE`, `NOTHING_TO_MIGRATE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 11. Data lifecycle

* A cryptographic inventory is a map of where the valuables are. Keep it in the security
  boundary, treat read access as privileged, and never publish subject names and expiry dates
  together on an internal wiki.
* Keep the inventory for as long as the longest crypto-period it describes, and keep the
  *history* of what was rotated when for longer than that — a key compromise investigation is
  retrospective.
* The on-call and ownership fields are personal data. Keep them in the system that owns them.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 12. Production hardening

* Discover the inventory, do not ask for it. Certificates come from CT logs and network scans,
  keys from the HSMs and KMSs themselves, algorithms in use from TLS inventory and from
  binaries; a spreadsheet maintained by hand is wrong within a quarter.
* Deploy hybrid key establishment first and signatures second. Key establishment is the part a
  harvester can use today; signature agility matters at the moment of the forgery, which is
  later.
* Test the handshake size on the real path MTU, not on 1,500. A VPN or a tunnelled link with a
  1,280-byte MTU loses the extra round trip twice over, and middleboxes drop handshakes they
  have never seen at that size.
* Treat algorithm identifiers as data, not as an enum compiled into the application. The whole
  point of crypto-agility is that the next transition is a configuration change, and this one
  is the rehearsal.
* Put the quantum horizon under governance and revisit it on a schedule. Pulling it two years
  closer moves thousands of assets across the Mosca line at once, and the programme has to be
  able to absorb that without a rewrite.
* Do not let a post-quantum leaf sit under a classical root and call it done. The chain is worth
  its weakest link, and the root is the hardest part to move.
