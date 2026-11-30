# LLM Inference Serving Capacity & GPU Fleet Economics

A FastAPI + Pydantic v2 service over a model-serving fleet: **3,000 deployments** of 28 model
architectures — half a billion to 671 billion parameters, dense and mixture-of-experts — across
12 accelerator types, each deployment with its own parallelism, quantization, batching limits
and 24-hour traffic profile. It sizes the key-value cache, times a decode step against the
roofline, prices a million tokens, and rightsizes the fleet against a budget.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `inference_fleet.json` (~17 MB): the serving policy, 28 model architectures with parameter counts computed from their shapes, 12 accelerator SKUs, the numeric formats, four service classes, and 3,000 deployments each with a day of hourly traffic. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. The one idea everything follows from

**Decode is memory-bound and prefill is compute-bound.**

A decode step has to read every weight and every cached key and value out of memory exactly
once, whatever the batch size. So it costs `bytes / bandwidth` seconds even at batch 1. The
arithmetic costs `2 x active parameters x batch / throughput` seconds, which is nothing until
the batch is large. The step takes the greater of the two:

```
memory seconds  = (weight bytes per accelerator + batch x context x kv bytes per token)
                  / memory bandwidth
compute seconds = 2 x active parameters x batch / shards / (peak FLOP/s x MFU)
step            = max(memory, compute) + all-reduce,  all divided by (1 - pipeline bubble)
```

The batch where those meet is the **roofline crossover**:

```
crossover batch = weight bytes per accelerator x peak FLOP/s x MFU x shards
                  / (2 x active parameters x bandwidth)
```

For a 2-byte format on a card with roughly 300 FLOP per byte of machine balance, that lands
near a batch of 300 — which is why serving systems batch so aggressively, and why below the
crossover you are paying for silicon that is waiting on memory. Every deployment is told which
side of the line it is on and how far.

## 2. Why the cache is the constraint

Attention has to keep a key and a value for every token of every sequence in flight:

```
kv bytes per token = 2 x layers x kv_heads x head_dim x bytes per value
```

Grouped-query attention is in the dataset because of this term and nothing else. A 32-layer
model with 32 key-value heads at 128 dimensions in bf16 costs **512 KiB per token** — a
32,000-token conversation is 16 GiB of cache for one user. Cut the key-value heads to 8 and the
same conversation is 4 GiB. The service computes the figure per deployment and reports the
grouped-query models' advantage directly.

What is left after the weights is the cache budget:

```
usable = HBM x (1 - framework overhead) - weights per accelerator - activation workspace
sequences that fit = usable / (kv bytes per token x padded sequence length)
effective batch    = min(configured max sequences, sequences that fit)
```

Paged attention allocates in blocks, so a sequence is rounded up to a whole number of them. At
a block size of 16 that rounding is invisible; at 256, on a 48-token request, more than 80 per
cent of the allocation is padding, which is `FRAGMENTATION_WASTE_HIGH`.

## 3. Parallelism, and what it costs

* **Tensor parallel** splits every matrix, so each layer needs two all-reduces. A ring moves
  `2(TP-1)/TP` of the message, and the message is `batch x hidden x 2` bytes. On a fast
  intra-node fabric this is noise; on a PCIe-class link at a large batch it is most of the
  step, which is `TENSOR_PARALLEL_COMMS_DOMINATES`. Crossing a node boundary is flagged
  separately, because that is the moment the fabric changes.
* **Key-value heads must divide the shard count.** Where they do not, the heads are replicated
  and the cache costs more than the arithmetic suggests — a quiet, common and expensive
  mistake, so it gets its own flag and the memory maths uses the rounded-up count.
* **Pipeline parallel** costs a bubble of `(PP-1)/(microbatches + PP - 1)`. In decode there are
  few microbatches in flight, so a deep pipeline spends most of its time idle.

## 4. Prefill, chunking and the queue

Prefill is dense arithmetic over the whole prompt, including attention's quadratic term:

```
chunk FLOPs = (2 x active parameters x chunk + 4 x layers x chunk^2 x hidden) / shards
```

Chunked prefill splits a long prompt so the decode stream is not stalled behind it, which turns
time-to-first-token into a queueing problem rather than a latency one:

```
utilisation = offered tokens per second / (replicas x tokens per second served)
queue       = step x utilisation / (1 - utilisation)
TTFT        = queue + prefill
```

At utilisation 1 the queue does not drain, so the service reports no finite first-token time at
all rather than a large one — `CAPACITY_EXCEEDED` is a different statement from "slow".

## 5. Speculative decoding, priced honestly

A draft model proposes `gamma` tokens and the target verifies them in a single forward pass.
The expected number accepted is the geometric sum of the acceptance rate:

```
E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)
speed-up  = E[tokens] / (1 + gamma x draft cost ratio)
```

The part that gets missed: **it only pays while the target is memory-bound.** Verifying several
tokens costs one pass over the weights either way, so below the crossover the extra tokens are
free. Past the crossover the arithmetic is the constraint and verifying tokens that are then
thrown away is pure waste — so a deployment at a large batch is told its draft is unprofitable
however good its acceptance rate. Every deployment reports what a draft would be worth there,
whether or not one is configured, so "should we turn this on?" is answerable from the row.

## 6. Money

```
cost per day = accelerators x price per hour x 24
cost per million tokens = cost per day / (tokens that day / 1,000,000)
```

Unit prices are published to the billionth, not the cent: rounding a per-million-token price to
cents turns every cheap deployment into zero and makes the comparison against a target
meaningless.

## 7. Rightsizing

`POST /api/v1/fleet/plan` searches, per deployment, over the numeric formats the class
tolerates and the silicon can run, the shard widths that stay inside a node, and the replica
count — found by doubling and then bisecting — for the cheapest configuration that meets the
class at the busiest hour. What it will not do:

* recommend a format whose quality loss the class forbids, or that the accelerator has no
  throughput for;
* recommend a shard width that crosses a node;
* recommend fewer replicas than the class's redundancy floor;
* pretend that replicas fix a slow step. If time-per-output-token is already over target at the
  floor, no number of replicas helps, and the deployment is returned as **unfixable** with the
  reason — it needs different silicon, a smaller model or a looser class.

With `allow_requantisation` and `allow_reshard` both off, only the replica count moves, and
more deployments come back unfixable. That difference is the point of the switches.

## 8. Ground truth

Every record carries `synthetic_scenario` and `synthetic_expected_flags`. The expected flags are
not labels copied from the scenario — the generator runs the same performance model over the
record's own numbers: the memory budget, the step decomposition, the roofline, the chunked
prefill, the queue, the speculative economics and the cost.

The service computes its flags independently from the dataset. **The two agree exactly on all
3,000 deployments across all 22 flags: nothing predicted is missed, and nothing is raised that
was not predicted.** The traffic is scaled to the capacity each configuration actually has, so
an overloaded deployment is overloaded because its scenario says so and not by accident.

The engine never reads either synthetic field.

---

## 9. Running it

```bash
pip install -r requirements.txt
python dataset_generator.py                    # writes inference_fleet.json (3,000 records)
uvicorn app:app --port 8000                    # Swagger UI at /docs
```

| Variable (prefix `INFER_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-infer-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MAX_PLAN_DEPLOYMENTS` | `600` | Deployments in one rightsizing plan |
| `MAX_REPLICAS_SEARCHED` | `64` | Ceiling on the replica search |
| `ROOFLINE_BATCH_SIZES` | `[1,4,16,64,256,1024]` | Batches the roofline endpoint sweeps |
| `DATASET_PATH` | `./inference_fleet.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

The paged block size, the framework overhead, the model-FLOPs-utilisation assumptions, the
roofline and communication thresholds, the speculative-decoding economics and the service
classes live in the dataset, not in the environment, because they are platform policy rather
than knobs an operator turns.

### Examples

```bash
KEY="X-API-Key: dev-infer-key-change-me"

# What is paying for silicon that is waiting on memory
curl -s -H "$KEY" "http://localhost:8000/api/v1/deployments/capacity?flag=MEMORY_BOUND_LOW_BATCH&sort_by=crossover_headroom"

# What cannot serve its busiest hour at all
curl -s -H "$KEY" "http://localhost:8000/api/v1/deployments/capacity?flag=CAPACITY_EXCEEDED"

# The most expensive tokens in the fleet
curl -s -H "$KEY" "http://localhost:8000/api/v1/deployments/capacity?sort_by=cost_per_mtok&sort_dir=desc"

# Where a 70B model fits at four-bit weights, and what the crossover is there
curl -s -H "$KEY" "http://localhost:8000/api/v1/models/roofline?model_id=nimbus-70b&weight_quantization=INT4&tensor_parallel=2&context_tokens=32768"

# Rightsize one tenant for the lowest cost that still meets the class
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/fleet/plan -d '{
  "request_id": "9d41f7a2-6c88-4a03-b5e1-7f20c3d84a66",
  "mode": "SIMULATE",
  "plan_id": "FLEET-2026-Q4-ASSISTANT",
  "plan_name": "Assistant tenant, Q4 rightsizing",
  "requested_by": "p.nkemelu",
  "tenant": ["assistant"],
  "objective": "MINIMISE_COST",
  "max_accelerators": 4096
}'
```

Query parameters for `GET /api/v1/deployments/capacity`:

* filters: `tenant`, `region`, `model_id`, `model_family`, `accelerator_id`, `slo_class`,
  `weight_quantization`, `flag`, `severity` (all repeatable), `bound_by`, `meets_slo`,
  `below_crossover`, `min_utilisation`, `max_utilisation`, `min_cost_per_mtok`;
* `sort_by`: `cost_per_mtok` (default), `utilisation`, `tpot`, `ttft`, `accelerators`,
  `crossover_headroom` or `deployment_id`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `MODEL_NOT_FOUND`, `ACCELERATOR_NOT_FOUND`, `SLO_CLASS_NOT_FOUND`, `FLAG_NOT_FOUND`,
  `TENANT_NOT_FOUND`, `DEPLOYMENT_NOT_FOUND`, `QUANTIZATION_NOT_FOUND`;
* 409 `PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_DEPLOYMENTS`;
* 422 `NO_DEPLOYMENTS_IN_SCOPE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 10. Data lifecycle

* Traffic profiles are a map of when your users are awake and what they ask for. Aggregate
  them; prompt and completion *contents* have no business in a capacity dataset at all, and
  this one holds only token counts.
* Keep hourly traffic for as long as you plan against it — a year, to see the seasonality — and
  per-request traces only as long as the debugging needs them.
* Price and inventory data is commercially sensitive. Keep the cost model in the finance
  boundary and publish the derived cost per million tokens to the teams.
* `synthetic_scenario` and `synthetic_expected_flags` exist only in the synthetic dataset, for
  validation. The engine never reads them.

## 11. Production hardening

* Calibrate the model-FLOPs-utilisation figures against your own benchmarks per
  model-and-accelerator pair, and keep them in the dataset where this service reads them. A
  capacity model that cannot be re-fitted from measurements becomes fiction within a quarter.
* Measure the arrival process rather than assuming it. The queue term here is a smooth
  approximation; bursty traffic at the same mean utilisation gives a much worse tail, and the
  ninety-fifth percentile is what the class is written against.
* Admission control beats autoscaling at the tail. Scaling out takes minutes to load weights;
  shedding or queueing at the door takes microseconds, and a class that cannot be met is better
  refused than silently missed.
* Hold prefill and decode to separate budgets. Chunked prefill protects the decode stream, but
  the chunk size is the knob that trades first-token latency against inter-token latency, and
  it should be set per class rather than per cluster.
* Re-derive the crossover whenever the format changes. Halving the bytes per weight halves the
  memory time and leaves the arithmetic where it was, which moves the crossover and can turn a
  memory-bound deployment compute-bound without anything else changing.
* Watch cost per million tokens, not accelerator utilisation. A fleet can be busy and still
  expensive, and the only number the business recognises is the unit price.
