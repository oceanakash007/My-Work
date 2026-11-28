#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``inference_fleet.json`` for the LLM Inference Serving Capacity &
GPU Fleet Economics service.

Sections
--------
* ``platform``: the serving policy -- paged-attention block size, framework
  memory overhead, the model-FLOPs-utilisation assumptions for prefill and
  decode, the roofline and communication thresholds, the speculative-decoding
  economics, the fragmentation and cost ceilings, and the autoscaling floor.
* ``models``: 28 model architectures from half a billion to 671 billion
  parameters, dense and mixture-of-experts, with grouped-query and
  multi-head attention. Parameter counts are computed from the architecture
  rather than asserted.
* ``accelerators``: 12 accelerator SKUs with their memory, memory bandwidth,
  dense throughput at each numeric format, interconnect, node size and price.
* ``quantizations``: the weight and key-value formats, their bytes per value
  and the quality they cost.
* ``slo_classes``: four service classes with their time-to-first-token and
  time-per-output-token targets, their redundancy floor and the quality loss
  each will tolerate.
* ``deployments``: the 3,000 serving deployments (the record set), each a
  model on an accelerator at a parallelism and quantization, with its batching
  limits, its speculative-decoding configuration and a 24-hour traffic
  profile of its own.

Seeded scenarios (``synthetic_scenario``): CLEAN, WEIGHTS_TOO_BIG, KV_STARVED,
BATCH_OVER_MEMORY, TTFT_BREACH, TPOT_BREACH, OVERLOADED, UNDERUTILISED,
MEMORY_BOUND, COMPUTE_BOUND, SPEC_DECODE_GOOD, SPEC_DECODE_BAD,
TP_COMMS_HEAVY, PIPELINE_BUBBLE, CONTEXT_OVERFLOW, QUANT_QUALITY_RISK,
QUANT_UNSUPPORTED, FRAGMENTED, LOW_MFU, EXPENSIVE, TP_INDIVISIBLE,
TP_CROSSES_NODE, SPOF (ground truth for tests; the service never reads these
fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived from the record's own numbers through the same performance
model the service applies independently.

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "inference_fleet.json"
DEFAULT_COUNT = 3000
DEFAULT_SEED = 502026
SCHEMA_VERSION = "1.0.0"

HOURS_PER_DAY = 24
GIB = 1024 ** 3

# --------------------------------------------------------------------------- #
# Platform policy, single-sourced into the dataset                            #
# --------------------------------------------------------------------------- #
PAGED_BLOCK_TOKENS = 16
FRAMEWORK_OVERHEAD_FRACTION = 0.08
ACTIVATION_WORKSPACE_GIB = 2.0
MFU_PREFILL = 0.45
MFU_DECODE = 0.35
MFU_FLOOR = 0.04
TARGET_PEAK_UTILISATION = 0.75
UNDERUTILISED_FLOOR = 0.12
COMMS_DOMINATES_FRACTION = 0.30
PIPELINE_BUBBLE_MAX_FRACTION = 0.20
FRAGMENTATION_WASTE_MAX_PCT = 15.0
SPEC_DECODE_MIN_SPEEDUP = 1.15
SPEC_DECODE_DRAFT_COST_RATIO = 0.12
PIPELINE_MICROBATCH_SEQS = 8
ALL_REDUCES_PER_LAYER = 2
ACTIVATION_BYTES = 2

# model_id, layers, hidden, intermediate, heads, kv_heads, head_dim, vocab,
# max context, tied embeddings, experts (0 = dense), active experts
MODEL_TABLE = [
    ("nimbus-1b", 16, 2048, 5632, 16, 16, 128, 32000, 8192, True, 0, 0),
    ("nimbus-3b", 26, 3072, 8192, 24, 8, 128, 32000, 8192, True, 0, 0),
    ("nimbus-8b", 32, 4096, 14336, 32, 8, 128, 128256, 131072, False, 0, 0),
    ("nimbus-13b", 40, 5120, 13824, 40, 40, 128, 32000, 16384, False, 0, 0),
    ("nimbus-34b", 48, 7168, 20480, 56, 8, 128, 64000, 65536, False, 0, 0),
    ("nimbus-70b", 80, 8192, 28672, 64, 8, 128, 128256, 131072, False, 0, 0),
    ("nimbus-180b", 80, 14848, 59392, 232, 8, 64, 65024, 8192, False, 0, 0),
    ("nimbus-405b", 126, 16384, 53248, 128, 8, 128, 128256, 131072, False, 0, 0),
    ("cirrus-2b", 24, 2560, 6912, 20, 4, 128, 50304, 32768, True, 0, 0),
    ("cirrus-7b", 32, 4096, 11008, 32, 32, 128, 32000, 32768, False, 0, 0),
    ("cirrus-14b", 40, 5120, 13696, 40, 8, 128, 152064, 32768, False, 0, 0),
    ("cirrus-32b", 64, 5120, 27648, 40, 8, 128, 152064, 131072, False, 0, 0),
    ("cirrus-72b", 80, 8192, 29568, 64, 8, 128, 152064, 131072, False, 0, 0),
    ("stratus-0.5b", 24, 896, 4864, 14, 2, 64, 151936, 32768, True, 0, 0),
    ("stratus-1.5b", 28, 1536, 8960, 12, 2, 128, 151936, 32768, True, 0, 0),
    ("stratus-4b", 36, 2560, 9728, 20, 4, 128, 262144, 131072, True, 0, 0),
    ("altus-12b", 40, 5120, 14336, 32, 8, 128, 131072, 131072, False, 0, 0),
    ("altus-22b", 56, 6144, 16384, 48, 8, 128, 32768, 65536, False, 0, 0),
    ("altus-123b", 88, 12288, 28672, 96, 8, 128, 32768, 131072, False, 0, 0),
    ("vapor-code-7b", 32, 4096, 11008, 32, 8, 128, 49152, 16384, False, 0, 0),
    ("vapor-code-33b", 62, 7168, 19200, 56, 8, 128, 49152, 16384, False, 0, 0),
    ("lumen-vision-9b", 42, 3584, 14336, 16, 8, 256, 256000, 8192, False, 0, 0),
    ("mixtus-8x7b", 32, 4096, 14336, 32, 8, 128, 32000, 32768, False, 8, 2),
    ("mixtus-8x22b", 56, 6144, 16384, 48, 8, 128, 32768, 65536, False, 8, 2),
    ("mixtus-132b-a16", 40, 6144, 10752, 48, 8, 128, 100352, 32768, False, 16, 4),
    ("mixtus-236b-a21", 60, 5120, 12288, 128, 128, 128, 102400, 131072, False, 160, 6),
    ("mixtus-671b-a37", 61, 7168, 18432, 128, 128, 128, 129280, 131072, False, 256, 8),
    ("mixtus-480b-a35", 62, 6144, 1536, 64, 4, 128, 151936, 262144, False, 160, 8),
]

# accelerator_id, name, HBM GiB, bandwidth GB/s, fp16 TFLOP/s, fp8 TFLOP/s,
# int4 TFLOP/s, interconnect GB/s, accelerators per node, watts, $/hour
ACCELERATOR_TABLE = [
    ("ACC-H1", "Helios 80", 80, 3350, 989, 1979, 3958, 900, 8, 700, 3.20),
    ("ACC-H2", "Helios 141", 141, 4800, 989, 1979, 3958, 900, 8, 700, 4.40),
    ("ACC-B1", "Borealis 192", 192, 8000, 2250, 4500, 9000, 1800, 8, 1000, 7.80),
    ("ACC-B2", "Borealis 288", 288, 8000, 2250, 4500, 9000, 1800, 8, 1200, 9.60),
    ("ACC-A1", "Auriga 80", 80, 2039, 312, 0, 1248, 600, 8, 400, 1.60),
    ("ACC-A2", "Auriga 40", 40, 1555, 312, 0, 1248, 600, 8, 400, 1.10),
    ("ACC-L1", "Lyra 48", 48, 864, 181, 362, 724, 64, 4, 300, 0.90),
    ("ACC-L2", "Lyra 24", 24, 600, 83, 166, 332, 64, 2, 150, 0.45),
    ("ACC-M1", "Mensa 128", 128, 5300, 400, 800, 1600, 400, 4, 550, 3.00),
    ("ACC-T1", "Tucana 96", 96, 3200, 700, 1400, 2800, 450, 8, 600, 2.70),
    ("ACC-G1", "Grus 64", 64, 1600, 250, 500, 1000, 200, 4, 350, 1.30),
    ("ACC-X1", "Xenon 256", 256, 6400, 1500, 3000, 6000, 1200, 8, 1100, 6.50),
]

# quantization_id, bytes per value, quality delta, usable for the kv cache,
# the accelerator throughput field it draws on
QUANTIZATION_TABLE = [
    ("BF16", 2.0, 0.0, True, "fp16"),
    ("FP8", 1.0, 0.004, True, "fp8"),
    ("INT8", 1.0, 0.012, True, "fp16"),
    ("INT4", 0.5, 0.045, False, "int4"),
    ("FP4", 0.5, 0.060, False, "int4"),
]

# slo_class, ttft p95 ms, tpot p95 ms, minimum replicas, quality delta tolerated,
# cost target per million tokens
SLO_TABLE = [
    ("REALTIME", 250.0, 15.0, 3, 0.010, 9.00),
    ("INTERACTIVE", 800.0, 35.0, 2, 0.020, 4.00),
    ("STANDARD", 3000.0, 80.0, 2, 0.050, 1.50),
    ("BATCH", 60000.0, 500.0, 1, 0.100, 0.40),
]

REGIONS = ["eu-west-1", "eu-central-1", "us-east-1", "us-west-2", "ap-southeast-1",
           "ap-northeast-1", "sa-east-1"]
TENANTS = ["search", "assistant", "copilot", "summarise", "translate", "moderation",
           "agents", "embeddings-rerank", "voice", "research", "support", "analytics"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 150), ("WEIGHTS_TOO_BIG", 40), ("KV_STARVED", 38),
    ("BATCH_OVER_MEMORY", 42), ("TTFT_BREACH", 48), ("TPOT_BREACH", 48),
    ("OVERLOADED", 46), ("UNDERUTILISED", 44), ("MEMORY_BOUND", 46),
    ("COMPUTE_BOUND", 40), ("SPEC_DECODE_GOOD", 36), ("SPEC_DECODE_BAD", 36),
    ("TP_COMMS_HEAVY", 40), ("PIPELINE_BUBBLE", 36), ("CONTEXT_OVERFLOW", 34),
    ("QUANT_QUALITY_RISK", 34), ("QUANT_UNSUPPORTED", 30), ("FRAGMENTED", 34),
    ("LOW_MFU", 36), ("EXPENSIVE", 38), ("TP_INDIVISIBLE", 30),
    ("TP_CROSSES_NODE", 28), ("SPOF", 30),
]


# --------------------------------------------------------------------------- #
# Architecture arithmetic                                                     #
# --------------------------------------------------------------------------- #
def parameter_counts(layers: int, hidden: int, intermediate: int, heads: int, kv_heads: int,
                     head_dim: int, vocab: int, tied: bool, experts: int,
                     active_experts: int) -> tuple[int, int]:
    """Total resident parameters and the parameters a single token activates.

    A mixture-of-experts model keeps every expert in memory and computes only a few of
    them, which is exactly why it is bandwidth-hungry and compute-cheap: the two numbers
    come apart, and almost everything downstream depends on which of them is used.
    """
    embedding = vocab * hidden * (1 if tied else 2)
    attention = (hidden * heads * head_dim          # query projection
                 + 2 * hidden * kv_heads * head_dim  # key and value projections
                 + heads * head_dim * hidden)        # output projection
    mlp = 3 * hidden * intermediate                  # gate, up and down for SwiGLU
    if experts > 0:
        resident_mlp = mlp * experts
        active_mlp = mlp * active_experts
    else:
        resident_mlp = mlp
        active_mlp = mlp
    total = embedding + layers * (attention + resident_mlp)
    active = embedding + layers * (attention + active_mlp)
    return total, active


def build_models() -> list[dict[str, Any]]:
    out = []
    for (model_id, layers, hidden, intermediate, heads, kv_heads, head_dim, vocab,
         max_context, tied, experts, active_experts) in MODEL_TABLE:
        total, active = parameter_counts(layers, hidden, intermediate, heads, kv_heads,
                                         head_dim, vocab, tied, experts, active_experts)
        out.append({
            "model_id": model_id,
            "family": model_id.split("-")[0],
            "layers": layers,
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "attention_heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "max_context_tokens": max_context,
            "tied_embeddings": tied,
            "num_experts": experts,
            "active_experts": active_experts,
            "total_parameters": total,
            "active_parameters": active,
            "attention_scheme": ("MHA" if kv_heads == heads
                                 else "MQA" if kv_heads == 1 else "GQA"),
            "note": (f"{total / 1e9:.1f} B parameters resident, {active / 1e9:.1f} B active "
                     f"per token." if experts else f"{total / 1e9:.1f} B parameters, dense."),
        })
    return out


def build_accelerators() -> list[dict[str, Any]]:
    out = []
    for (acc_id, name, hbm, bandwidth, fp16, fp8, int4, interconnect, per_node, watts,
         price) in ACCELERATOR_TABLE:
        out.append({
            "accelerator_id": acc_id,
            "name": name,
            "hbm_gib": hbm,
            "hbm_bandwidth_gb_s": bandwidth,
            "dense_tflop_s": {"fp16": fp16, "fp8": fp8, "int4": int4},
            "interconnect_gb_s": interconnect,
            "accelerators_per_node": per_node,
            "board_power_w": watts,
            "price_per_hour_usd": str(dec(price)),
            "machine_balance_flops_per_byte": round(fp16 * 1e12 / (bandwidth * 1e9), 2),
            "note": "Memory in GiB, bandwidth and throughput in decimal units, as the "
                    "vendors quote them.",
        })
    return out


def build_quantizations() -> list[dict[str, Any]]:
    return [{"quantization_id": qid, "bytes_per_value": byts, "quality_delta": delta,
             "usable_for_kv_cache": kv, "throughput_field": field,
             "note": f"{byts} bytes per value; costs about {delta * 100:.1f} per cent of "
                     "quality on a mixed evaluation."}
            for qid, byts, delta, kv, field in QUANTIZATION_TABLE]


def build_slo_classes() -> list[dict[str, Any]]:
    return [{"slo_class": name, "ttft_p95_ms": ttft, "tpot_p95_ms": tpot,
             "minimum_replicas": replicas, "max_quality_delta": quality,
             "cost_target_per_mtok_usd": str(dec(cost)),
             "note": f"Time to first token at or under {ttft:.0f} ms and each further token "
                     f"at or under {tpot:.0f} ms, at the ninety-fifth percentile."}
            for name, ttft, tpot, replicas, quality, cost in SLO_TABLE]


# --------------------------------------------------------------------------- #
# The performance model                                                       #
# --------------------------------------------------------------------------- #
def ceil_div(numerator: float, denominator: float) -> int:
    return int(math.ceil(numerator / denominator)) if denominator > 0 else 0


def evaluate(model: dict[str, Any], accelerator: dict[str, Any], weight_q: dict[str, Any],
             kv_q: dict[str, Any], slo: dict[str, Any], deployment: dict[str, Any],
             peak: dict[str, float]) -> dict[str, Any]:
    """Size, time and price one deployment at its busiest hour.

    Everything here is arithmetic over the architecture, the silicon and the traffic.
    The same model runs in the service; this copy is the oracle the tests measure it
    against.
    """
    tensor_parallel = deployment["tensor_parallel"]
    pipeline_parallel = deployment["pipeline_parallel"]
    shards = tensor_parallel * pipeline_parallel
    layers_per_stage = model["layers"] / pipeline_parallel

    # ---- memory -----------------------------------------------------------
    weight_bytes_total = model["total_parameters"] * weight_q["bytes_per_value"]
    weight_bytes_per_accelerator = weight_bytes_total / shards
    hbm_bytes = accelerator["hbm_gib"] * GIB
    workspace_bytes = ACTIVATION_WORKSPACE_GIB * GIB
    usable_bytes = (hbm_bytes * (1.0 - FRAMEWORK_OVERHEAD_FRACTION)
                    - weight_bytes_per_accelerator - workspace_bytes)
    weights_fit = usable_bytes > 0

    kv_heads_per_shard = model["kv_heads"] / tensor_parallel
    kv_heads_divisible = model["kv_heads"] % tensor_parallel == 0
    # Where the heads do not divide, the shards that cannot take a whole head replicate
    # one, so the memory is the rounded-up count and not the exact fraction.
    effective_kv_heads = (model["kv_heads"] // tensor_parallel if kv_heads_divisible
                          else math.ceil(model["kv_heads"] / tensor_parallel))
    kv_bytes_per_token = (2 * layers_per_stage * effective_kv_heads * model["head_dim"]
                          * kv_q["bytes_per_value"])

    block_tokens = deployment["paged_block_tokens"]
    sequence_tokens = peak["mean_input_tokens"] + peak["mean_output_tokens"]
    blocks = ceil_div(sequence_tokens, block_tokens)
    padded_tokens = blocks * block_tokens
    fragmentation_pct = ((padded_tokens - sequence_tokens) / padded_tokens * 100.0
                         if padded_tokens > 0 else 0.0)

    kv_tokens_affordable = (usable_bytes / kv_bytes_per_token
                            if weights_fit and kv_bytes_per_token > 0 else 0.0)
    seqs_by_memory = int(kv_tokens_affordable // padded_tokens) if padded_tokens > 0 else 0
    batch = max(0, min(deployment["max_num_seqs"], seqs_by_memory))

    # ---- one decode step --------------------------------------------------
    bandwidth_bytes = accelerator["hbm_bandwidth_gb_s"] * 1e9
    throughput_field = weight_q["throughput_field"]
    peak_flops = accelerator["dense_tflop_s"][throughput_field] * 1e12
    quantization_supported = peak_flops > 0
    if not quantization_supported:
        peak_flops = accelerator["dense_tflop_s"]["fp16"] * 1e12

    kv_read_bytes = batch * padded_tokens * kv_bytes_per_token
    memory_seconds = (weight_bytes_per_accelerator + kv_read_bytes) / bandwidth_bytes
    decode_flops = 2 * model["active_parameters"] * batch / shards
    compute_seconds = decode_flops / (peak_flops * MFU_DECODE) if peak_flops > 0 else 0.0
    step_seconds = max(memory_seconds, compute_seconds)

    if tensor_parallel > 1:
        message_bytes = batch * model["hidden_size"] * ACTIVATION_BYTES
        ring_factor = 2.0 * (tensor_parallel - 1) / tensor_parallel
        comms_seconds = (layers_per_stage * ALL_REDUCES_PER_LAYER * ring_factor
                         * message_bytes / (accelerator["interconnect_gb_s"] * 1e9))
    else:
        comms_seconds = 0.0
    microbatches = max(1, batch // PIPELINE_MICROBATCH_SEQS)
    bubble_fraction = ((pipeline_parallel - 1) / (microbatches + pipeline_parallel - 1)
                       if pipeline_parallel > 1 else 0.0)
    step_total_seconds = (step_seconds + comms_seconds) / (1.0 - bubble_fraction)
    tpot_ms = step_total_seconds * 1000.0

    # ---- the roofline -----------------------------------------------------
    crossover_batch = (weight_bytes_per_accelerator * peak_flops * MFU_DECODE * shards
                       / (2 * model["active_parameters"] * bandwidth_bytes)
                       if model["active_parameters"] > 0 else 0.0)
    memory_bound = memory_seconds >= compute_seconds

    # ---- prefill ----------------------------------------------------------
    prompt_tokens = peak["p95_input_tokens"]
    chunk_tokens = min(deployment["max_batch_tokens"], max(1, prompt_tokens))
    chunks = ceil_div(prompt_tokens, chunk_tokens)
    chunk_flops = (2 * model["active_parameters"] * chunk_tokens
                   + 4 * model["layers"] * chunk_tokens ** 2 * model["hidden_size"]) / shards
    chunk_seconds = chunk_flops / (peak_flops * MFU_PREFILL) if peak_flops > 0 else 0.0
    if tensor_parallel > 1:
        prefill_message = chunk_tokens * model["hidden_size"] * ACTIVATION_BYTES
        chunk_seconds += (layers_per_stage * ALL_REDUCES_PER_LAYER
                          * (2.0 * (tensor_parallel - 1) / tensor_parallel)
                          * prefill_message / (accelerator["interconnect_gb_s"] * 1e9))
    prefill_seconds = chunks * chunk_seconds

    # ---- capacity and the queue ------------------------------------------
    replicas = deployment["replicas"]
    output_tokens_per_second = batch / step_total_seconds if step_total_seconds > 0 else 0.0
    input_tokens_per_second = (chunk_tokens / step_total_seconds
                               if step_total_seconds > 0 else 0.0)
    offered_output = peak["requests_per_second"] * peak["mean_output_tokens"]
    offered_input = peak["requests_per_second"] * peak["mean_input_tokens"]
    capacity_output = replicas * output_tokens_per_second
    capacity_input = replicas * input_tokens_per_second
    utilisation_output = offered_output / capacity_output if capacity_output > 0 else math.inf
    utilisation_input = offered_input / capacity_input if capacity_input > 0 else math.inf
    utilisation = max(utilisation_output, utilisation_input)
    if utilisation < 1.0:
        queue_seconds = step_total_seconds * utilisation / (1.0 - utilisation)
    else:
        queue_seconds = math.inf
    ttft_ms = (queue_seconds + prefill_seconds) * 1000.0

    # ---- how much of the silicon is doing arithmetic ----------------------
    achieved_flops = ((offered_input + offered_output) * 2 * model["active_parameters"]
                      / replicas / shards) if replicas > 0 else 0.0
    mfu = achieved_flops / peak_flops if peak_flops > 0 else 0.0

    # ---- speculative decoding --------------------------------------------
    speculative = deployment["speculative_decoding"]
    alpha = speculative["acceptance_rate"]
    gamma = speculative["gamma"]
    if speculative["enabled"] and 0.0 < alpha < 1.0:
        expected_tokens = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
        cost_factor = 1.0 + gamma * SPEC_DECODE_DRAFT_COST_RATIO
        speculative_speedup = expected_tokens / cost_factor
    elif speculative["enabled"]:
        expected_tokens = float(gamma + 1)
        speculative_speedup = expected_tokens / (1.0 + gamma * SPEC_DECODE_DRAFT_COST_RATIO)
    else:
        expected_tokens = 1.0
        speculative_speedup = 1.0

    return {
        "shards": shards,
        "weight_bytes_total": weight_bytes_total,
        "weight_bytes_per_accelerator": weight_bytes_per_accelerator,
        "usable_kv_bytes_per_accelerator": usable_bytes,
        "weights_fit": weights_fit,
        "kv_heads_per_shard": kv_heads_per_shard,
        "kv_heads_divisible": kv_heads_divisible,
        "kv_bytes_per_token": kv_bytes_per_token,
        "sequence_tokens": sequence_tokens,
        "padded_tokens": padded_tokens,
        "fragmentation_pct": fragmentation_pct,
        "kv_tokens_affordable": kv_tokens_affordable,
        "sequences_by_memory": seqs_by_memory,
        "batch": batch,
        "memory_seconds": memory_seconds,
        "compute_seconds": compute_seconds,
        "comms_seconds": comms_seconds,
        "bubble_fraction": bubble_fraction,
        "step_total_seconds": step_total_seconds,
        "tpot_ms": tpot_ms,
        "crossover_batch": crossover_batch,
        "memory_bound": memory_bound,
        "chunk_tokens": chunk_tokens,
        "prefill_chunks": chunks,
        "prefill_seconds": prefill_seconds,
        "queue_seconds": queue_seconds,
        "ttft_ms": ttft_ms,
        "utilisation": utilisation,
        "output_tokens_per_second": output_tokens_per_second,
        "input_tokens_per_second": input_tokens_per_second,
        "mfu": mfu,
        "quantization_supported": quantization_supported,
        "peak_flops": peak_flops,
        "expected_tokens_per_verification": expected_tokens,
        "speculative_speedup": speculative_speedup,
        "prompt_tokens": prompt_tokens,
        "peak_output_tokens": peak["mean_output_tokens"],
    }


def peak_hour(deployment: dict[str, Any]) -> dict[str, float]:
    """The hour the deployment is judged on: the one carrying the most tokens."""
    best = max(deployment["hourly_traffic"],
               key=lambda h: h["requests_per_second"]
               * (h["mean_input_tokens"] + h["mean_output_tokens"]))
    return {k: float(v) for k, v in best.items()}


def daily_tokens(deployment: dict[str, Any]) -> float:
    return sum(h["requests_per_second"] * 3600.0
               * (h["mean_input_tokens"] + h["mean_output_tokens"])
               for h in deployment["hourly_traffic"])


def derive_flags(model: dict[str, Any], accelerator: dict[str, Any],
                 weight_q: dict[str, Any], kv_q: dict[str, Any], slo: dict[str, Any],
                 deployment: dict[str, Any], view: dict[str, Any],
                 cost_per_mtok: float) -> list[str]:
    flags: list[str] = []
    if not view["weights_fit"]:
        flags.append("WEIGHTS_DO_NOT_FIT")
    if view["weights_fit"] and view["sequences_by_memory"] < 1:
        flags.append("KV_BUDGET_EXHAUSTED")
    if view["weights_fit"] and deployment["max_num_seqs"] > view["sequences_by_memory"] \
            and view["sequences_by_memory"] >= 1:
        flags.append("BATCH_LIMITED_BY_MEMORY")
    if not view["kv_heads_divisible"]:
        flags.append("KV_HEADS_NOT_DIVISIBLE_BY_TP")
    if deployment["tensor_parallel"] > accelerator["accelerators_per_node"]:
        flags.append("TENSOR_PARALLEL_CROSSES_NODE")
    if not view["quantization_supported"]:
        flags.append("QUANTIZATION_UNSUPPORTED_BY_ACCELERATOR")
    if weight_q["quality_delta"] > slo["max_quality_delta"]:
        flags.append("QUANTIZATION_QUALITY_RISK")
    if not kv_q["usable_for_kv_cache"]:
        flags.append("KV_QUANTIZATION_UNSUPPORTED")
    if view["prompt_tokens"] + view["peak_output_tokens"] > model["max_context_tokens"]:
        flags.append("CONTEXT_EXCEEDS_MODEL_LIMIT")
    if deployment["replicas"] < slo["minimum_replicas"]:
        flags.append("SINGLE_POINT_OF_FAILURE")

    if view["batch"] > 0:
        if view["tpot_ms"] > slo["tpot_p95_ms"]:
            flags.append("TPOT_SLO_BREACH")
        if view["ttft_ms"] > slo["ttft_p95_ms"]:
            flags.append("TTFT_SLO_BREACH")
        if view["utilisation"] >= 1.0:
            flags.append("CAPACITY_EXCEEDED")
        elif view["utilisation"] < UNDERUTILISED_FLOOR:
            flags.append("UNDERUTILISED")
        if view["utilisation"] >= UNDERUTILISED_FLOOR and view["mfu"] < MFU_FLOOR:
            flags.append("MFU_BELOW_FLOOR")
        below_crossover = view["batch"] < view["crossover_batch"]
        if below_crossover and view["utilisation"] >= UNDERUTILISED_FLOOR:
            flags.append("MEMORY_BOUND_LOW_BATCH")
        if not below_crossover:
            flags.append("COMPUTE_BOUND_SATURATED")
        denominator = view["step_total_seconds"] * (1.0 - view["bubble_fraction"])
        if denominator > 0 and view["comms_seconds"] / denominator > COMMS_DOMINATES_FRACTION:
            flags.append("TENSOR_PARALLEL_COMMS_DOMINATES")
        if view["bubble_fraction"] > PIPELINE_BUBBLE_MAX_FRACTION:
            flags.append("PIPELINE_BUBBLE_EXCESSIVE")
        if view["fragmentation_pct"] > FRAGMENTATION_WASTE_MAX_PCT:
            flags.append("FRAGMENTATION_WASTE_HIGH")
        # The same crossover the roofline flags use decides this too: one definition of
        # "below the crossover", not two that can drift apart.
        if deployment["speculative_decoding"]["enabled"] \
                and (view["speculative_speedup"] < SPEC_DECODE_MIN_SPEEDUP
                     or not below_crossover):
            flags.append("SPECULATIVE_DECODING_UNPROFITABLE")
        if cost_per_mtok > deployment["cost_target_per_mtok_usd"]:
            flags.append("COST_PER_MTOK_ABOVE_TARGET")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Record construction                                                         #
# --------------------------------------------------------------------------- #
def fitting_tensor_parallel(rng: random.Random, model: dict[str, Any],
                            accelerator: dict[str, Any], weight_q: dict[str, Any],
                            pipeline_parallel: int) -> int:
    """How wide a real operator would shard this model on this accelerator.

    Weights have to fit with room left for the key-value cache, or the deployment does
    not serve at all. A fleet is not sharded at random, so neither is this one: the
    scenarios that are meant to be badly sized choose their own width instead.
    """
    hbm = accelerator["hbm_gib"] * GIB
    usable = hbm * (1.0 - FRAMEWORK_OVERHEAD_FRACTION) - ACTIVATION_WORKSPACE_GIB * GIB
    needed = model["total_parameters"] * weight_q["bytes_per_value"]
    options = [tp for tp in (1, 2, 4, 8, 16)
               if needed / (tp * pipeline_parallel) <= usable * 0.70]
    if not options:
        return 16
    # Staying inside one node is worth a great deal: crossing it puts every all-reduce
    # on the slow fabric. An operator only goes wider when nothing narrower fits.
    inside = [tp for tp in options if tp <= accelerator["accelerators_per_node"]]
    return rng.choice((inside or options)[:3])


def narrowest_tensor_parallel(model: dict[str, Any], accelerator: dict[str, Any],
                              weight_q: dict[str, Any], pipeline_parallel: int) -> int:
    """The narrowest sharding the weights will go into, leaving the least room for keys."""
    hbm = accelerator["hbm_gib"] * GIB
    usable = hbm * (1.0 - FRAMEWORK_OVERHEAD_FRACTION) - ACTIVATION_WORKSPACE_GIB * GIB
    needed = model["total_parameters"] * weight_q["bytes_per_value"]
    for tp in (1, 2, 4, 8, 16):
        if needed / (tp * pipeline_parallel) <= usable * 0.97:
            return tp
    return 16


def scenario_list(count: int) -> list[str]:
    total = sum(w for _, w in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop()
    index = 0
    while len(out) < count:
        out.append(SCENARIO_WEIGHTS[index % len(SCENARIO_WEIGHTS)][0])
        index += 1
    return out


DIURNAL = [0.34, 0.26, 0.21, 0.19, 0.20, 0.27, 0.42, 0.63, 0.82, 0.93, 0.98, 1.00,
           0.97, 0.95, 0.96, 0.94, 0.88, 0.80, 0.74, 0.70, 0.66, 0.58, 0.48, 0.40]


def build_traffic(rng: random.Random, scenario: str, model: dict[str, Any],
                  base_rps: float) -> list[dict[str, Any]]:
    if scenario == "CONTEXT_OVERFLOW":
        mean_input = int(model["max_context_tokens"] * rng.uniform(1.05, 1.6))
        mean_output = rng.randint(128, 512)
    elif scenario == "COMPUTE_BOUND":
        # Short prompts and short answers: the key-value cache stays small, so there is
        # room to batch far enough to cross the roofline.
        mean_input = rng.randint(120, 500)
        mean_output = rng.randint(16, 96)
    elif scenario == "KV_STARVED":
        mean_input = int(min(model["max_context_tokens"] * 0.28,
                             rng.triangular(16000, 90000, 40000)))
        mean_output = rng.randint(512, 2048)
    elif scenario == "TP_COMMS_HEAVY":
        # Short sequences leave room to batch, and it is at a large batch that the
        # all-reduce starts to matter next to loading the weights.
        mean_input = rng.randint(100, 420)
        mean_output = rng.randint(16, 80)
    elif scenario == "FRAGMENTED":
        mean_input = rng.randint(40, 180)
        mean_output = rng.randint(8, 40)
    else:
        # The ninety-fifth percentile prompt runs up to about three times the mean, so
        # the mean is kept well inside the window; a prompt that does not fit is a
        # seeded defect, not an accident of the generator.
        mean_input = int(min(model["max_context_tokens"] * 0.18,
                             rng.triangular(180, 18000, 1200)))
        mean_output = int(rng.triangular(16, 2400, 240))
    rows = []
    for hour in range(HOURS_PER_DAY):
        shape = DIURNAL[hour] * rng.uniform(0.92, 1.08)
        inflate = rng.uniform(0.85, 1.15)
        rows.append({
            "hour_utc": hour,
            "requests_per_second": round(max(0.01, base_rps * shape), 4),
            "mean_input_tokens": max(8, int(mean_input * inflate)),
            "mean_output_tokens": max(1, int(mean_output * inflate)),
            "p95_input_tokens": max(8, int(mean_input * inflate * rng.uniform(1.6, 3.0))),
        })
    return rows


def build_deployment(rng: random.Random, index: int, scenario: str,
                     models: list[dict[str, Any]], accelerators: list[dict[str, Any]],
                     quantizations: dict[str, dict[str, Any]],
                     slo_classes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    big = [m for m in models if m["total_parameters"] > 90e9]
    small = [m for m in models if m["total_parameters"] < 10e9]
    indivisible = [m for m in models if m["kv_heads"] in (2, 4)]

    middling = [m for m in models if 10e9 <= m["total_parameters"] <= 90e9]
    if scenario == "WEIGHTS_TOO_BIG":
        model = rng.choice(big)
        accelerator = rng.choice([a for a in accelerators if a["hbm_gib"] <= 48])
    elif scenario == "KV_STARVED":
        # A model that fits, sharded as narrowly as it fits, against a very long prompt:
        # the weights are in, and there is nothing left for the keys.
        model = rng.choice(middling or models)
        accelerator = rng.choice([a for a in accelerators if 48 <= a["hbm_gib"] <= 141])
    elif scenario == "TP_COMMS_HEAVY":
        model = rng.choice(small)
        accelerator = rng.choice([a for a in accelerators if a["interconnect_gb_s"] <= 200])
    elif scenario == "TP_INDIVISIBLE":
        model = rng.choice(indivisible or models)
        accelerator = rng.choice(accelerators)
    elif scenario in ("MEMORY_BOUND", "UNDERUTILISED"):
        model = rng.choice(big if scenario == "MEMORY_BOUND" else models)
        accelerator = rng.choice([a for a in accelerators if a["hbm_gib"] >= 128])
    elif scenario == "COMPUTE_BOUND":
        model = rng.choice(small)
        accelerator = rng.choice([a for a in accelerators if a["hbm_gib"] >= 80])
    elif scenario == "QUANT_UNSUPPORTED":
        model = rng.choice(models)
        accelerator = rng.choice([a for a in accelerators if a["dense_tflop_s"]["fp8"] == 0])
    else:
        model = rng.choice(models)
        roomy = [a for a in accelerators
                 if model["total_parameters"] * 2.0
                 <= a["hbm_gib"] * GIB * 0.6 * a["accelerators_per_node"]]
        accelerator = rng.choice(roomy if roomy and rng.random() < 0.8 else accelerators)

    slo_class = {"TTFT_BREACH": "REALTIME", "TPOT_BREACH": "REALTIME",
                 "SPOF": rng.choice(["REALTIME", "INTERACTIVE"]),
                 "QUANT_QUALITY_RISK": rng.choice(["REALTIME", "INTERACTIVE"]),
                 "EXPENSIVE": "BATCH"}.get(scenario, rng.choice(list(slo_classes)))
    slo = slo_classes[slo_class]

    # ---- the numeric format, then the parallelism that makes it fit ---------
    if scenario == "QUANT_UNSUPPORTED":
        weight_quantization = "FP8"
    elif scenario == "QUANT_QUALITY_RISK":
        weight_quantization = rng.choice(["INT4", "FP4"])
    elif scenario in ("WEIGHTS_TOO_BIG", "KV_STARVED"):
        weight_quantization = rng.choice(["BF16", "BF16", "FP8"])
    else:
        weight_quantization = rng.choices(
            ["BF16", "FP8", "INT8", "INT4", "FP4"], weights=[44, 30, 14, 8, 4], k=1)[0]
    kv_quantization = ("INT4" if scenario == "FRAGMENTED" and rng.random() < 0.4
                       else rng.choices(["BF16", "FP8", "INT8", "INT4"],
                                        weights=[50, 31, 15, 4], k=1)[0])

    pipeline_parallel = (rng.choice([2, 4, 8]) if scenario == "PIPELINE_BUBBLE"
                         else rng.choices([1, 1, 1, 2, 4], weights=[60, 14, 10, 10, 6], k=1)[0])
    if scenario == "TP_CROSSES_NODE":
        tensor_parallel = accelerator["accelerators_per_node"] * rng.choice([2, 4])
    elif scenario == "TP_INDIVISIBLE":
        tensor_parallel = rng.choice([3, 6])
    elif scenario == "TP_COMMS_HEAVY":
        tensor_parallel = rng.choice([4, 8])
    elif scenario == "WEIGHTS_TOO_BIG":
        tensor_parallel = rng.choice([1, 2])
    elif scenario == "KV_STARVED":
        tensor_parallel = narrowest_tensor_parallel(
            model, accelerator, quantizations[weight_quantization], pipeline_parallel)
    else:
        tensor_parallel = fitting_tensor_parallel(
            rng, model, accelerator, quantizations[weight_quantization], pipeline_parallel)

    if scenario == "BATCH_OVER_MEMORY":
        max_num_seqs = rng.choice([512, 768, 1024, 2048])
    elif scenario == "COMPUTE_BOUND":
        max_num_seqs = rng.choice([384, 512, 768])
    elif scenario == "MEMORY_BOUND":
        max_num_seqs = rng.choice([1, 2, 4, 8])
    elif scenario == "TP_COMMS_HEAVY":
        max_num_seqs = rng.choice([256, 512, 768, 1024])
    else:
        max_num_seqs = rng.choice([8, 16, 32, 64, 128, 256])
    max_batch_tokens = rng.choice([512, 1024, 2048, 4096, 8192])
    if scenario == "TTFT_BREACH":
        max_batch_tokens = rng.choice([256, 512])
    paged_block_tokens = (rng.choice([128, 256]) if scenario == "FRAGMENTED"
                          else rng.choices([16, 32, 64, 128], weights=[58, 22, 14, 6], k=1)[0])

    spec_enabled = scenario in ("SPEC_DECODE_GOOD", "SPEC_DECODE_BAD") or rng.random() < 0.16
    if scenario == "SPEC_DECODE_GOOD":
        acceptance = round(rng.uniform(0.74, 0.9), 4)
        gamma = rng.choice([3, 4, 5])
    elif scenario == "SPEC_DECODE_BAD":
        acceptance = round(rng.uniform(0.12, 0.3), 4)
        gamma = rng.choice([4, 6, 8])
    else:
        acceptance = round(rng.uniform(0.35, 0.85), 4)
        gamma = rng.choice([2, 3, 4, 5])
    draft = rng.choice([m["model_id"] for m in small]) if spec_enabled else None

    if scenario == "OVERLOADED":
        base_rps = rng.uniform(25.0, 220.0)
        replicas = rng.choice([1, 2])
    elif scenario == "UNDERUTILISED":
        base_rps = rng.uniform(0.01, 0.3)
        replicas = rng.choice([4, 8, 16])
    elif scenario == "SPOF":
        base_rps = rng.uniform(0.5, 8.0)
        replicas = 1
    elif scenario == "EXPENSIVE":
        base_rps = rng.uniform(0.05, 0.6)
        replicas = rng.choice([4, 8])
    else:
        base_rps = rng.triangular(0.02, 14.0, 0.9)
        replicas = rng.choices([1, 2, 3, 4, 6, 8, 12], weights=[8, 26, 20, 20, 12, 10, 4],
                               k=1)[0]

    cost_target = float(slo["cost_target_per_mtok_usd"])
    if scenario == "EXPENSIVE":
        cost_target = round(cost_target * 0.25, 4)

    return {
        "deployment_id": f"DEP-{index + 200001}",
        "tenant": rng.choice(TENANTS),
        "region": rng.choice(REGIONS),
        "model_id": model["model_id"],
        "accelerator_id": accelerator["accelerator_id"],
        "tensor_parallel": tensor_parallel,
        "pipeline_parallel": pipeline_parallel,
        "replicas": replicas,
        "weight_quantization": weight_quantization,
        "kv_cache_quantization": kv_quantization,
        "max_num_seqs": max_num_seqs,
        "max_batch_tokens": max_batch_tokens,
        "paged_block_tokens": paged_block_tokens,
        "speculative_decoding": {
            "enabled": spec_enabled,
            "draft_model_id": draft,
            "gamma": gamma,
            "acceptance_rate": acceptance},
        "slo_class": slo_class,
        "cost_target_per_mtok_usd": cost_target,
        "hourly_traffic": build_traffic(rng, scenario, model, base_rps),
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    model_rows = build_models()
    accelerator_rows = build_accelerators()
    quantization_rows = build_quantizations()
    slo_rows = build_slo_classes()
    models = {m["model_id"]: m for m in model_rows}
    accelerators = {a["accelerator_id"]: a for a in accelerator_rows}
    quantizations = {q["quantization_id"]: q for q in quantization_rows}
    slo_classes = {s["slo_class"]: s for s in slo_rows}

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    deployments = []
    for index, scenario in enumerate(scenarios):
        deployments.append(build_deployment(rng, index, scenario, model_rows,
                                            accelerator_rows, quantizations, slo_classes))

    # ---- put the traffic where the scenario means it to be -----------------
    # A fleet is provisioned roughly to its load, so the load is scaled to the capacity
    # the configuration actually has rather than drawn blind. Scaling every hour by the
    # same factor leaves the shape of the day, and the busiest hour, exactly as they were.
    for deployment in deployments:
        model = models[deployment["model_id"]]
        accelerator = accelerators[deployment["accelerator_id"]]
        weight_q = quantizations[deployment["weight_quantization"]]
        kv_q = quantizations[deployment["kv_cache_quantization"]]
        slo = slo_classes[deployment["slo_class"]]
        peak = peak_hour(deployment)
        view = evaluate(model, accelerator, weight_q, kv_q, slo, deployment, peak)
        if view["batch"] <= 0 or view["step_total_seconds"] <= 0:
            continue
        capacity_rps = deployment["replicas"] * min(
            view["output_tokens_per_second"] / max(1.0, peak["mean_output_tokens"]),
            view["input_tokens_per_second"] / max(1.0, peak["mean_input_tokens"]))
        if capacity_rps <= 0:
            continue
        scenario = deployment["synthetic_scenario"]
        if scenario == "OVERLOADED":
            target = rng.uniform(1.25, 3.4)
        elif scenario in ("UNDERUTILISED", "EXPENSIVE"):
            target = rng.uniform(0.012, 0.095)
        elif scenario == "LOW_MFU":
            target = rng.uniform(0.14, 0.34)
        else:
            target = rng.uniform(0.20, 0.88)
        factor = capacity_rps * target / peak["requests_per_second"]
        for hour in deployment["hourly_traffic"]:
            hour["requests_per_second"] = round(
                max(0.0001, hour["requests_per_second"] * factor), 6)

    for deployment in deployments:
        model = models[deployment["model_id"]]
        accelerator = accelerators[deployment["accelerator_id"]]
        weight_q = quantizations[deployment["weight_quantization"]]
        kv_q = quantizations[deployment["kv_cache_quantization"]]
        slo = slo_classes[deployment["slo_class"]]
        peak = peak_hour(deployment)
        view = evaluate(model, accelerator, weight_q, kv_q, slo, deployment, peak)
        accelerators_total = view["shards"] * deployment["replicas"]
        day_cost = accelerators_total * float(accelerator["price_per_hour_usd"]) * 24.0
        tokens = daily_tokens(deployment)
        cost_per_mtok = day_cost / (tokens / 1e6) if tokens > 0 else math.inf
        deployment["synthetic_expected_flags"] = derive_flags(
            model, accelerator, weight_q, kv_q, slo, deployment, view, cost_per_mtok)

    platform = {
        "name": "Northwind model serving platform",
        "standard": "Roofline analysis (Williams, Waterman & Patterson); continuous batching "
                    "and paged attention (vLLM); chunked prefill (Sarathi-Serve); "
                    "speculative decoding (Leviathan et al.); model FLOPs utilisation "
                    "(PaLM).",
        "as_of_utc": iso_utc(anchor),
        "paged_attention_block_tokens": PAGED_BLOCK_TOKENS,
        "framework_overhead_fraction": FRAMEWORK_OVERHEAD_FRACTION,
        "activation_workspace_gib": ACTIVATION_WORKSPACE_GIB,
        "mfu_prefill": MFU_PREFILL,
        "mfu_decode": MFU_DECODE,
        "mfu_floor": MFU_FLOOR,
        "target_peak_utilisation": TARGET_PEAK_UTILISATION,
        "underutilised_floor": UNDERUTILISED_FLOOR,
        "comms_dominates_fraction": COMMS_DOMINATES_FRACTION,
        "pipeline_bubble_max_fraction": PIPELINE_BUBBLE_MAX_FRACTION,
        "fragmentation_waste_max_pct": FRAGMENTATION_WASTE_MAX_PCT,
        "speculative_decoding_min_speedup": SPEC_DECODE_MIN_SPEEDUP,
        "speculative_decoding_draft_cost_ratio": SPEC_DECODE_DRAFT_COST_RATIO,
        "pipeline_microbatch_seqs": PIPELINE_MICROBATCH_SEQS,
        "all_reduces_per_layer": ALL_REDUCES_PER_LAYER,
        "activation_bytes": ACTIVATION_BYTES,
        "hours_per_day": HOURS_PER_DAY,
        "notes": "Synthetic fleet. The architectures and the silicon are plausible and "
                 "internally consistent; the deployments and the traffic are invented.",
    }

    return {
        "platform": platform,
        "models": model_rows,
        "accelerators": accelerator_rows,
        "quantizations": quantization_rows,
        "slo_classes": slo_rows,
        "deployments": deployments,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, sane architectures."""
    models = {m["model_id"]: m for m in body["models"]}
    if len(models) != len(body["models"]):
        raise AssertionError("duplicate model_id")
    accelerators = {a["accelerator_id"] for a in body["accelerators"]}
    quantizations = {q["quantization_id"] for q in body["quantizations"]}
    slo_classes = {s["slo_class"] for s in body["slo_classes"]}
    for model in body["models"]:
        # The projection width and the residual stream are allowed to come apart --
        # several current architectures decouple them, and the parameter arithmetic
        # already treats them as separate dimensions.
        if model["head_dim"] not in (64, 128, 256):
            raise AssertionError(f"{model['model_id']}: an implausible head dimension")
        if model["hidden_size"] % 128 != 0:
            raise AssertionError(f"{model['model_id']}: an implausible residual width")
        if model["kv_heads"] > model["attention_heads"]:
            raise AssertionError(f"{model['model_id']}: more key-value heads than query heads")
        if model["attention_heads"] % model["kv_heads"] != 0:
            raise AssertionError(f"{model['model_id']}: query heads do not group evenly")
        if model["active_parameters"] > model["total_parameters"]:
            raise AssertionError(f"{model['model_id']}: more active than resident parameters")
        if model["num_experts"] and model["active_experts"] > model["num_experts"]:
            raise AssertionError(f"{model['model_id']}: more experts active than exist")
    seen = set()
    for deployment in body["deployments"]:
        did = deployment["deployment_id"]
        if did in seen:
            raise AssertionError(f"duplicate deployment_id {did}")
        seen.add(did)
        if deployment["model_id"] not in models:
            raise AssertionError(f"{did}: unknown model")
        if deployment["accelerator_id"] not in accelerators:
            raise AssertionError(f"{did}: unknown accelerator")
        if deployment["weight_quantization"] not in quantizations:
            raise AssertionError(f"{did}: unknown weight quantization")
        if deployment["kv_cache_quantization"] not in quantizations:
            raise AssertionError(f"{did}: unknown key-value quantization")
        if deployment["slo_class"] not in slo_classes:
            raise AssertionError(f"{did}: unknown service class")
        if deployment["paged_block_tokens"] <= 0:
            raise AssertionError(f"{did}: a non-positive paged block size")
        if len(deployment["hourly_traffic"]) != HOURS_PER_DAY:
            raise AssertionError(f"{did}: the traffic profile is not a whole day")
        hours = [h["hour_utc"] for h in deployment["hourly_traffic"]]
        if hours != list(range(HOURS_PER_DAY)):
            raise AssertionError(f"{did}: the hours are not in order")
        for hour in deployment["hourly_traffic"]:
            if hour["p95_input_tokens"] < hour["mean_input_tokens"]:
                raise AssertionError(f"{did}: a p95 prompt shorter than the mean")
            if hour["requests_per_second"] <= 0:
                raise AssertionError(f"{did}: a non-positive request rate")
        spec = deployment["speculative_decoding"]
        if spec["enabled"] and spec["draft_model_id"] not in models:
            raise AssertionError(f"{did}: unknown draft model")
        if not 0.0 < spec["acceptance_rate"] < 1.0:
            raise AssertionError(f"{did}: an acceptance rate outside the open unit interval")
        for field in ("tensor_parallel", "pipeline_parallel", "replicas", "max_num_seqs",
                      "max_batch_tokens"):
            if deployment[field] <= 0:
                raise AssertionError(f"{did}: {field} is not positive")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "inference_fleet", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["deployments"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Synthetic serving fleet. Parameter counts are computed "
                                  "from the architectures; the silicon figures are plausible "
                                  "and internally consistent."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    deployments = payload["deployments"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for deployment in deployments:
        scenarios[deployment["synthetic_scenario"]] = \
            scenarios.get(deployment["synthetic_scenario"], 0) + 1
        for flag in deployment["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    accelerators = sum(d["tensor_parallel"] * d["pipeline_parallel"] * d["replicas"]
                       for d in deployments)
    tokens = sum(daily_tokens(d) for d in deployments)
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{len(deployments)} deployments over {len(payload['models'])} models and "
            f"{len(payload['accelerators'])} accelerator types; {accelerators:,} accelerators; "
            f"{tokens / 1e9:,.1f} billion tokens a day"]


# --------------------------------------------------------------------------- #
# Shared generator utilities                                                  #
# --------------------------------------------------------------------------- #
def iso_utc(dt: datetime) -> str:
    """ISO-8601 UTC with a trailing Z and whole seconds."""
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def dec(value: float | int | str | Decimal, places: str = "0.01") -> Decimal:
    """Exact decimal rounded half-up (monetary and measured values are stored as strings)."""
    return Decimal(str(value)).quantize(Decimal(places), rounding=ROUND_HALF_UP)


def offset_point(rng: random.Random, lat: float, lon: float, max_km: float) -> tuple[float, float]:
    """Uniform random point within max_km of (lat, lon), 6 decimal places (~0.11 m)."""
    r = math.sqrt(rng.random()) * max_km
    theta = rng.uniform(0, 2 * math.pi)
    return (round(lat + (r / 111.32) * math.cos(theta), 6),
            round(lon + (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(theta), 6))


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    """Write JSON via temp file + fsync + rename so readers never see a partial file."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".dataset-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def parse_anchor(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc).replace(microsecond=0)
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Generate {DATASET_FILENAME}.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help=f"records to generate (default {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for reproducible output")
    parser.add_argument("--output", default=DATASET_FILENAME, help="output JSON path")
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor time (default: now)")
    args = parser.parse_args(argv)
    if args.count <= 0:
        parser.error("--count must be positive")
    anchor = parse_anchor(args.anchor)
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    print(f"Wrote {payload['metadata']['record_count']} records to {args.output} "
          f"(seed={args.seed}, anchor={iso_utc(anchor)})")
    for line in summarize(payload):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
