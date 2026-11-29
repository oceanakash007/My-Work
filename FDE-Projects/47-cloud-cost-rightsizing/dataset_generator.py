#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``cloud_resources.json`` for the Cloud Cost Anomaly Detection &
Rightsizing service.

Sections
--------
* ``billing_period``: the window, the currency and the FOCUS columns the
  dataset speaks (BilledCost, EffectiveCost, ChargeCategory, amortisation).
* ``accounts``: 9 accounts across 3 business units, with their environment and
  the team that owns them.
* ``services``: the service catalogue with the charge categories each one can
  raise.
* ``regions``: 6 regions with their rate multiplier and carbon intensity.
* ``instance_families``: 7 compute families with their generation, the price
  per vCPU-hour and the sizes in the family, so a size's on-demand rate is its
  units times the family rate.
* ``storage_types``: block and object storage with the price per gibibyte-month
  and the provisioned IOPS and throughput charges.
* ``commitment_terms``: 1-year and 3-year terms at no-upfront, partial-upfront
  and all-upfront, with their discount off on demand.
* ``existing_commitments``: what the organisation has already bought, with the
  hours it is actually using.
* ``tag_policy``: the tags the organisation requires and the shared-cost rule
  for resources no team owns.
* ``resources``: the 500 resource records (the record set), each with its
  configuration, a 30-day daily cost and utilisation series, and the window
  percentiles the rightsizing rules read.

Seeded scenarios (``synthetic_scenario``): CLEAN, IDLE_RESOURCE, OVERSIZED,
OVERPROVISIONED_STORAGE, UNATTACHED_VOLUME, ZOMBIE_LOAD_BALANCER,
OLD_GENERATION, COST_SPIKE, COST_STEP_CHANGE, COST_DRIFT, UNTAGGED,
COMMITMENT_UNDERUSED, BURSTY_DO_NOT_DOWNSIZE (ground truth for tests; the
service never reads these fields).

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
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "cloud_resources.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 472026
SCHEMA_VERSION = "1.0.0"

WINDOW_DAYS = 30
CURRENCY = "USD"
HOURS_PER_MONTH = 730

# Rightsizing guard rails.
IDLE_CPU_CEILING_PCT = 5.0
IDLE_NETWORK_CEILING_GB = 1.0
HEADROOM_PCT = 25.0            # a downsize must leave this much room above the p95
BURSTY_P99_FLOOR_PCT = 85.0    # a resource whose p99 is up here is never downsized
MIN_OBSERVATION_DAYS = 14
STORAGE_USED_FLOOR_PCT = 50.0
IOPS_USED_FLOOR_PCT = 40.0

# Anomaly detection.
MAD_Z_THRESHOLD = 4.0
SPIKE_MIN_CHANGE_PCT = 60.0
STEP_VS_DRIFT_SSE_RATIO = 0.80
CUSUM_K = 0.5
CUSUM_H = 5.0
DRIFT_MIN_CHANGE_PCT = 25.0
DRIFT_MIN_T = 3.0
STEP_MIN_CHANGE_PCT = 20.0

# family, generation, current, price per vCPU-hour, memory per vCPU, successor
FAMILIES = [
    ("gp-5", 5, True, 0.0412, 4.0, None),
    ("gp-4", 4, False, 0.0488, 4.0, "gp-5"),
    ("gp-3", 3, False, 0.0566, 4.0, "gp-5"),
    ("cpu-5", 5, True, 0.0367, 2.0, None),
    ("cpu-4", 4, False, 0.0431, 2.0, "cpu-5"),
    ("mem-5", 5, True, 0.0548, 8.0, None),
    ("mem-4", 4, False, 0.0629, 8.0, "mem-5"),
]
SIZES = [("small", 2), ("medium", 4), ("large", 8), ("xlarge", 16), ("2xlarge", 32),
         ("4xlarge", 64)]

# type, kind, price per GiB-month, IOPS price, throughput price
STORAGE_TYPES = [
    ("block-ssd-gp", "BLOCK_STORAGE", 0.088, 0.0, 0.0),
    ("block-ssd-io", "BLOCK_STORAGE", 0.136, 0.0652, 0.0412),
    ("block-hdd-cold", "BLOCK_STORAGE", 0.0152, 0.0, 0.0),
    ("object-standard", "OBJECT_STORAGE", 0.0234, 0.0, 0.0),
    ("object-infrequent", "OBJECT_STORAGE", 0.0128, 0.0, 0.0),
]

REGIONS = [("rg-east-1", 1.00, 348.0), ("rg-east-2", 0.97, 402.0), ("rg-west-1", 1.06, 212.0),
           ("rg-west-2", 1.02, 118.0), ("rg-eu-1", 1.11, 264.0), ("rg-ap-1", 1.14, 521.0)]

SERVICES = [
    ("compute", "Virtual machines", ["COMPUTE"]),
    ("managed-db", "Managed relational database", ["DATABASE"]),
    ("block-store", "Block storage volumes", ["BLOCK_STORAGE"]),
    ("object-store", "Object storage buckets", ["OBJECT_STORAGE"]),
    ("load-balancer", "Application load balancers", ["NETWORK"]),
    ("nat-gateway", "NAT gateways", ["NETWORK"]),
    ("kubernetes", "Managed Kubernetes node groups", ["COMPUTE"]),
    ("functions", "Serverless functions", ["COMPUTE"]),
]

BUSINESS_UNITS = ["platform", "retail", "analytics"]
ENVIRONMENTS = ["prod", "staging", "dev"]
TEAMS = ["checkout", "identity", "search", "payments", "ingest", "ml-training", "web", "billing",
         "observability", "data-platform"]
REQUIRED_TAGS = ["cost_centre", "team", "environment", "application"]
APPLICATIONS = ["storefront", "ledger", "recommender", "warehouse", "gateway", "notifier",
                "reporting", "catalogue"]

COMMITMENT_TERMS = [
    ("1yr-no-upfront", 1, "NO_UPFRONT", 0.28, 0.0),
    ("1yr-partial-upfront", 1, "PARTIAL_UPFRONT", 0.32, 0.5),
    ("1yr-all-upfront", 1, "ALL_UPFRONT", 0.35, 1.0),
    ("3yr-no-upfront", 3, "NO_UPFRONT", 0.45, 0.0),
    ("3yr-partial-upfront", 3, "PARTIAL_UPFRONT", 0.52, 0.5),
    ("3yr-all-upfront", 3, "ALL_UPFRONT", 0.57, 1.0),
]

SCENARIO_WEIGHTS = [
    ("CLEAN", 34), ("IDLE_RESOURCE", 8), ("OVERSIZED", 9), ("OVERPROVISIONED_STORAGE", 6),
    ("UNATTACHED_VOLUME", 5), ("ZOMBIE_LOAD_BALANCER", 4), ("OLD_GENERATION", 7),
    ("COST_SPIKE", 6), ("COST_STEP_CHANGE", 6), ("COST_DRIFT", 5), ("UNTAGGED", 5),
    ("COMMITMENT_UNDERUSED", 2), ("BURSTY_DO_NOT_DOWNSIZE", 8),
]


# --------------------------------------------------------------------------- #
# Shared arithmetic (mirrors the service; the service never imports this)      #
# --------------------------------------------------------------------------- #
def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def scenario_list(count: int) -> list:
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


def family_of(name: str) -> tuple:
    return next(f for f in FAMILIES if f[0] == name)


def on_demand_rate(family: str, size: str, region_multiplier: float) -> float:
    units = dict(SIZES)[size]
    return family_of(family)[3] * units * region_multiplier


# --------------------------------------------------------------------------- #
# Record construction                                                          #
# --------------------------------------------------------------------------- #
def hourly_cpu(rng: random.Random, shape: str, base: float, spikiness: float) -> list[float]:
    """One day of hourly CPU, with a working-hours shape and the requested spikiness."""
    out = []
    for hour in range(24):
        diurnal = 0.45 + 0.75 * math.exp(-((hour - 14) ** 2) / 36.0)
        value = base * diurnal * rng.uniform(0.85, 1.15)
        if shape == "BURSTY" and rng.random() < spikiness:
            value = min(99.0, value + rng.uniform(55.0, 92.0))
        elif shape == "FLAT":
            value = base * rng.uniform(0.92, 1.08)
        out.append(max(0.0, min(100.0, value)))
    return out


def build_resource(rng: random.Random, index: int, scenario: str, start: date,
                   accounts: list, region_rate: dict) -> dict:
    expected: list[str] = []
    account = rng.choice(accounts)
    region = rng.choice(REGIONS)
    region_multiplier = region[1]

    kind_weights = {"COMPUTE": 34, "DATABASE": 12, "BLOCK_STORAGE": 18, "OBJECT_STORAGE": 10,
                    "LOAD_BALANCER": 8, "NAT_GATEWAY": 5, "K8S_NODEGROUP": 9, "FUNCTION": 4}
    if scenario in ("IDLE_RESOURCE", "OVERSIZED", "OLD_GENERATION", "BURSTY_DO_NOT_DOWNSIZE"):
        kind = rng.choices(["COMPUTE", "DATABASE", "K8S_NODEGROUP"], weights=[6, 2, 2], k=1)[0]
    elif scenario in ("OVERPROVISIONED_STORAGE", "UNATTACHED_VOLUME"):
        kind = "BLOCK_STORAGE"
    elif scenario == "ZOMBIE_LOAD_BALANCER":
        kind = "LOAD_BALANCER"
    else:
        kind = rng.choices(list(kind_weights), weights=list(kind_weights.values()), k=1)[0]

    service = {"COMPUTE": "compute", "DATABASE": "managed-db", "BLOCK_STORAGE": "block-store",
               "OBJECT_STORAGE": "object-store", "LOAD_BALANCER": "load-balancer",
               "NAT_GATEWAY": "nat-gateway", "K8S_NODEGROUP": "kubernetes",
               "FUNCTION": "functions"}[kind]

    compute = kind in ("COMPUTE", "DATABASE", "K8S_NODEGROUP")
    storage = kind in ("BLOCK_STORAGE", "OBJECT_STORAGE")

    family = None
    size = None
    vcpu = 0
    memory_gb = 0.0
    hourly_rate = 0.0
    node_count = 1
    if compute:
        if scenario == "OLD_GENERATION":
            family = rng.choice([f[0] for f in FAMILIES if not f[2]])
            expected.append("OLD_GENERATION")
        else:
            family = rng.choice([f[0] for f in FAMILIES if f[2]])
        if scenario == "OVERSIZED":
            # There has to be a smaller size to move to, or there is nothing to recommend.
            size = rng.choices([s[0] for s in SIZES[1:]], weights=[26, 24, 22, 18, 10], k=1)[0]
        else:
            size = rng.choices([s[0] for s in SIZES], weights=[18, 24, 22, 18, 12, 6], k=1)[0]
        vcpu = dict(SIZES)[size]
        memory_gb = vcpu * family_of(family)[4]
        hourly_rate = on_demand_rate(family, size, region_multiplier)
        node_count = rng.randint(2, 9) if kind == "K8S_NODEGROUP" else 1

    storage_type = None
    allocated_gb = 0
    used_gb = 0
    provisioned_iops = 0
    attached = True
    if storage:
        storage_type = rng.choice([s for s in STORAGE_TYPES
                                   if s[1] == ("BLOCK_STORAGE" if kind == "BLOCK_STORAGE"
                                               else "OBJECT_STORAGE")])
        allocated_gb = int(rng.triangular(80, 6000, 700))
        if scenario == "OVERPROVISIONED_STORAGE":
            used_gb = int(allocated_gb * rng.uniform(0.04, 0.28))
            expected.append("OVERPROVISIONED_STORAGE")
        else:
            used_gb = int(allocated_gb * rng.uniform(0.62, 0.95))
        if storage_type[3] > 0:
            provisioned_iops = int(rng.choice([3000, 6000, 12000, 20000]))
        if scenario == "UNATTACHED_VOLUME":
            attached = False
            expected.append("UNATTACHED_VOLUME")

    target_count = 0
    if kind == "LOAD_BALANCER":
        target_count = 0 if scenario == "ZOMBIE_LOAD_BALANCER" else rng.randint(2, 24)
        if scenario == "ZOMBIE_LOAD_BALANCER":
            expected.append("ZOMBIE_LOAD_BALANCER")

    # ----- utilisation shape --------------------------------------------------
    if scenario == "IDLE_RESOURCE":
        shape, base, spikiness = "FLAT", rng.uniform(0.2, 3.0), 0.0
        expected.append("IDLE_RESOURCE")
    elif scenario == "OVERSIZED":
        shape, base, spikiness = "DIURNAL", rng.uniform(6.0, 13.0), 0.0
        expected.append("OVERSIZED")
    elif scenario == "BURSTY_DO_NOT_DOWNSIZE":
        shape, base, spikiness = "BURSTY", rng.uniform(5.0, 12.0), rng.uniform(0.05, 0.12)
    else:
        shape, base, spikiness = "DIURNAL", rng.uniform(26.0, 62.0), 0.0

    # ----- the daily series ----------------------------------------------------
    running_hours_per_day = 24
    stopped = compute and scenario == "CLEAN" and rng.random() < 0.04
    if stopped:
        running_hours_per_day = 0

    base_daily_cost = 0.0
    if compute:
        base_daily_cost = hourly_rate * node_count * 24
    elif storage:
        base_daily_cost = (allocated_gb * storage_type[2] / HOURS_PER_MONTH * 24
                           + provisioned_iops * storage_type[3] / HOURS_PER_MONTH * 24)
    elif kind == "LOAD_BALANCER":
        base_daily_cost = rng.uniform(0.62, 1.40) * region_multiplier * 24
    elif kind == "NAT_GATEWAY":
        base_daily_cost = rng.uniform(0.045, 0.085) * region_multiplier * 24
    else:
        base_daily_cost = rng.uniform(0.8, 24.0)

    spike_day = None
    step_day = None
    drift_factor = 1.0
    if scenario == "COST_SPIKE":
        spike_day = rng.randint(8, WINDOW_DAYS - 4)
        expected.append("COST_SPIKE")
    elif scenario == "COST_STEP_CHANGE":
        step_day = rng.randint(10, WINDOW_DAYS - 8)
        expected.append("COST_STEP_CHANGE")
    elif scenario == "COST_DRIFT":
        drift_factor = rng.uniform(1.6, 2.4)
        expected.append("COST_DRIFT")

    daily = []
    all_cpu: list[float] = []
    all_mem: list[float] = []
    step_multiplier = rng.uniform(1.45, 2.3)
    for day in range(WINDOW_DAYS):
        point = start + timedelta(days=day)
        weekend = point.weekday() >= 5
        weekday_factor = 0.62 if weekend else 1.0
        cost = base_daily_cost
        if spike_day is not None and day == spike_day:
            cost *= rng.uniform(3.2, 6.5)
        if step_day is not None and day >= step_day:
            cost *= step_multiplier
        if drift_factor > 1.0:
            cost *= 1.0 + (drift_factor - 1.0) * (day / (WINDOW_DAYS - 1))
        # Storage and network costs follow the weekly cycle; a reserved instance does not.
        if kind in ("LOAD_BALANCER", "NAT_GATEWAY", "FUNCTION", "OBJECT_STORAGE"):
            cost *= weekday_factor
        cost *= rng.uniform(0.985, 1.015)

        hours = running_hours_per_day
        if compute and not stopped:
            cpu = hourly_cpu(rng, shape, base * (weekday_factor if not weekend else 0.55),
                             spikiness)
            if step_day is not None and day >= step_day:
                cpu = [min(100.0, v * 1.3) for v in cpu]
            all_cpu.extend(cpu)
            memory = [min(100.0, v * rng.uniform(0.9, 1.5) + rng.uniform(8, 22)) for v in cpu]
            all_mem.extend(memory)
            day_cpu_p95 = percentile(cpu, 0.95)
            day_cpu_p50 = percentile(cpu, 0.50)
            day_mem_p95 = percentile(memory, 0.95)
        else:
            day_cpu_p95 = day_cpu_p50 = day_mem_p95 = 0.0
        daily.append({
            "date": point.isoformat(),
            "billed_cost": str(dec(cost, "0.0001")),
            "running_hours": hours,
            "cpu_p50_pct": round(day_cpu_p50, 3),
            "cpu_p95_pct": round(day_cpu_p95, 3),
            "memory_p95_pct": round(day_mem_p95, 3),
            "network_gb": round(rng.uniform(0.0, 0.4) if scenario == "IDLE_RESOURCE"
                                else rng.uniform(0.5, 240.0) * weekday_factor, 4),
            "disk_iops_p95": int(rng.uniform(*((0.0, provisioned_iops * 0.30)
                                               if scenario == "OVERPROVISIONED_STORAGE"
                                               else (provisioned_iops * 0.55,
                                                     provisioned_iops * 0.95))))
            if provisioned_iops else int(rng.uniform(0, 2400)),
        })

    window = {
        "cpu_p50_pct": round(percentile(all_cpu, 0.50), 3) if all_cpu else 0.0,
        "cpu_p95_pct": round(percentile(all_cpu, 0.95), 3) if all_cpu else 0.0,
        "cpu_p99_pct": round(percentile(all_cpu, 0.99), 3) if all_cpu else 0.0,
        "cpu_max_pct": round(max(all_cpu), 3) if all_cpu else 0.0,
        "memory_p95_pct": round(percentile(all_mem, 0.95), 3) if all_mem else 0.0,
        "memory_max_pct": round(max(all_mem), 3) if all_mem else 0.0,
        "observation_days": WINDOW_DAYS,
        "duty_cycle_pct": round(100.0 * sum(1 for v in all_cpu if v > 1.0) / len(all_cpu), 3)
        if all_cpu else 0.0,
    }

    tags = {"cost_centre": f"CC-{rng.randint(1000, 9999)}", "team": rng.choice(TEAMS),
            "environment": account["environment"], "application": rng.choice(APPLICATIONS)}
    if scenario == "UNTAGGED":
        for key in rng.sample(REQUIRED_TAGS, k=rng.randint(1, 3)):
            tags.pop(key, None)
        expected.append("UNTAGGED")

    return {
        "resource_id": f"RES-{index + 100001}",
        "name": f"{rng.choice(APPLICATIONS)}-{kind.lower().replace('_', '-')}-{index + 1:04d}",
        "account_id": account["account_id"],
        "service": service,
        "charge_category": "USAGE",
        "kind": kind,
        "region": region[0],
        "availability_zone": f"{region[0]}{rng.choice('abc')}",
        "instance_family": family,
        "instance_size": size,
        "vcpu": vcpu,
        "memory_gb": round(memory_gb, 2),
        "node_count": node_count,
        "on_demand_hourly_rate": str(dec(hourly_rate, "0.000001")) if compute else "0.000000",
        "storage_type": storage_type[0] if storage_type else None,
        "allocated_gb": allocated_gb,
        "used_gb": used_gb,
        "provisioned_iops": provisioned_iops,
        "attached": attached,
        "load_balancer_target_count": target_count,
        "stopped": stopped,
        "tags": dict(sorted(tags.items())),
        "window": window,
        "daily": daily,
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": sorted(set(expected)),
    }


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    end = anchor.date()
    start = end - timedelta(days=WINDOW_DAYS - 1)

    accounts = []
    for index in range(9):
        unit = BUSINESS_UNITS[index % len(BUSINESS_UNITS)]
        environment = ENVIRONMENTS[index // len(BUSINESS_UNITS)]
        accounts.append({"account_id": f"acct-{index + 1:03d}",
                         "name": f"{unit}-{environment}",
                         "business_unit": unit, "environment": environment,
                         "owning_team": TEAMS[index % len(TEAMS)]})

    region_rate = {r[0]: r[1] for r in REGIONS}
    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    resources = [build_resource(rng, index, scenario, start, accounts, region_rate)
                 for index, scenario in enumerate(scenarios)]

    # Existing commitments, one of which is deliberately under-used.
    commitments = []
    underused_count = sum(1 for s in scenarios if s == "COMMITMENT_UNDERUSED")
    for index in range(6):
        term = rng.choice(COMMITMENT_TERMS)
        family = rng.choice([f[0] for f in FAMILIES if f[2]])
        committed = round(rng.uniform(1.2, 9.5), 4)
        used = committed * (rng.uniform(0.34, 0.62) if index < max(1, underused_count // 4)
                            else rng.uniform(0.88, 0.99))
        commitments.append({
            "commitment_id": f"CMT-{index + 1001}",
            "term": term[0], "term_years": term[1], "payment_option": term[2],
            "instance_family": family,
            "committed_hourly_spend": str(dec(committed, "0.0001")),
            "used_hourly_spend": str(dec(used, "0.0001")),
            "utilisation_pct": round(used / committed * 100.0, 3),
            "start_date": (start - timedelta(days=rng.randint(30, 400))).isoformat(),
            "end_date": (start + timedelta(days=365 * term[1] - rng.randint(10, 300))).isoformat(),
            "upfront_paid": str(dec(committed * HOURS_PER_MONTH * 12 * term[1] * term[4], "0.01")),
        })

    return {
        "billing_period": {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "days": WINDOW_DAYS,
            "currency": CURRENCY,
            "hours_per_month": HOURS_PER_MONTH,
            "focus_columns": ["BilledCost", "EffectiveCost", "ChargeCategory", "ServiceName",
                              "ResourceId", "RegionId", "SubAccountId", "CommitmentDiscountId"],
            "amortisation": "Commitment purchases are amortised daily across the term; BilledCost "
                            "is what the invoice says and EffectiveCost is what the usage really "
                            "costs once the commitment is spread.",
            "standard": "FinOps Foundation framework; FOCUS 1.0 billing-data vocabulary.",
        },
        "accounts": accounts,
        "services": [{"service": s[0], "name": s[1], "charge_categories": s[2]} for s in SERVICES],
        "regions": [{"region": r[0], "rate_multiplier": r[1], "carbon_g_per_kwh": r[2]}
                    for r in REGIONS],
        "instance_families": [{"family": f[0], "generation": f[1], "current_generation": f[2],
                               "price_per_vcpu_hour": str(dec(f[3], "0.000001")),
                               "memory_gb_per_vcpu": f[4], "successor_family": f[5],
                               "sizes": [{"size": s[0], "vcpu": s[1]} for s in SIZES]}
                              for f in FAMILIES],
        "storage_types": [{"storage_type": s[0], "kind": s[1],
                           "price_per_gib_month": str(dec(s[2], "0.000001")),
                           "price_per_provisioned_iops_month": str(dec(s[3], "0.000001")),
                           "price_per_provisioned_mibps_month": str(dec(s[4], "0.000001"))}
                          for s in STORAGE_TYPES],
        "commitment_terms": [{"term": t[0], "term_years": t[1], "payment_option": t[2],
                              "discount_off_on_demand": t[3], "upfront_share": t[4]}
                             for t in COMMITMENT_TERMS],
        "existing_commitments": commitments,
        "tag_policy": {
            "required_tags": REQUIRED_TAGS,
            "shared_cost_allocation": "PROPORTIONAL",
            "allocation_note": "Untagged and shared resources are allocated to the teams in "
                               "proportion to their tagged spend; an even split is reported "
                               "beside it so the two can be compared.",
        },
        "rightsizing_policy": {
            "idle_cpu_ceiling_pct": IDLE_CPU_CEILING_PCT,
            "idle_network_ceiling_gb": IDLE_NETWORK_CEILING_GB,
            "headroom_pct": HEADROOM_PCT,
            "bursty_p99_floor_pct": BURSTY_P99_FLOOR_PCT,
            "minimum_observation_days": MIN_OBSERVATION_DAYS,
            "storage_used_floor_pct": STORAGE_USED_FLOOR_PCT,
            "iops_used_floor_pct": IOPS_USED_FLOOR_PCT,
            "note": "Rightsizing sizes to a high percentile with headroom, never to the mean, and "
                    "never downsizes a resource whose p99 is near the ceiling.",
        },
        "anomaly_policy": {
            "mad_z_threshold": MAD_Z_THRESHOLD,
            "spike_min_change_pct": SPIKE_MIN_CHANGE_PCT,
            "step_vs_drift_sse_ratio": STEP_VS_DRIFT_SSE_RATIO,
            "cusum_k": CUSUM_K,
            "cusum_h": CUSUM_H,
            "step_min_change_pct": STEP_MIN_CHANGE_PCT,
            "drift_min_change_pct": DRIFT_MIN_CHANGE_PCT,
            "drift_min_t_statistic": DRIFT_MIN_T,
            "note": "The baseline respects the weekly cycle: a weekday is compared with weekdays "
                    "and a weekend day with weekend days.",
        },
        "resources": resources,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative amounts."""
    resources = body["resources"]
    ids = {r["resource_id"] for r in resources}
    if len(ids) != len(resources):
        raise AssertionError("duplicate resource_id")
    accounts = {a["account_id"] for a in body["accounts"]}
    services = {s["service"] for s in body["services"]}
    regions = {r["region"] for r in body["regions"]}
    families = {f["family"] for f in body["instance_families"]}
    storage = {s["storage_type"] for s in body["storage_types"]}
    days = body["billing_period"]["days"]
    for resource in resources:
        rid = resource["resource_id"]
        if resource["account_id"] not in accounts:
            raise AssertionError(f"{rid}: unknown account")
        if resource["service"] not in services:
            raise AssertionError(f"{rid}: unknown service")
        if resource["region"] not in regions:
            raise AssertionError(f"{rid}: unknown region")
        if resource["instance_family"] is not None and resource["instance_family"] not in families:
            raise AssertionError(f"{rid}: unknown instance family")
        if resource["storage_type"] is not None and resource["storage_type"] not in storage:
            raise AssertionError(f"{rid}: unknown storage type")
        if len(resource["daily"]) != days:
            raise AssertionError(f"{rid}: the daily series is not {days} days long")
        if any(Decimal(d["billed_cost"]) < 0 for d in resource["daily"]):
            raise AssertionError(f"{rid}: negative cost")
        if resource["used_gb"] > resource["allocated_gb"]:
            raise AssertionError(f"{rid}: more storage used than allocated")
        if resource["window"]["cpu_p95_pct"] > resource["window"]["cpu_p99_pct"] + 1e-6:
            raise AssertionError(f"{rid}: the p95 exceeds the p99")
        if resource["window"]["cpu_p99_pct"] > resource["window"]["cpu_max_pct"] + 1e-6:
            raise AssertionError(f"{rid}: the p99 exceeds the maximum")
        dates = [d["date"] for d in resource["daily"]]
        if dates != sorted(dates):
            raise AssertionError(f"{rid}: the daily series is out of order")
    for commitment in body["existing_commitments"]:
        if Decimal(commitment["used_hourly_spend"]) > Decimal(commitment["committed_hourly_spend"]):
            raise AssertionError(f"{commitment['commitment_id']}: uses more than it committed")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "cloud_resources", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["resources"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "window_days": WINDOW_DAYS, "currency": CURRENCY,
                         "notes": "Synthetic, vendor-neutral cloud estate. Money is carried as "
                                  "decimal strings; utilisation is a percentage."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    resources = payload["resources"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for resource in resources:
        scenarios[resource["synthetic_scenario"]] = scenarios.get(resource["synthetic_scenario"],
                                                                   0) + 1
        for flag in resource["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    spend = sum(Decimal(d["billed_cost"]) for r in resources for d in r["daily"])
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{WINDOW_DAYS}-day billed spend {dec(spend)} {CURRENCY} over "
            f"{len(resources)} resources"]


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
