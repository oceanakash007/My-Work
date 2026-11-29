#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``privacy_ledger.json`` for the Differential Privacy Budget &
Federated Learning Accounting service.

Sections
--------
* ``policy``: the organisation's privacy policy -- the Renyi orders the
  accountant is evaluated on, the target delta, the per-domain epsilon
  budgets, the anonymity thresholds, the utility floors and the
  secure-aggregation tolerance.
* ``mechanisms``: 16 mechanisms with the norm each measures sensitivity in,
  whether it is pure or approximate, whether it admits a Renyi curve, and
  what it is for.
* ``datasets``: 60 source datasets with their subject counts, how many
  records a single subject can contribute, their quasi-identifiers, their
  sensitive attribute, their retention and their epsilon budget.
* ``analysts``: 48 analysts with the domains they are approved for.
* ``federated_jobs``: 36 federated training jobs with their client
  populations, cohort sizes, dropout rates and secure-aggregation thresholds.
* ``releases``: the 4,500 releases (the record set) -- queries, publications
  and training runs -- each with its mechanism, its noise scale, its declared
  sensitivity, its cohort and the equivalence classes it would publish.

Seeded scenarios (``synthetic_scenario``): CLEAN, UNDER_NOISED, DELTA_TOO_BIG,
PURE_WITH_DELTA, NORM_MISMATCH, UNBOUNDED_SUM, GROUP_PRIVACY_IGNORED,
BUDGET_DRAIN, SMALL_COHORT, K_ANON_FAIL, L_DIVERSITY_FAIL,
ATTRIBUTE_DISCLOSURE, UTILITY_POOR, NOISE_SWAMPS, SELECTION_MISUSE,
FAKE_AMPLIFICATION, SECAGG_FRAGILE, TINY_COHORT_FEDERATED, NO_CLIPPING,
NARROW_ORDER_GRID, UNAPPROVED_ANALYST, RETENTION_LAPSED (ground truth for
tests; the service never reads these fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived by running the same accountant over the record's own numbers.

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
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "privacy_ledger.json"
DEFAULT_COUNT = 4500
DEFAULT_SEED = 512026
SCHEMA_VERSION = "1.0.0"

DATASET_COUNT = 220
ANALYST_COUNT = 48
FEDERATED_JOB_COUNT = 36

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
# Integer Renyi orders: the subsampled-Gaussian bound is only defined on them. The grid
# has to reach high, because a well-noised one-shot release finds its best order in the
# hundreds; a long training run finds it in single figures.
RDP_ORDERS = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256,
              384, 512, 768, 1024]
# The binomial bound costs a term per order and overflows well before the top of the grid.
# Above this the plain Gaussian curve is used, which is always a valid upper bound because
# subsampling can only reduce the divergence.
SUBSAMPLED_ORDER_CAP = 64
TARGET_DELTA = 1e-6
DELTA_SUBJECT_MULTIPLE = 10.0     # delta must be below 1 / (multiple x subjects)
BUDGET_AT_RISK_PCT = 20.0
MIN_COHORT_SIZE = 25
K_ANONYMITY_MIN = 5
K_ANONYMITY_MIN_HEALTH = 10
L_DIVERSITY_MIN = 3
ATTRIBUTE_DISCLOSURE_MAX_SHARE = 0.80
SECURE_AGGREGATION_FAILURE_TOLERANCE = 1e-3
FEDERATED_MIN_COHORT = 50
NOISE_SWAMPS_RELATIVE_ERROR = 1.0
# Going outside the grid is only worth reporting when it would save a material
# share of the budget; every curve improves a little past its edge.
RDP_GRID_SLACK_PCT = 5.0

# Relative-error ceilings by what the release is for.
UTILITY_CEILING_BY_QUERY = {
    "COUNT": 0.05,
    "SUM": 0.08,
    "MEAN": 0.05,
    "QUANTILE": 0.10,
    "HISTOGRAM": 0.12,
    "TOPK": 0.15,
    "MODEL": 0.30,
}

# Lifetime epsilon per dataset. The tighter the data, the tighter the budget, which is
# why the health datasets run out first and the telemetry ones rarely do.
DOMAIN_EPSILON_BUDGET = {
    "HEALTH": 3.0,
    "FINANCE": 5.0,
    "MOBILITY": 6.0,
    "TELEMETRY": 8.0,
    "HR": 4.0,
}

# mechanism_id, family, sensitivity norm, pure DP, renyi curve, needs bounds,
# supports Poisson subsampling, what it is for, note
MECHANISM_TABLE = [
    ("LAPLACE", "LAPLACE", "L1", True, "LAPLACE", False, False, "ADDITIVE",
     "Additive Laplace noise calibrated to the L1 sensitivity."),
    ("GAUSSIAN", "GAUSSIAN", "L2", False, "GAUSSIAN", False, True, "ADDITIVE",
     "Additive Gaussian noise calibrated to the L2 sensitivity; needs a positive delta."),
    ("DISCRETE_GAUSSIAN", "GAUSSIAN", "L2", False, "GAUSSIAN", False, True, "ADDITIVE",
     "The lattice-valued Gaussian, for counts that must stay integers."),
    ("DISCRETE_LAPLACE", "LAPLACE", "L1", True, "LAPLACE", False, False, "ADDITIVE",
     "The geometric mechanism: integer-valued, pure differential privacy."),
    ("ANALYTIC_GAUSSIAN", "GAUSSIAN", "L2", False, "GAUSSIAN", False, True, "ADDITIVE",
     "The Gaussian mechanism calibrated by the exact Gaussian cumulative distribution "
     "rather than the classical bound."),
    ("EXPONENTIAL", "EXPONENTIAL", "L1", True, "PURE", False, False, "SELECTION",
     "Selects an output with probability weighted by a utility score; the right tool for "
     "an argmax."),
    ("REPORT_NOISY_MAX", "EXPONENTIAL", "L1", True, "PURE", False, False, "SELECTION",
     "Adds noise to every score and returns the largest; equivalent in privacy to the "
     "exponential mechanism and cheaper."),
    ("RANDOMISED_RESPONSE", "RANDOMISED_RESPONSE", "L1", True, "PURE", False, True,
     "ADDITIVE", "Local randomisation at the client: no trusted curator at all."),
    ("SPARSE_VECTOR", "SPARSE_VECTOR", "L1", True, "PURE", False, False, "SELECTION",
     "Answers only the queries that cross a noisy threshold, so the budget is spent on "
     "the answers that matter."),
    ("DP_SGD", "SUBSAMPLED_GAUSSIAN", "L2", False, "SUBSAMPLED_GAUSSIAN", True, True,
     "MODEL", "Clipped per-example gradients with Gaussian noise, composed over the "
              "steps of training."),
    ("FEDERATED_GAUSSIAN", "SUBSAMPLED_GAUSSIAN", "L2", False, "SUBSAMPLED_GAUSSIAN", True,
     True, "MODEL", "The same accounting at the client level, with the noise added once "
                    "per round under secure aggregation."),
    ("PATE", "SUBSAMPLED_GAUSSIAN", "L2", False, "SUBSAMPLED_GAUSSIAN", False, True,
     "MODEL", "Noisy aggregation of teacher votes to label public data."),
    ("BOUNDED_MEAN", "GAUSSIAN", "L2", False, "GAUSSIAN", True, True, "ADDITIVE",
     "A mean over a clamped range, which is what makes its sensitivity finite."),
    ("HISTOGRAM_STABILITY", "LAPLACE", "L1", False, "LAPLACE", False, False, "ADDITIVE",
     "A histogram with a stability threshold, so rare categories are dropped rather than "
     "published with noise."),
    ("PRIVATE_QUANTILE", "EXPONENTIAL", "L1", True, "PURE", True, False, "SELECTION",
     "A quantile chosen by the exponential mechanism over the sorted domain."),
    ("SHUFFLE_RR", "RANDOMISED_RESPONSE", "L1", False, "PURE", False, True, "ADDITIVE",
     "Local randomisation whose privacy is amplified by shuffling the reports before "
     "they are aggregated."),
]

DOMAINS = ["HEALTH", "FINANCE", "MOBILITY", "TELEMETRY", "HR"]
QUERY_TYPES = ["COUNT", "SUM", "MEAN", "QUANTILE", "HISTOGRAM", "TOPK", "MODEL"]
DATASET_WORDS = ["encounters", "claims", "ledger", "trips", "sessions", "payroll",
                 "diagnoses", "transactions", "telemetry", "visits", "devices", "rosters",
                 "prescriptions", "balances", "journeys", "events", "absences", "tariffs"]
QUASI_IDENTIFIERS = ["age_band", "postcode_prefix", "sex", "admission_month", "occupation",
                     "device_model", "home_region", "employment_band", "nationality",
                     "income_decile"]
SENSITIVE_ATTRIBUTES = {
    "HEALTH": "primary_diagnosis", "FINANCE": "default_status", "MOBILITY": "home_location",
    "TELEMETRY": "crash_signature", "HR": "grievance_outcome"}
GIVEN = ["Ana", "Bo", "Chen", "Dalia", "Eero", "Farid", "Gaia", "Hugo", "Iris", "Jonas",
         "Kaya", "Liam", "Mira", "Nils", "Olu", "Petra", "Quon", "Rosa", "Sami", "Tove"]
SURNAMES = ["Abara", "Berg", "Costa", "Duval", "Engel", "Faraj", "Gupta", "Haas", "Ito",
            "Jansen", "Kaur", "Lund", "Moreau", "Nair", "Olsen", "Prieto", "Quilici",
            "Rossi", "Stein", "Takeda"]
PURPOSES = ["service quality reporting", "public statistics", "capacity planning",
            "fraud model training", "regulatory return", "research collaboration",
            "product analytics", "workforce reporting", "external publication"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 190), ("UNDER_NOISED", 52), ("DELTA_TOO_BIG", 44), ("PURE_WITH_DELTA", 40),
    ("NORM_MISMATCH", 40), ("UNBOUNDED_SUM", 42), ("GROUP_PRIVACY_IGNORED", 46),
    ("BUDGET_DRAIN", 54), ("SMALL_COHORT", 40), ("K_ANON_FAIL", 44),
    ("L_DIVERSITY_FAIL", 40), ("ATTRIBUTE_DISCLOSURE", 38), ("UTILITY_POOR", 46),
    ("NOISE_SWAMPS", 38), ("SELECTION_MISUSE", 38), ("FAKE_AMPLIFICATION", 34),
    ("SECAGG_FRAGILE", 34), ("TINY_COHORT_FEDERATED", 32), ("NO_CLIPPING", 32),
    ("NARROW_ORDER_GRID", 36), ("UNAPPROVED_ANALYST", 36), ("RETENTION_LAPSED", 34),
]


# --------------------------------------------------------------------------- #
# The accountant                                                              #
# --------------------------------------------------------------------------- #
def rdp_gaussian(order: int, sensitivity: float, sigma: float) -> float:
    """Renyi divergence of the Gaussian mechanism: exact, and linear in the order."""
    if sigma <= 0:
        return math.inf
    return order * sensitivity ** 2 / (2.0 * sigma ** 2)


def rdp_laplace(order: int, pure_epsilon: float) -> float:
    """Renyi divergence of the Laplace mechanism at integer order, in closed form."""
    if pure_epsilon <= 0:
        return 0.0
    if order <= 1:
        return pure_epsilon
    a = order / (2.0 * order - 1.0)
    b = (order - 1.0) / (2.0 * order - 1.0)
    try:
        value = math.log(a * math.exp((order - 1.0) * pure_epsilon)
                         + b * math.exp(-order * pure_epsilon)) / (order - 1.0)
    except OverflowError:
        return pure_epsilon
    return max(0.0, min(value, pure_epsilon))


def rdp_pure(order: int, pure_epsilon: float) -> float:
    """The tight Renyi curve of any pure epsilon-differentially-private mechanism."""
    if pure_epsilon <= 0:
        return 0.0
    if order <= 1:
        return pure_epsilon
    try:
        numerator = math.sinh(order * pure_epsilon) - math.sinh((order - 1.0) * pure_epsilon)
        value = math.log(numerator / math.sinh(pure_epsilon)) / (order - 1.0)
    except (OverflowError, ValueError, ZeroDivisionError):
        return pure_epsilon
    return max(0.0, min(value, pure_epsilon))


def rdp_subsampled_gaussian(order: int, sensitivity: float, sigma: float,
                            rate: float) -> float:
    """Renyi divergence of the Poisson-subsampled Gaussian mechanism, at integer order.

    The binomial bound: sampling a small share of the records each step amplifies the
    privacy a great deal, and it is this term that makes training on private data
    affordable at all.
    """
    if sigma <= 0:
        return math.inf
    if rate <= 0:
        return 0.0
    if rate >= 1.0 or order > SUBSAMPLED_ORDER_CAP:
        return rdp_gaussian(order, sensitivity, sigma)
    scale = sensitivity ** 2 / (2.0 * sigma ** 2)
    try:
        second = math.exp(2.0 * scale)
        total = 1.0 + rate ** 2 * math.comb(order, 2) * min(4.0 * (second - 1.0),
                                                            2.0 * second)
        for j in range(3, order + 1):
            total += (rate ** j * math.comb(order, j) * 2.0
                      * math.exp((j - 1.0) * j * scale))
    except OverflowError:
        return rdp_gaussian(order, sensitivity, sigma)
    return min(math.log(total) / (order - 1.0), rdp_gaussian(order, sensitivity, sigma))


def rdp_to_epsilon(order: int, rdp_epsilon: float, delta: float) -> float:
    """Convert a Renyi guarantee at one order into an approximate guarantee.

    The improved conversion rather than the classical one: it is tighter everywhere and
    the difference is large at the orders an accountant actually selects.
    """
    if order <= 1 or delta <= 0 or delta >= 1:
        return math.inf
    if math.isinf(rdp_epsilon):
        return math.inf
    return (rdp_epsilon + math.log((order - 1.0) / order)
            - (math.log(delta) + math.log(order)) / (order - 1.0))


def best_epsilon(curve: dict[int, float], delta: float) -> tuple[float, int]:
    """The smallest approximate epsilon the Renyi curve supports, and the order giving it."""
    best, best_order = math.inf, RDP_ORDERS[0]
    for order in sorted(curve):
        candidate = rdp_to_epsilon(order, curve[order], delta)
        if candidate < best:
            best, best_order = candidate, order
    return best, best_order


def amplify_pure(pure_epsilon: float, rate: float) -> float:
    """Privacy amplification by subsampling, for a pure mechanism."""
    if rate >= 1.0 or pure_epsilon <= 0:
        return pure_epsilon
    return math.log(1.0 + rate * (math.exp(pure_epsilon) - 1.0))


def gaussian_sigma_for(sensitivity: float, epsilon: float, delta: float) -> float:
    """The classical Gaussian calibration: the noise an (epsilon, delta) claim requires."""
    if epsilon <= 0 or delta <= 0 or delta >= 1:
        return math.inf
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def binomial_tail_below(n: int, p: float, threshold: int) -> float:
    """P(fewer than `threshold` of n independent clients survive), each surviving with p."""
    if threshold <= 0:
        return 0.0
    if threshold > n:
        return 1.0
    total = 0.0
    for k in range(0, threshold):
        total += math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)
    return min(1.0, max(0.0, total))


# --------------------------------------------------------------------------- #
# Catalogue construction                                                      #
# --------------------------------------------------------------------------- #
def build_mechanisms() -> list[dict[str, Any]]:
    out = []
    for (mid, family, norm, pure, curve, bounds, subsampling, kind, note) in MECHANISM_TABLE:
        out.append({
            "mechanism_id": mid, "family": family, "sensitivity_norm": norm,
            "pure_dp": pure, "rdp_curve": curve, "requires_bounds": bounds,
            "supports_poisson_subsampling": subsampling, "output_kind": kind,
            "note": note,
        })
    return out


def build_datasets(rng: random.Random, anchor: datetime) -> list[dict[str, Any]]:
    out = []
    for index in range(DATASET_COUNT):
        domain = rng.choice(DOMAINS)
        subjects = int(rng.triangular(4_000, 9_000_000, 180_000))
        contributions = rng.choices([1, 1, 2, 3, 5, 12], weights=[42, 18, 14, 12, 9, 5],
                                    k=1)[0]
        out.append({
            "dataset_id": f"DS-{index + 3001}",
            "name": f"{rng.choice(DATASET_WORDS)}-{rng.choice(DATASET_WORDS)}-{index + 1:02d}",
            "domain": domain,
            "subject_count": subjects,
            "record_count": subjects * contributions,
            "max_contributions_per_subject": contributions,
            "quasi_identifiers": sorted(set(rng.sample(QUASI_IDENTIFIERS,
                                                       k=rng.randint(2, 5)))),
            "sensitive_attribute": SENSITIVE_ATTRIBUTES[domain],
            "epsilon_budget": DOMAIN_EPSILON_BUDGET[domain],
            "target_delta": min(TARGET_DELTA, 1.0 / (100.0 * subjects)),
            "retention_days": rng.choice([180, 365, 730, 1095, 1825]),
            "curator_trusted": rng.random() < 0.72,
            "note": "A subject may appear more than once, so the sensitivity of any query "
                    "over them is multiplied accordingly." if contributions > 1
                    else "One record per subject, so record-level and subject-level privacy "
                         "coincide.",
        })
    return out


def build_analysts(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for index in range(ANALYST_COUNT):
        out.append({
            "analyst_id": f"AN-{index + 4001}",
            "name": f"{rng.choice(GIVEN)} {rng.choice(SURNAMES)}",
            "team": rng.choice(["statistics", "risk", "research", "product", "public-health",
                                "people", "platform"]),
            "approved_domains": sorted(set(rng.sample(DOMAINS, k=rng.randint(1, 3)))),
            "training_current": rng.random() < 0.88,
        })
    return out


def build_federated_jobs(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for index in range(FEDERATED_JOB_COUNT):
        clients = rng.choice([2_000, 10_000, 50_000, 250_000, 1_200_000])
        cohort = rng.choice([32, 64, 128, 256, 512, 1024])
        cohort = min(cohort, clients)
        fragile = rng.random() < 0.22
        dropout = round(rng.uniform(0.25, 0.45) if fragile else rng.uniform(0.01, 0.12), 4)
        threshold = max(2, int(cohort * (rng.uniform(0.80, 0.95) if fragile
                                         else rng.uniform(0.30, 0.60))))
        out.append({
            "job_id": f"FL-{index + 5001}",
            "name": f"federated-{rng.choice(DATASET_WORDS)}-{index + 1:02d}",
            "client_population": clients,
            "clients_per_round": cohort,
            "rounds": rng.choice([50, 200, 800, 2000, 5000]),
            "client_dropout_rate": dropout,
            "secure_aggregation_threshold": threshold,
            "local_epochs": rng.choice([1, 1, 2, 4]),
            "note": "Secure aggregation reveals nothing until the threshold number of "
                    "clients have reported, and reveals nothing at all if they never do.",
        })
    return out


# --------------------------------------------------------------------------- #
# Release construction                                                        #
# --------------------------------------------------------------------------- #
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


def build_equivalence_classes(rng: random.Random, scenario: str, cohort: int,
                              k_min: int) -> list[dict[str, Any]]:
    """The cells a published cross-tabulation would have, and how diverse each one is."""
    classes = []
    count = rng.randint(6, 24)
    remaining = max(cohort, count)
    for index in range(count):
        if scenario == "K_ANON_FAIL" and index == 0:
            size = rng.randint(1, max(1, k_min - 1))
        else:
            size = max(k_min, int(remaining / (count - index) * rng.uniform(0.6, 1.5)))
        size = max(1, min(size, max(1, remaining - (count - index - 1))))
        remaining -= size
        if scenario == "L_DIVERSITY_FAIL" and index == 0:
            distinct = rng.randint(1, max(1, L_DIVERSITY_MIN - 1))
        else:
            distinct = rng.randint(L_DIVERSITY_MIN, L_DIVERSITY_MIN + 6)
        distinct = max(1, min(distinct, size))
        if scenario == "ATTRIBUTE_DISCLOSURE" and index == 0:
            share = round(rng.uniform(ATTRIBUTE_DISCLOSURE_MAX_SHARE + 0.03, 0.99), 4)
        else:
            share = round(rng.uniform(0.18, ATTRIBUTE_DISCLOSURE_MAX_SHARE - 0.05), 4)
        share = max(share, 1.0 / distinct)
        classes.append({"class_index": index, "size": size,
                        "distinct_sensitive_values": distinct,
                        "top_value_share": round(min(1.0, share), 4)})
    return classes


def build_release(rng: random.Random, index: int, scenario: str, dataset: dict[str, Any],
                  analyst: dict[str, Any], mechanisms: dict[str, dict[str, Any]],
                  job: dict[str, Any] | None, anchor: datetime) -> dict[str, Any]:
    domain = dataset["domain"]
    additive = [m for m in mechanisms.values() if m["output_kind"] == "ADDITIVE"]
    selection = [m for m in mechanisms.values() if m["output_kind"] == "SELECTION"]
    model = [m for m in mechanisms.values() if m["output_kind"] == "MODEL"]

    if scenario in ("SECAGG_FRAGILE", "TINY_COHORT_FEDERATED", "NO_CLIPPING"):
        query_type = "MODEL"
        mechanism = rng.choice(model)
    elif scenario == "SELECTION_MISUSE":
        query_type = "TOPK"
        mechanism = rng.choice(additive)
    elif scenario == "UNBOUNDED_SUM":
        query_type = rng.choice(["SUM", "MEAN"])
        mechanism = rng.choice([m for m in additive if m["requires_bounds"]]
                               or additive)
    elif scenario == "PURE_WITH_DELTA":
        query_type = rng.choice(["COUNT", "HISTOGRAM"])
        mechanism = rng.choice([m for m in mechanisms.values() if m["pure_dp"]])
    elif scenario == "NORM_MISMATCH":
        query_type = rng.choice(["COUNT", "SUM"])
        mechanism = rng.choice(additive)
    else:
        query_type = rng.choice(QUERY_TYPES)
        pool = (model if query_type == "MODEL"
                else selection if query_type in ("TOPK", "QUANTILE") else additive)
        mechanism = rng.choice(pool)

    pure = mechanism["pure_dp"]
    requested_epsilon = rng.choice([0.05, 0.1, 0.1, 0.2, 0.3, 0.5])
    if scenario == "BUDGET_DRAIN":
        requested_epsilon = round(rng.uniform(1.2, 3.0), 4)

    if pure:
        requested_delta = (round(rng.uniform(1e-7, 1e-5), 15)
                           if scenario == "PURE_WITH_DELTA" else 0.0)
    elif scenario == "DELTA_TOO_BIG":
        requested_delta = round(rng.uniform(2.0, 60.0) / dataset["subject_count"], 15)
    else:
        requested_delta = dataset["target_delta"]

    # ---- sensitivity -------------------------------------------------------
    declared_norm = mechanism["sensitivity_norm"]
    if scenario == "NORM_MISMATCH":
        declared_norm = "L2" if mechanism["sensitivity_norm"] == "L1" else "L1"
    base_sensitivity = {"COUNT": 1.0, "HISTOGRAM": 1.0, "TOPK": 1.0, "QUANTILE": 1.0,
                        "MODEL": 1.0}.get(query_type, round(rng.uniform(5.0, 500.0), 4))
    contributions = dataset["max_contributions_per_subject"]
    scaled = contributions == 1 or (scenario != "GROUP_PRIVACY_IGNORED"
                                    and rng.random() < 0.86)
    declared_sensitivity = base_sensitivity * (contributions if scaled else 1)

    bounds = None
    if query_type in ("SUM", "MEAN") and scenario != "UNBOUNDED_SUM":
        low = round(rng.uniform(0.0, 50.0), 3)
        bounds = {"lower": low, "upper": round(low + rng.uniform(10.0, 900.0), 3)}
    if mechanism["requires_bounds"] and scenario != "UNBOUNDED_SUM" and bounds is None:
        bounds = {"lower": 0.0, "upper": round(rng.uniform(1.0, 100.0), 3)}

    clipping_norm = None
    if mechanism["output_kind"] == "MODEL":
        clipping_norm = (None if scenario == "NO_CLIPPING"
                         else round(rng.choice([0.1, 0.5, 1.0, 2.0]), 4))

    # ---- the noise actually configured ------------------------------------
    if mechanism["family"] in ("GAUSSIAN", "SUBSAMPLED_GAUSSIAN"):
        delta_for_sigma = (requested_delta if requested_delta > 0
                           else dataset["target_delta"])
        required = gaussian_sigma_for(declared_sensitivity, requested_epsilon,
                                      delta_for_sigma)
        factor = (rng.uniform(0.25, 0.7) if scenario == "UNDER_NOISED"
                  else rng.uniform(1.0, 1.6))
        noise_scale = round(required * factor, 6)
    else:
        required_b = declared_sensitivity / requested_epsilon
        factor = (rng.uniform(0.25, 0.7) if scenario == "UNDER_NOISED"
                  else rng.uniform(1.0, 1.5))
        noise_scale = round(required_b * factor, 6)

    # ---- sampling ----------------------------------------------------------
    if mechanism["family"] == "SUBSAMPLED_GAUSSIAN":
        sampling_rate = round(rng.choice([0.0005, 0.001, 0.002, 0.005, 0.01]), 6)
        sampling_method = "POISSON"
        steps = rng.choice([200, 1000, 4000, 12000])
    elif scenario == "FAKE_AMPLIFICATION":
        sampling_rate = round(rng.uniform(0.01, 0.3), 6)
        sampling_method = rng.choice(["FIXED_BATCH", "SHUFFLED"])
        steps = 1
    else:
        sampling_rate = 1.0
        sampling_method = "NONE"
        steps = 1
    if scenario == "NARROW_ORDER_GRID":
        # Very little noise over very few steps puts the best order past the top of the
        # grid, so the reported epsilon is not the smallest the curve supports.
        sampling_rate = 1.0
        sampling_method = "NONE"
        steps = 1
        noise_scale = round(declared_sensitivity * rng.uniform(9000.0, 40000.0), 6)

    # ---- the cohort and what would be published ----------------------------
    if scenario == "SMALL_COHORT":
        cohort = rng.randint(2, MIN_COHORT_SIZE - 1)
    else:
        cohort = int(rng.triangular(MIN_COHORT_SIZE, dataset["subject_count"] * 0.4,
                                    2500))
    k_min = K_ANONYMITY_MIN_HEALTH if domain == "HEALTH" else K_ANONYMITY_MIN
    classes = build_equivalence_classes(rng, scenario, cohort, k_min)

    # ---- the quantity being measured, for the utility model ----------------
    if query_type in ("SUM", "MEAN") and bounds is not None:
        magnitude = max(1.0, cohort * (bounds["lower"] + bounds["upper"]) / 2.0
                        / (cohort if query_type == "MEAN" else 1.0))
    else:
        magnitude = float(max(1, cohort))
    if scenario == "NOISE_SWAMPS":
        magnitude = float(rng.randint(2, 40))
    elif scenario == "UTILITY_POOR":
        magnitude = float(rng.randint(60, 600))

    released = anchor - timedelta(days=rng.randint(0, dataset["retention_days"]),
                                  minutes=rng.randint(0, 1440))
    if scenario == "RETENTION_LAPSED":
        released = anchor - timedelta(days=dataset["retention_days"]
                                      + rng.randint(30, 900))

    return {
        "release_id": f"REL-{index + 600001}",
        "dataset_id": dataset["dataset_id"],
        "analyst_id": analyst["analyst_id"],
        "federated_job_id": job["job_id"] if job is not None else None,
        "purpose": rng.choice(PURPOSES),
        "query_type": query_type,
        "mechanism_id": mechanism["mechanism_id"],
        "requested_epsilon": requested_epsilon,
        "requested_delta": requested_delta,
        "declared_sensitivity": round(declared_sensitivity, 6),
        "declared_sensitivity_norm": declared_norm,
        "sensitivity_scaled_for_contributions": scaled,
        "value_bounds": bounds,
        "clipping_norm": clipping_norm,
        "noise_scale": noise_scale,
        "sampling_rate": sampling_rate,
        "sampling_method": sampling_method,
        "composition_steps": steps,
        "cohort_size": cohort,
        "expected_magnitude": round(magnitude, 4),
        "equivalence_classes": classes,
        "released_at_utc": iso_utc(released),
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


# --------------------------------------------------------------------------- #
# Derived truth: the same accountant the service runs                         #
# --------------------------------------------------------------------------- #
def account(release: dict[str, Any], dataset: dict[str, Any],
            mechanism: dict[str, Any]) -> dict[str, Any]:
    """Everything the accountant produces for one release."""
    contributions = dataset["max_contributions_per_subject"]
    declared = release["declared_sensitivity"]
    effective = declared if release["sensitivity_scaled_for_contributions"] \
        else declared * contributions
    sigma_or_b = release["noise_scale"]
    steps = release["composition_steps"]
    rate = release["sampling_rate"]
    amplifies = (release["sampling_method"] == "POISSON"
                 and mechanism["supports_poisson_subsampling"] and rate < 1.0)

    curve_kind = mechanism["rdp_curve"]
    if curve_kind == "GAUSSIAN":
        pure_epsilon = None
        curve = {order: steps * rdp_gaussian(order, effective, sigma_or_b)
                 for order in RDP_ORDERS}
    elif curve_kind == "SUBSAMPLED_GAUSSIAN":
        pure_epsilon = None
        if amplifies:
            curve = {order: steps * rdp_subsampled_gaussian(order, effective, sigma_or_b,
                                                            rate)
                     for order in RDP_ORDERS}
        else:
            curve = {order: steps * rdp_gaussian(order, effective, sigma_or_b)
                     for order in RDP_ORDERS}
    elif curve_kind == "LAPLACE":
        pure_epsilon = effective / sigma_or_b if sigma_or_b > 0 else math.inf
        if amplifies:
            pure_epsilon = amplify_pure(pure_epsilon, rate)
        curve = {order: steps * rdp_laplace(order, pure_epsilon) for order in RDP_ORDERS}
    else:
        pure_epsilon = effective / sigma_or_b if sigma_or_b > 0 else math.inf
        if amplifies:
            pure_epsilon = amplify_pure(pure_epsilon, rate)
        curve = {order: steps * rdp_pure(order, pure_epsilon) for order in RDP_ORDERS}

    delta = (release["requested_delta"] if release["requested_delta"] > 0
             else dataset["target_delta"])
    epsilon, order = best_epsilon(curve, delta)

    # Whether the best order sits at the edge of the grid: if it does, the curve has not
    # been minimised and the epsilon reported is larger than the one the mechanism gives.
    edge = order in (RDP_ORDERS[0], RDP_ORDERS[-1])
    if edge and len(RDP_ORDERS) > 1:
        if order == RDP_ORDERS[-1]:
            probe = RDP_ORDERS[-1] * 2
        else:
            probe = max(2, RDP_ORDERS[0] - 1)
        if curve_kind == "GAUSSIAN":
            probe_rdp = steps * rdp_gaussian(probe, effective, sigma_or_b)
        elif curve_kind == "SUBSAMPLED_GAUSSIAN":
            probe_rdp = (steps * rdp_subsampled_gaussian(probe, effective, sigma_or_b, rate)
                         if amplifies else steps * rdp_gaussian(probe, effective, sigma_or_b))
        elif curve_kind == "LAPLACE":
            probe_rdp = steps * rdp_laplace(probe, pure_epsilon)
        else:
            probe_rdp = steps * rdp_pure(probe, pure_epsilon)
        outside = rdp_to_epsilon(probe, probe_rdp, delta)
        grid_too_narrow = outside < epsilon * (1.0 - RDP_GRID_SLACK_PCT / 100.0)
    else:
        grid_too_narrow = False

    if mechanism["family"] in ("GAUSSIAN", "SUBSAMPLED_GAUSSIAN"):
        required_noise = gaussian_sigma_for(declared, release["requested_epsilon"], delta)
    else:
        required_noise = (declared / release["requested_epsilon"]
                          if release["requested_epsilon"] > 0 else math.inf)

    relative_error = (sigma_or_b / release["expected_magnitude"]
                      if release["expected_magnitude"] > 0 else math.inf)

    return {
        "effective_sensitivity": effective,
        "pure_epsilon": pure_epsilon,
        "curve": curve,
        "epsilon": epsilon,
        "optimal_order": order,
        "grid_too_narrow": grid_too_narrow,
        "required_noise_scale": required_noise,
        "relative_error": relative_error,
        "amplified": amplifies,
        "delta_used": delta,
    }


def derive_flags(release: dict[str, Any], dataset: dict[str, Any],
                 mechanism: dict[str, Any], analyst: dict[str, Any],
                 job: dict[str, Any] | None, view: dict[str, Any],
                 group_exhausted: bool, group_at_risk: bool, anchor: datetime) -> list[str]:
    flags: list[str] = []
    domain = dataset["domain"]

    # Judged by the accountant in use, not by the classical calibration. The closed-form
    # Gaussian bound is conservative, so noise below it can still deliver the epsilon
    # claimed; what matters is what the curve actually spends.
    if view["epsilon"] > release["requested_epsilon"] * (1.0 + 1e-9):
        flags.append("NOISE_BELOW_CALIBRATION")
    if mechanism["pure_dp"] and release["requested_delta"] > 0:
        flags.append("PURE_MECHANISM_WITH_DELTA")
    if not mechanism["pure_dp"] and release["requested_delta"] > 0:
        if release["requested_delta"] > 1.0 / (DELTA_SUBJECT_MULTIPLE
                                               * dataset["subject_count"]):
            flags.append("DELTA_TOO_LARGE")
    if release["declared_sensitivity_norm"] != mechanism["sensitivity_norm"]:
        flags.append("SENSITIVITY_NORM_MISMATCH")
    if release["query_type"] in ("SUM", "MEAN") and release["value_bounds"] is None:
        flags.append("UNBOUNDED_SENSITIVITY")
    if mechanism["requires_bounds"] and mechanism["output_kind"] != "MODEL" \
            and release["value_bounds"] is None:
        flags.append("UNBOUNDED_SENSITIVITY")
    if dataset["max_contributions_per_subject"] > 1 \
            and not release["sensitivity_scaled_for_contributions"]:
        flags.append("GROUP_PRIVACY_IGNORED")
    if group_exhausted:
        flags.append("BUDGET_EXHAUSTED")
    elif group_at_risk:
        flags.append("BUDGET_AT_RISK")

    if release["cohort_size"] < MIN_COHORT_SIZE:
        flags.append("COHORT_BELOW_MINIMUM")
    k_min = K_ANONYMITY_MIN_HEALTH if domain == "HEALTH" else K_ANONYMITY_MIN
    sizes = [c["size"] for c in release["equivalence_classes"]]
    diversity = [c["distinct_sensitive_values"] for c in release["equivalence_classes"]]
    shares = [c["top_value_share"] for c in release["equivalence_classes"]]
    if sizes and min(sizes) < k_min:
        flags.append("K_ANONYMITY_VIOLATION")
    if diversity and min(diversity) < L_DIVERSITY_MIN:
        flags.append("L_DIVERSITY_VIOLATION")
    if shares and max(shares) > ATTRIBUTE_DISCLOSURE_MAX_SHARE:
        flags.append("ATTRIBUTE_DISCLOSURE_RISK")

    # Noise-to-signal only means something for a mechanism that adds noise to an
    # answer. A selection mechanism returns an item, and its error is not a ratio.
    if mechanism["output_kind"] == "ADDITIVE":
        ceiling = UTILITY_CEILING_BY_QUERY[release["query_type"]]
        if view["relative_error"] > NOISE_SWAMPS_RELATIVE_ERROR:
            flags.append("NOISE_EXCEEDS_SIGNAL")
        elif view["relative_error"] > ceiling:
            flags.append("UTILITY_BELOW_FLOOR")

    if release["query_type"] in ("TOPK", "QUANTILE") \
            and mechanism["output_kind"] != "SELECTION":
        flags.append("SELECTION_WITHOUT_SELECTION_MECHANISM")
    if release["sampling_rate"] < 1.0 and release["sampling_method"] != "POISSON":
        flags.append("AMPLIFICATION_CLAIMED_WITHOUT_POISSON")
    if view["grid_too_narrow"]:
        flags.append("RDP_ORDER_GRID_TOO_NARROW")
    if mechanism["output_kind"] == "MODEL" and release["clipping_norm"] is None:
        flags.append("CLIPPING_NORM_MISSING")

    if job is not None:
        survivors = 1.0 - job["client_dropout_rate"]
        failure = binomial_tail_below(job["clients_per_round"], survivors,
                                      job["secure_aggregation_threshold"])
        if failure > SECURE_AGGREGATION_FAILURE_TOLERANCE:
            flags.append("SECURE_AGGREGATION_UNRECOVERABLE")
        if job["clients_per_round"] < FEDERATED_MIN_COHORT:
            flags.append("FEDERATED_COHORT_TOO_SMALL")

    if domain not in analyst["approved_domains"]:
        flags.append("ANALYST_NOT_APPROVED_FOR_DOMAIN")
    released = datetime.fromisoformat(release["released_at_utc"].replace("Z", "+00:00"))
    if (anchor - released).days > dataset["retention_days"]:
        flags.append("RETENTION_EXCEEDED")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    mechanism_rows = build_mechanisms()
    dataset_rows = build_datasets(rng, anchor)
    analyst_rows = build_analysts(rng)
    job_rows = build_federated_jobs(rng)
    mechanisms = {m["mechanism_id"]: m for m in mechanism_rows}
    datasets = {d["dataset_id"]: d for d in dataset_rows}
    analysts = {a["analyst_id"]: a for a in analyst_rows}
    jobs = {j["job_id"]: j for j in job_rows}

    fragile = [j for j in job_rows
               if binomial_tail_below(j["clients_per_round"], 1.0 - j["client_dropout_rate"],
                                      j["secure_aggregation_threshold"])
               > SECURE_AGGREGATION_FAILURE_TOLERANCE]
    tiny = [j for j in job_rows if j["clients_per_round"] < FEDERATED_MIN_COHORT]

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    releases = []
    for index, scenario in enumerate(scenarios):
        dataset = rng.choice(dataset_rows)
        if scenario == "GROUP_PRIVACY_IGNORED":
            dataset = rng.choice([d for d in dataset_rows
                                  if d["max_contributions_per_subject"] > 1] or dataset_rows)
        if scenario == "UNAPPROVED_ANALYST":
            pool = [a for a in analyst_rows if dataset["domain"] not in a["approved_domains"]]
        else:
            pool = [a for a in analyst_rows if dataset["domain"] in a["approved_domains"]]
        analyst = rng.choice(pool or analyst_rows)
        job = None
        if scenario == "SECAGG_FRAGILE":
            job = rng.choice(fragile or job_rows)
        elif scenario == "TINY_COHORT_FEDERATED":
            job = rng.choice(tiny or job_rows)
        elif scenario == "NO_CLIPPING":
            job = rng.choice(job_rows)
        releases.append(build_release(rng, index, scenario, dataset, analyst, mechanisms,
                                      job, anchor))

    # A release that is a model training run and has no job yet gets one, because the
    # federated constraints only mean something against a client population.
    for release in releases:
        if release["query_type"] == "MODEL" and release["federated_job_id"] is None:
            release["federated_job_id"] = rng.choice(job_rows)["job_id"]

    # ---- what each dataset's budget has been spent on ----------------------
    views = {}
    group_curves: dict[str, dict[int, float]] = {}
    for release in releases:
        dataset = datasets[release["dataset_id"]]
        mechanism = mechanisms[release["mechanism_id"]]
        view = account(release, dataset, mechanism)
        views[release["release_id"]] = view
        curve = group_curves.setdefault(release["dataset_id"],
                                        {order: 0.0 for order in RDP_ORDERS})
        for order in RDP_ORDERS:
            curve[order] += view["curve"][order]
    group_spend = {}
    for dataset_id, curve in group_curves.items():
        spent, order = best_epsilon(curve, datasets[dataset_id]["target_delta"])
        budget = datasets[dataset_id]["epsilon_budget"]
        group_spend[dataset_id] = {
            "epsilon_spent": spent, "optimal_order": order, "epsilon_budget": budget,
            "exhausted": spent > budget,
            "at_risk": spent <= budget and spent > budget * (1.0 - BUDGET_AT_RISK_PCT / 100.0),
        }

    for release in releases:
        spend = group_spend[release["dataset_id"]]
        release["synthetic_expected_flags"] = derive_flags(
            release, datasets[release["dataset_id"]],
            mechanisms[release["mechanism_id"]], analysts[release["analyst_id"]],
            jobs.get(release["federated_job_id"]) if release["federated_job_id"] else None,
            views[release["release_id"]], spend["exhausted"], spend["at_risk"], anchor)

    policy = {
        "name": "Northwind privacy engineering programme",
        "standard": "Dwork & Roth, 'The Algorithmic Foundations of Differential Privacy'; "
                    "Mironov, 'Renyi Differential Privacy'; Mironov, Talwar & Zhang, "
                    "'Renyi Differential Privacy of the Sampled Gaussian Mechanism'; "
                    "Canonne, Kamath & Steinke conversion; Abadi et al., 'Deep Learning "
                    "with Differential Privacy'; Machanavajjhala et al. on l-diversity.",
        "as_of_utc": iso_utc(anchor),
        "accountant": "RENYI",
        "rdp_orders": list(RDP_ORDERS),
        "subsampled_order_cap": SUBSAMPLED_ORDER_CAP,
        "target_delta": TARGET_DELTA,
        "delta_subject_multiple": DELTA_SUBJECT_MULTIPLE,
        "budget_at_risk_pct": BUDGET_AT_RISK_PCT,
        "rdp_grid_slack_pct": RDP_GRID_SLACK_PCT,
        "minimum_cohort_size": MIN_COHORT_SIZE,
        "k_anonymity_min": K_ANONYMITY_MIN,
        "k_anonymity_min_health": K_ANONYMITY_MIN_HEALTH,
        "l_diversity_min": L_DIVERSITY_MIN,
        "attribute_disclosure_max_share": ATTRIBUTE_DISCLOSURE_MAX_SHARE,
        "secure_aggregation_failure_tolerance": SECURE_AGGREGATION_FAILURE_TOLERANCE,
        "federated_minimum_cohort": FEDERATED_MIN_COHORT,
        "noise_exceeds_signal_relative_error": NOISE_SWAMPS_RELATIVE_ERROR,
        "utility_ceiling_by_query": UTILITY_CEILING_BY_QUERY,
        "domain_epsilon_budget": DOMAIN_EPSILON_BUDGET,
        "notes": "Synthetic ledger. The accountant is the real one; the datasets, the "
                 "analysts and the releases are invented.",
    }

    return {
        "policy": policy,
        "mechanisms": mechanism_rows,
        "datasets": dataset_rows,
        "analysts": analyst_rows,
        "federated_jobs": job_rows,
        "releases": releases,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, coherent parameters."""
    mechanisms = {m["mechanism_id"]: m for m in body["mechanisms"]}
    if len(mechanisms) != len(body["mechanisms"]):
        raise AssertionError("duplicate mechanism_id")
    datasets = {d["dataset_id"]: d for d in body["datasets"]}
    analysts = {a["analyst_id"] for a in body["analysts"]}
    jobs = {j["job_id"]: j for j in body["federated_jobs"]}
    for dataset in body["datasets"]:
        if dataset["subject_count"] <= 0:
            raise AssertionError(f"{dataset['dataset_id']}: no subjects")
        if dataset["record_count"] < dataset["subject_count"]:
            raise AssertionError(f"{dataset['dataset_id']}: fewer records than subjects")
        if dataset["epsilon_budget"] <= 0:
            raise AssertionError(f"{dataset['dataset_id']}: a non-positive budget")
    for job in body["federated_jobs"]:
        if job["clients_per_round"] > job["client_population"]:
            raise AssertionError(f"{job['job_id']}: a cohort larger than the population")
        if job["secure_aggregation_threshold"] > job["clients_per_round"]:
            raise AssertionError(f"{job['job_id']}: a threshold above the cohort")
        if not 0.0 <= job["client_dropout_rate"] < 1.0:
            raise AssertionError(f"{job['job_id']}: an impossible dropout rate")
    seen = set()
    for release in body["releases"]:
        rid = release["release_id"]
        if rid in seen:
            raise AssertionError(f"duplicate release_id {rid}")
        seen.add(rid)
        if release["dataset_id"] not in datasets:
            raise AssertionError(f"{rid}: unknown dataset")
        if release["analyst_id"] not in analysts:
            raise AssertionError(f"{rid}: unknown analyst")
        if release["mechanism_id"] not in mechanisms:
            raise AssertionError(f"{rid}: unknown mechanism")
        if release["federated_job_id"] is not None \
                and release["federated_job_id"] not in jobs:
            raise AssertionError(f"{rid}: unknown federated job")
        if release["requested_epsilon"] <= 0:
            raise AssertionError(f"{rid}: a non-positive epsilon")
        if not 0.0 <= release["requested_delta"] < 1.0:
            raise AssertionError(f"{rid}: a delta outside the unit interval")
        if release["noise_scale"] <= 0:
            raise AssertionError(f"{rid}: a non-positive noise scale")
        if release["declared_sensitivity"] <= 0:
            raise AssertionError(f"{rid}: a non-positive sensitivity")
        if not 0.0 < release["sampling_rate"] <= 1.0:
            raise AssertionError(f"{rid}: a sampling rate outside (0, 1]")
        if release["composition_steps"] <= 0:
            raise AssertionError(f"{rid}: a non-positive step count")
        if release["cohort_size"] <= 0:
            raise AssertionError(f"{rid}: an empty cohort")
        if not release["equivalence_classes"]:
            raise AssertionError(f"{rid}: no equivalence classes")
        for cell in release["equivalence_classes"]:
            if cell["distinct_sensitive_values"] > cell["size"]:
                raise AssertionError(f"{rid}: more distinct values than records in a class")
            if not 0.0 < cell["top_value_share"] <= 1.0:
                raise AssertionError(f"{rid}: an impossible value share")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "privacy_ledger", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["releases"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Synthetic privacy ledger. The accounting is the real "
                                  "arithmetic; no actual personal data is represented."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    releases = payload["releases"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for release in releases:
        scenarios[release["synthetic_scenario"]] = \
            scenarios.get(release["synthetic_scenario"], 0) + 1
        for flag in release["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    subjects = sum(d["subject_count"] for d in payload["datasets"])
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{len(releases)} releases over {len(payload['datasets'])} datasets "
            f"({subjects:,} subjects), {len(payload['mechanisms'])} mechanisms, "
            f"{len(payload['federated_jobs'])} federated jobs"]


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
