#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``lab_quality.json`` for the Clinical Laboratory Analytical Quality,
QC Design & Measurement Uncertainty service.

Sections
--------
* ``policy``: the quality framework -- the sigma thresholds, the probability of
  error detection and false rejection the laboratory holds itself to, the limit
  on patient results reported with an undetected error, the coverage factor for
  expanded uncertainty, the CLSI EP28 transference rule, the external quality
  assessment bands, and the significance levels for shift and drift.
* ``analytes``: 36 measurands with their published within- and between-subject
  biological variation, the desirable imprecision, bias and total error those
  imply, the regulatory allowable total error, the reference interval and the
  medical decision level.
* ``platforms``: 5 analyser families with the panel each runs.
* ``sites``: 10 laboratories.
* ``instruments``: 300 analysers, each at a site, on a platform.
* ``qc_rules``: the Westgard rule catalogue, each decomposed into the component
  rules whose power functions the service evaluates.
* ``procedures``: the 3,600 measurement procedures (the record set) -- one
  measurand on one analyser, with its control levels and thirty runs of internal
  quality control, six external quality assessment events, a reference-interval
  transference study, its calibrator's assigned uncertainty, and the QC design
  currently in force.
* ``comparisons``: 720 method-comparison studies of a procedure against its
  site's reference analyser for the same measurand, forty paired specimens each.

Seeded scenarios (``synthetic_scenario``): CLEAN, HIGH_IMPRECISION, HIGH_BIAS,
LOW_SIGMA, WORLD_CLASS, UNDER_POWERED_QC, OVER_REJECTING_QC, WASTEFUL_QC,
HIGH_PATIENT_RISK, HIGH_UNCERTAINTY, RULE_VIOLATION, SHIFT, TREND, LOT_SHIFT,
WIDE_CONTROL_SD, EQA_FAIL, EQA_UNSUCCESSFUL, RI_NOT_VERIFIED,
COMPARABILITY_FAIL, CALIBRATOR_DOMINATES, SPARSE_QC (ground truth for tests;
the service never reads these fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every flag
is derived by running the same statistics over the record's own numbers.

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

DATASET_FILENAME = "lab_quality.json"
DEFAULT_COUNT = 3600
DEFAULT_SEED = 532026
SCHEMA_VERSION = "1.0.0"

INSTRUMENT_COUNT = 300
SITE_COUNT = 10
RUNS_IN_WINDOW = 30
EQA_EVENT_COUNT = 6
EQA_WINDOW_FOR_PERFORMANCE = 3
EQA_FAILURES_UNSUCCESSFUL = 2
REFERENCE_INTERVAL_N = 20
REFERENCE_INTERVAL_MAX_OUTSIDE = 2
COMPARISON_POINTS = 40
COMPARISON_STUDIES = 720

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
TARGET_DETECTION_PROBABILITY = 0.90
MAX_FALSE_REJECTION = 0.05
MAX_UNRELIABLE_RESULTS_PER_RUN = 60.0
SIGMA_UNACCEPTABLE = 3.0
SIGMA_WORLD_CLASS = 6.0
COVERAGE_FACTOR = 2.0
MIN_QC_POINTS = 20
CONTROL_SD_RATIO_LIMIT = 1.33
SHIFT_SIGNIFICANCE = 0.05
TREND_SIGNIFICANCE = 0.05
SHIFT_MATERIALITY_SD = 1.0
DRIFT_MATERIALITY_SD = 2.0
EQA_Z_UNACCEPTABLE = 3.0
CALIBRATOR_DOMINANCE_SHARE = 0.5
TOTAL_ERROR_COVERAGE = 1.65
DESIRABLE_IMPRECISION_FRACTION = 0.5
DESIRABLE_BIAS_FRACTION = 0.25
CONTROL_MEASUREMENT_COST = 1.85
RERUN_COST = 42.0

# Student's t at 97.5 per cent, one tail, by degrees of freedom. Used for the
# confidence limits on a bias, a regression slope and a lot-to-lot step; at the
# twenty to sixty degrees of freedom a control window actually has, taking 1.96
# instead is liberal enough to change verdicts.
T_CRITICAL_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042, 35: 2.030, 40: 2.021, 45: 2.014, 50: 2.009, 60: 2.000,
    80: 1.990, 100: 1.984, 120: 1.980,
}

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# measurand, unit, within-subject CV %, between-subject CV %, regulatory
# allowable total error %, low reference limit, high reference limit, medical
# decision level, decimals
ANALYTE_TABLE = [
    ("SODIUM", "Sodium", "mmol/L", 0.6, 0.7, 2.0, 136.0, 145.0, 130.0, 0),
    ("POTASSIUM", "Potassium", "mmol/L", 4.6, 5.6, 7.5, 3.5, 5.1, 6.0, 1),
    ("CHLORIDE", "Chloride", "mmol/L", 1.2, 1.5, 3.0, 98.0, 107.0, 115.0, 0),
    ("CO2", "Bicarbonate", "mmol/L", 4.8, 4.8, 10.0, 22.0, 29.0, 18.0, 0),
    ("GLUCOSE", "Glucose", "mmol/L", 4.5, 7.5, 8.0, 3.9, 5.5, 7.0, 1),
    ("UREA", "Urea", "mmol/L", 12.3, 18.3, 9.0, 2.8, 7.2, 20.0, 1),
    ("CREAT", "Creatinine", "umol/L", 4.5, 12.9, 10.0, 59.0, 104.0, 133.0, 0),
    ("URATE", "Urate", "umol/L", 8.6, 17.5, 10.0, 202.0, 416.0, 480.0, 0),
    ("CALCIUM", "Calcium", "mmol/L", 1.9, 2.8, 7.0, 2.15, 2.55, 2.75, 2),
    ("MAGNESIUM", "Magnesium", "mmol/L", 3.6, 6.4, 15.0, 0.70, 1.00, 0.55, 2),
    ("PHOSPHATE", "Phosphate", "mmol/L", 8.2, 9.4, 10.0, 0.81, 1.45, 0.65, 2),
    ("TPROT", "Total protein", "g/L", 2.7, 4.0, 8.0, 64.0, 83.0, 60.0, 0),
    ("ALBUMIN", "Albumin", "g/L", 3.1, 4.2, 8.0, 35.0, 52.0, 30.0, 0),
    ("TBIL", "Total bilirubin", "umol/L", 21.8, 28.4, 20.0, 3.0, 21.0, 50.0, 0),
    ("ALT", "Alanine aminotransferase", "U/L", 18.0, 41.6, 15.0, 10.0, 49.0, 100.0, 0),
    ("AST", "Aspartate aminotransferase", "U/L", 11.9, 17.9, 15.0, 10.0, 34.0, 100.0, 0),
    ("ALP", "Alkaline phosphatase", "U/L", 6.4, 26.1, 20.0, 46.0, 116.0, 250.0, 0),
    ("GGT", "Gamma-glutamyl transferase", "U/L", 10.2, 41.0, 15.0, 9.0, 64.0, 120.0, 0),
    ("LDH", "Lactate dehydrogenase", "U/L", 8.6, 14.7, 15.0, 125.0, 220.0, 400.0, 0),
    ("CK", "Creatine kinase", "U/L", 22.8, 40.0, 20.0, 30.0, 200.0, 500.0, 0),
    ("CHOL", "Cholesterol", "mmol/L", 5.4, 15.2, 10.0, 3.0, 5.0, 5.2, 2),
    ("TRIG", "Triglycerides", "mmol/L", 19.9, 32.7, 15.0, 0.4, 1.7, 2.3, 2),
    ("HDL", "HDL cholesterol", "mmol/L", 7.1, 19.7, 20.0, 1.0, 2.2, 1.0, 2),
    ("IRON", "Iron", "umol/L", 26.5, 23.2, 15.0, 11.0, 30.0, 9.0, 1),
    ("FERRITIN", "Ferritin", "ug/L", 14.2, 15.0, 20.0, 30.0, 400.0, 30.0, 0),
    ("TSH", "Thyrotropin", "mIU/L", 19.3, 24.6, 20.0, 0.4, 4.0, 10.0, 2),
    ("FT4", "Free thyroxine", "pmol/L", 5.7, 12.1, 15.0, 9.0, 19.0, 9.0, 1),
    ("HBA1C", "Haemoglobin A1c", "mmol/mol", 1.2, 5.4, 6.0, 20.0, 41.0, 48.0, 0),
    ("HB", "Haemoglobin", "g/L", 2.8, 6.6, 7.0, 120.0, 165.0, 100.0, 0),
    ("PLT", "Platelet count", "10^9/L", 9.1, 21.9, 25.0, 150.0, 400.0, 50.0, 0),
    ("WBC", "Leucocyte count", "10^9/L", 10.9, 19.6, 15.0, 4.0, 10.0, 1.5, 1),
    ("HSTNI", "High-sensitivity troponin I", "ng/L", 9.7, 57.0, 30.0, 0.0, 16.0, 26.0, 0),
    ("CRP", "C-reactive protein", "mg/L", 42.2, 76.3, 30.0, 0.0, 5.0, 10.0, 1),
    ("PSA", "Prostate-specific antigen", "ug/L", 18.1, 72.4, 25.0, 0.0, 4.0, 4.0, 2),
    ("AMYLASE", "Amylase", "U/L", 8.7, 28.3, 30.0, 28.0, 100.0, 300.0, 0),
    ("LIPASE", "Lipase", "U/L", 15.0, 38.0, 25.0, 13.0, 60.0, 180.0, 0),
]

PLATFORM_TABLE = [
    ("AUREXA-C9", "Aurexa C9 clinical chemistry", "CHEMISTRY", 1.00),
    ("AUREXA-I4", "Aurexa i4 immunoassay", "IMMUNOASSAY", 1.35),
    ("NORDLYS-8000", "Nordlys 8000 integrated chemistry", "CHEMISTRY", 0.88),
    ("VELLAMO-HX", "Vellamo HX haematology", "HAEMATOLOGY", 0.95),
    ("CALDERA-POC", "Caldera point-of-care panel", "POINT_OF_CARE", 1.80),
]

PLATFORM_PANEL = {
    "CHEMISTRY": ["SODIUM", "POTASSIUM", "CHLORIDE", "CO2", "GLUCOSE", "UREA", "CREAT",
                  "URATE", "CALCIUM", "MAGNESIUM", "PHOSPHATE", "TPROT", "ALBUMIN",
                  "TBIL", "ALT", "AST", "ALP", "GGT", "LDH", "CK", "CHOL", "TRIG",
                  "HDL", "IRON", "AMYLASE", "LIPASE", "CRP"],
    "IMMUNOASSAY": ["FERRITIN", "TSH", "FT4", "HSTNI", "PSA", "HBA1C", "CRP"],
    "HAEMATOLOGY": ["HB", "PLT", "WBC"],
    "POINT_OF_CARE": ["SODIUM", "POTASSIUM", "GLUCOSE", "CREAT", "HB", "HSTNI", "CRP"],
}

SITE_NAMES = [
    "Brackenhill General", "Carrow Vale Hospital", "Dunmere Royal Infirmary",
    "Eastmoor University Hospital", "Fenwick Park Medical Centre",
    "Glaisdale District Hospital", "Harrowgate Teaching Hospital",
    "Inverlea Regional Laboratory", "Kestrelford Health Campus",
    "Larkmead Community Hospital",
]

# A rule is the set of component rules a run is judged against. Each component is
# (code, limit in control standard deviations, how many observations, whether they
# must be on the same side, and whether the observations come from one run or run
# after run).
QC_RULE_TABLE = [
    ("1_2S", "1:2s on a single control", [("1_2S", 2.0, 1, False, "WITHIN_RUN")]),
    ("1_25S", "1:2.5s on a single control", [("1_25S", 2.5, 1, False, "WITHIN_RUN")]),
    ("1_3S", "1:3s on a single control", [("1_3S", 3.0, 1, False, "WITHIN_RUN")]),
    ("1_35S", "1:3.5s on a single control", [("1_35S", 3.5, 1, False, "WITHIN_RUN")]),
    ("1_3S/2_2S/R_4S", "Westgard short multirule",
     [("1_3S", 3.0, 1, False, "WITHIN_RUN"), ("2_2S", 2.0, 2, True, "WITHIN_RUN"),
      ("R_4S", 2.0, 2, False, "RANGE")]),
    ("1_3S/2_2S/R_4S/4_1S/10X", "Westgard full multirule",
     [("1_3S", 3.0, 1, False, "WITHIN_RUN"), ("2_2S", 2.0, 2, True, "WITHIN_RUN"),
      ("R_4S", 2.0, 2, False, "RANGE"), ("4_1S", 1.0, 4, True, "ACROSS_RUNS"),
      ("10X", 0.0, 10, True, "ACROSS_RUNS")]),
    ("1_3S/2OF3_2S/R_4S/3_1S/6X", "Westgard multirule for three controls",
     [("1_3S", 3.0, 1, False, "WITHIN_RUN"), ("2OF3_2S", 2.0, 3, True, "TWO_OF_THREE"),
      ("R_4S", 2.0, 2, False, "RANGE"), ("3_1S", 1.0, 3, True, "ACROSS_RUNS"),
      ("6X", 0.0, 6, True, "ACROSS_RUNS")]),
]

SCENARIO_WEIGHTS = [
    ("CLEAN", 640), ("HIGH_IMPRECISION", 170), ("HIGH_BIAS", 170), ("LOW_SIGMA", 170),
    ("WORLD_CLASS", 150), ("UNDER_POWERED_QC", 170), ("OVER_REJECTING_QC", 150),
    ("WASTEFUL_QC", 140), ("HIGH_PATIENT_RISK", 150), ("HIGH_UNCERTAINTY", 150),
    ("RULE_VIOLATION", 170), ("SHIFT", 170), ("TREND", 170), ("LOT_SHIFT", 160),
    ("WIDE_CONTROL_SD", 150), ("EQA_FAIL", 160), ("EQA_UNSUCCESSFUL", 150),
    ("RI_NOT_VERIFIED", 140), ("COMPARABILITY_FAIL", 160),
    ("CALIBRATOR_DOMINATES", 140), ("SPARSE_QC", 130),
]


# --------------------------------------------------------------------------- #
# Statistics (identical to the service's)                                     #
# --------------------------------------------------------------------------- #
def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def t_critical(degrees_of_freedom: int) -> float:
    """Student's t at 97.5 per cent, interpolated in 1/df between tabulated points."""
    if degrees_of_freedom < 1:
        return float("inf")
    keys = sorted(T_CRITICAL_975)
    if degrees_of_freedom >= keys[-1]:
        return 1.960
    if degrees_of_freedom in T_CRITICAL_975:
        return T_CRITICAL_975[degrees_of_freedom]
    lower = max(k for k in keys if k < degrees_of_freedom)
    upper = min(k for k in keys if k > degrees_of_freedom)
    span = 1.0 / lower - 1.0 / upper
    weight = (1.0 / lower - 1.0 / degrees_of_freedom) / span
    return T_CRITICAL_975[lower] + weight * (T_CRITICAL_975[upper] - T_CRITICAL_975[lower])


def mean_of(values: list[float]) -> float:
    return sum(values) / len(values)


def sd_of(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    average = mean_of(values)
    return math.sqrt(sum((v - average) ** 2 for v in values) / (len(values) - 1))


def ols_slope(values: list[float]) -> tuple[float, float, int]:
    """Least-squares slope of a series against its index, with the slope's error."""
    n = len(values)
    if n < 3:
        return 0.0, 0.0, 0
    xs = list(range(n))
    x_bar = mean_of([float(x) for x in xs])
    y_bar = mean_of(values)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    sxy = sum((xs[i] - x_bar) * (values[i] - y_bar) for i in range(n))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    residual = sum((values[i] - intercept - slope * xs[i]) ** 2 for i in range(n))
    standard_error = math.sqrt(residual / (n - 2) / sxx) if residual > 0 else 0.0
    return slope, standard_error, n - 2


def welch(first: list[float], second: list[float]) -> tuple[float, float, int]:
    """Welch's unequal-variance comparison of two means: step, t and its df."""
    if len(first) < 2 or len(second) < 2:
        return 0.0, 0.0, 0
    v1 = sd_of(first) ** 2 / len(first)
    v2 = sd_of(second) ** 2 / len(second)
    step = mean_of(second) - mean_of(first)
    if v1 + v2 <= 0:
        return step, 0.0, 0
    t_value = step / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(first) - 1) + v2 ** 2 / (len(second) - 1))
    return step, t_value, max(1, int(round(df)))


def deming_fit(xs: list[float], ys: list[float], lam: float) -> tuple[float, float]:
    """Deming regression: both methods carry error, in the ratio lambda = var(y)/var(x).

    Ordinary least squares assumes the comparative method is error-free. It never is,
    and the consequence is a slope biased towards zero -- which is read as proportional
    bias that is not there.
    """
    n = len(xs)
    x_bar = mean_of(xs)
    y_bar = mean_of(ys)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    syy = sum((y - y_bar) ** 2 for y in ys)
    sxy = sum((xs[i] - x_bar) * (ys[i] - y_bar) for i in range(n))
    if abs(sxy) < 1e-15:
        return 0.0, y_bar
    discriminant = (syy - lam * sxx) ** 2 + 4.0 * lam * sxy ** 2
    slope = ((syy - lam * sxx) + math.sqrt(discriminant)) / (2.0 * sxy)
    return slope, y_bar - slope * x_bar


def deming_jackknife(xs: list[float], ys: list[float],
                     lam: float) -> tuple[float, float, float, float]:
    """Linnet's jackknife standard errors for the Deming slope and intercept."""
    n = len(xs)
    slope, intercept = deming_fit(xs, ys, lam)
    slopes = []
    intercepts = []
    for index in range(n):
        sub_x = xs[:index] + xs[index + 1:]
        sub_y = ys[:index] + ys[index + 1:]
        partial_slope, partial_intercept = deming_fit(sub_x, sub_y, lam)
        slopes.append(n * slope - (n - 1) * partial_slope)
        intercepts.append(n * intercept - (n - 1) * partial_intercept)
    return (slope, sd_of(slopes) / math.sqrt(n),
            intercept, sd_of(intercepts) / math.sqrt(n))


# --------------------------------------------------------------------------- #
# Quality-control power functions                                             #
# --------------------------------------------------------------------------- #
def component_power(component: dict[str, Any], measurements: int,
                    shift_sd: float) -> float:
    """The chance one component rule rejects a run under a systematic shift.

    Closed forms rather than the published charts, so the same number comes out of the
    generator and the service. The shift is in control standard deviations.
    """
    limit = component["limit_sd"]
    length = component["length"]
    mode = component["mode"]
    high = 1.0 - normal_cdf(limit - shift_sd)
    low = normal_cdf(-limit - shift_sd)
    if mode == "WITHIN_RUN" and length == 1:
        return 1.0 - (1.0 - high - low) ** measurements
    if mode == "WITHIN_RUN":
        if measurements < length:
            return 0.0
        return high ** length + low ** length
    if mode == "RANGE":
        if measurements < 2:
            return 0.0
        return (1.0 - (1.0 - high) ** measurements - (1.0 - low) ** measurements
                + (1.0 - high - low) ** measurements)
    if mode == "TWO_OF_THREE":
        if measurements < 3:
            return 0.0
        return (3.0 * high ** 2 * (1.0 - high) + high ** 3
                + 3.0 * low ** 2 * (1.0 - low) + low ** 3)
    return high ** length + low ** length


def rule_power(components: list[dict[str, Any]], measurements: int,
               shift_sd: float) -> float:
    """The chance the whole rule rejects.

    The components are combined as though they were independent, which is the standard
    treatment and is an approximation: 1:3s and 2:2s look at the same observations, so
    the union is slightly overstated. It is stated here rather than hidden because the
    overstatement is on the side of believing the control is better than it is.
    """
    survival = 1.0
    for component in components:
        survival *= 1.0 - component_power(component, measurements, shift_sd)
    return 1.0 - survival


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_analytes() -> list[dict[str, Any]]:
    out = []
    for code, name, unit, cv_i, cv_g, regulatory, low, high, decision, decimals \
            in ANALYTE_TABLE:
        imprecision_goal = DESIRABLE_IMPRECISION_FRACTION * cv_i
        bias_goal = DESIRABLE_BIAS_FRACTION * math.sqrt(cv_i ** 2 + cv_g ** 2)
        out.append({
            "analyte_id": code,
            "name": name,
            "unit": unit,
            "within_subject_cv_pct": cv_i,
            "between_subject_cv_pct": cv_g,
            "desirable_imprecision_pct": round(imprecision_goal, 4),
            "desirable_bias_pct": round(bias_goal, 4),
            "desirable_total_error_pct": round(
                TOTAL_ERROR_COVERAGE * imprecision_goal + bias_goal, 4),
            "regulatory_total_error_pct": regulatory,
            "reference_low": low,
            "reference_high": high,
            "medical_decision_level": decision,
            "decimals": decimals,
            "note": f"Within-subject variation {cv_i} per cent and between-subject "
                    f"{cv_g} per cent, so the desirable imprecision is "
                    f"{imprecision_goal:.2f} per cent and the desirable bias "
                    f"{bias_goal:.2f} per cent.",
        })
    return out


def build_platforms() -> list[dict[str, Any]]:
    return [{"platform_id": code, "name": name, "discipline": discipline,
             "imprecision_factor": factor,
             "panel": list(PLATFORM_PANEL[discipline]),
             "note": f"{name}: {len(PLATFORM_PANEL[discipline])} measurands, typical "
                     f"imprecision {factor:.2f} times the desirable goal."}
            for code, name, discipline, factor in PLATFORM_TABLE]


def build_qc_rules() -> list[dict[str, Any]]:
    out = []
    for code, name, components in QC_RULE_TABLE:
        out.append({
            "rule_id": code,
            "name": name,
            "components": [{"code": c[0], "limit_sd": c[1], "length": c[2],
                            "same_side": c[3], "mode": c[4]} for c in components],
            "minimum_measurements": max(
                c[2] if c[4] in ("WITHIN_RUN", "TWO_OF_THREE") else 1
                for c in components) if components else 1,
            "note": name,
        })
    return out


def build_sites(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    for index, name in enumerate(SITE_NAMES[:SITE_COUNT]):
        out.append({
            "site_id": f"SITE-{index + 101}",
            "name": name,
            "accreditation": rng.choice(["ISO 15189", "ISO 15189", "CAP"]),
            "daily_requests": rng.randint(1200, 14000),
            "note": f"{name}: accredited laboratory reporting to the network.",
        })
    return out


def build_instruments(rng: random.Random, sites: list[dict[str, Any]],
                      platforms: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for index in range(INSTRUMENT_COUNT):
        site = sites[index % len(sites)]
        platform = rng.choices(platforms, weights=[30, 20, 25, 15, 10], k=1)[0]
        out.append({
            "instrument_id": f"ANZ-{index + 2001}",
            "site_id": site["site_id"],
            "platform_id": platform["platform_id"],
            "serial": f"{platform['platform_id']}-{rng.randint(100000, 999999)}",
            "commissioned_year": rng.randint(2017, 2026),
            "is_site_reference": False,
            "note": f"{platform['name']} at {site['name']}.",
        })
    # One analyser per site and platform is the comparator everything else is
    # measured against, because a network that cannot say which result is the
    # reference cannot say that two analysers disagree.
    seen: set[tuple[str, str]] = set()
    for row in out:
        key = (row["site_id"], row["platform_id"])
        if key not in seen:
            seen.add(key)
            row["is_site_reference"] = True
    return out


def scenario_list(count: int) -> list[str]:
    names = [name for name, _ in SCENARIO_WEIGHTS]
    weights = [weight for _, weight in SCENARIO_WEIGHTS]
    total = sum(weights)
    out: list[str] = []
    for name, weight in zip(names, weights):
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop(out.index("CLEAN"))
    while len(out) < count:
        out.append("CLEAN")
    return out


# --------------------------------------------------------------------------- #
# The record set: one measurand on one analyser                               #
# --------------------------------------------------------------------------- #
def control_levels_for(analyte: dict[str, Any], count: int) -> list[float]:
    """Control concentrations that straddle the reporting range and the decision point."""
    low = analyte["reference_low"]
    high = analyte["reference_high"]
    span = max(high - low, high * 0.5, 1e-6)
    first = max(low + 0.25 * span, high * 0.12)
    second = high + 0.8 * span
    if count == 2:
        targets = [first, second]
    else:
        targets = [first, low + 0.9 * span, second]
    decimals = analyte["decimals"]
    return [round(t, decimals + 2) for t in targets]


def build_procedure(rng: random.Random, index: int, scenario: str,
                    analyte: dict[str, Any], instrument: dict[str, Any],
                    platform: dict[str, Any], anchor: datetime) -> dict[str, Any]:
    imprecision_goal = analyte["desirable_imprecision_pct"]
    bias_goal = analyte["desirable_bias_pct"]
    regulatory = analyte["regulatory_total_error_pct"]

    if scenario == "OVER_REJECTING_QC":
        rule_id = rng.choice(["1_2S", "1_2S", "1_25S"])
    elif scenario == "UNDER_POWERED_QC":
        rule_id = rng.choice(["1_35S", "1_3S"])
    elif scenario == "WASTEFUL_QC":
        rule_id = rng.choice(["1_3S/2_2S/R_4S/4_1S/10X", "1_3S/2OF3_2S/R_4S/3_1S/6X"])
    elif scenario == "RULE_VIOLATION":
        rule_id = rng.choice(["1_3S", "1_3S/2_2S/R_4S", "1_3S/2_2S/R_4S/4_1S/10X"])
    else:
        rule_id = rng.choices(
            ["1_3S", "1_3S/2_2S/R_4S", "1_3S/2_2S/R_4S/4_1S/10X",
             "1_3S/2OF3_2S/R_4S/3_1S/6X", "1_25S"],
            weights=[22, 30, 28, 12, 8], k=1)[0]
    level_count = 3 if rule_id == "1_3S/2OF3_2S/R_4S/3_1S/6X" else 2

    # ---- the method's own performance ------------------------------------
    bias_pct = rng.gauss(0.0, 0.45) * bias_goal
    if scenario == "HIGH_BIAS":
        bias_pct = rng.choice([-1.0, 1.0]) * bias_goal * rng.uniform(1.35, 2.6)
    # What an analyser actually achieves is set by the chemistry, not by the biology.
    # Methods are built to sit at four to six sigma against the regulatory limit, which
    # for a measurand with wide biological variation is far tighter than the desirable
    # goal, and for a tightly regulated one is looser.
    achievable = min(imprecision_goal, regulatory / 5.0)
    cv_pct = achievable * platform["imprecision_factor"] * rng.uniform(0.6, 1.15)
    if scenario == "HIGH_IMPRECISION":
        cv_pct = achievable * platform["imprecision_factor"] * rng.uniform(1.6, 3.0)
    elif scenario in ("LOW_SIGMA", "WORLD_CLASS", "UNDER_POWERED_QC",
                      "HIGH_PATIENT_RISK", "WASTEFUL_QC"):
        target_sigma = {"LOW_SIGMA": rng.uniform(1.5, 2.8),
                        "WORLD_CLASS": rng.uniform(6.4, 9.5),
                        "UNDER_POWERED_QC": rng.uniform(3.1, 3.9),
                        "HIGH_PATIENT_RISK": rng.uniform(3.0, 3.8),
                        "WASTEFUL_QC": rng.uniform(6.6, 10.0)}[scenario]
        cv_pct = max(0.05, (regulatory - abs(bias_pct)) / target_sigma)
    # No analyser achieves a control coefficient of variation above the middle teens,
    # and a control mean fewer than six standard deviations above zero would produce
    # measured concentrations below zero, which no analyser reports either.
    cv_pct = max(0.05, min(cv_pct, 15.0))

    # ---- the control material --------------------------------------------
    assigned_claim = imprecision_goal * rng.uniform(0.75, 1.2)
    if scenario == "WIDE_CONTROL_SD":
        assigned_claim = cv_pct * rng.uniform(0.35, 0.65)
    assigned_claim = max(0.05, assigned_claim)

    runs = RUNS_IN_WINDOW
    if scenario == "SPARSE_QC":
        runs = rng.randint(8, MIN_QC_POINTS - 2)
    lot_change_run = None
    if scenario == "LOT_SHIFT":
        lot_change_run = rng.randint(10, 20)

    targets = control_levels_for(analyte, level_count)
    decimals = analyte["decimals"]
    levels = []
    for position, target in enumerate(targets):
        assigned_sd = max(10.0 ** -(decimals + 3), assigned_claim / 100.0 * target)
        laboratory_sd = max(10.0 ** -(decimals + 3), cv_pct / 100.0 * target)
        # The laboratory's own mean comes from a hundred-and-twenty-point establishment
        # period, so it carries that period's estimation error and not none at all.
        laboratory_mean = (target * (1.0 + bias_pct / 100.0)
                           + rng.gauss(0.0, laboratory_sd / math.sqrt(120.0)))
        series = []
        for run in range(runs):
            z = rng.gauss(0.0, 1.0)
            if scenario == "SHIFT" and run >= runs // 2:
                z += rng.uniform(1.5, 2.4) * (1 if position % 2 == 0 else 1)
            if scenario == "TREND":
                z += rng.uniform(0.10, 0.17) * run
            if lot_change_run is not None and run >= lot_change_run:
                z += rng.uniform(1.2, 2.2)
            series.append(round(laboratory_mean + z * laboratory_sd, decimals + 3))
        if scenario == "RULE_VIOLATION" and position == 0:
            hit = rng.randint(2, runs - 2)
            series[hit] = round(laboratory_mean
                                + rng.choice([-1.0, 1.0]) * rng.uniform(3.2, 4.6)
                                * laboratory_sd, decimals + 3)
        levels.append({
            "level_id": f"L{position + 1}",
            "control_lot": f"QC{rng.randint(10000, 99999)}-{position + 1}",
            "assigned_mean": round(target, decimals + 2),
            "assigned_sd": round(assigned_sd, decimals + 4),
            "laboratory_mean": round(laboratory_mean, decimals + 3),
            "laboratory_sd": round(laboratory_sd, decimals + 4),
            "results": series,
        })

    # ---- external quality assessment -------------------------------------
    events = []
    peer_cv = rng.uniform(2.5, 8.0)
    for event in range(EQA_EVENT_COUNT):
        true_value = round(analyte["reference_high"] * rng.uniform(0.6, 1.9),
                           decimals + 2)
        peer_mean = round(true_value * (1.0 + rng.gauss(0.0, 0.004)), decimals + 3)
        peer_sd = max(10.0 ** -(decimals + 3), peer_cv / 100.0 * true_value)
        result = true_value * (1.0 + bias_pct / 100.0
                               + rng.gauss(0.0, cv_pct / 100.0))
        failing = ((scenario == "EQA_FAIL" and event == EQA_EVENT_COUNT - 1)
                   or (scenario == "EQA_UNSUCCESSFUL"
                       and event in (EQA_EVENT_COUNT - 1, EQA_EVENT_COUNT - 3)))
        if failing:
            result = peer_mean + rng.choice([-1.0, 1.0]) * rng.uniform(3.4, 5.2) * peer_sd
        events.append({
            "event_id": f"EQA-2026-{event + 1:02d}",
            "collected_utc": iso_utc(anchor - timedelta(days=28 * (EQA_EVENT_COUNT - event))),
            "result": round(result, decimals + 3),
            "peer_mean": peer_mean,
            "peer_sd": round(peer_sd, decimals + 4),
            "peer_laboratories": rng.randint(28, 540),
        })

    outside = rng.choices([0, 1], weights=[72, 28], k=1)[0]
    if scenario == "RI_NOT_VERIFIED":
        outside = rng.randint(REFERENCE_INTERVAL_MAX_OUTSIDE + 1, 6)

    # The calibrator's uncertainty comes down the traceability chain from the reference
    # material, so it scales with how tightly the measurand is defined rather than with
    # how well this analyser happens to run.
    calibrator_uncertainty = regulatory * rng.uniform(0.04, 0.16)
    if scenario == "HIGH_UNCERTAINTY":
        calibrator_uncertainty = regulatory * rng.uniform(0.55, 0.85)
    elif scenario == "CALIBRATOR_DOMINATES":
        calibrator_uncertainty = 1.5 * math.sqrt(cv_pct ** 2 + bias_pct ** 2)

    patients = rng.randint(12, 90)
    if scenario == "HIGH_PATIENT_RISK":
        patients = rng.randint(130, 320)

    return {
        "procedure_id": f"MP-{index + 60001}",
        "analyte_id": analyte["analyte_id"],
        "instrument_id": instrument["instrument_id"],
        "site_id": instrument["site_id"],
        "platform_id": instrument["platform_id"],
        "reagent_lot": f"RG{rng.randint(100000, 999999)}",
        "calibrator_lot": f"CAL{rng.randint(10000, 99999)}",
        "calibrator_uncertainty_pct": round(max(0.01, calibrator_uncertainty), 4),
        "qc_rule_id": rule_id,
        "runs_per_day": rng.choices([1, 2, 3, 4], weights=[34, 34, 20, 12], k=1)[0],
        "patients_per_run": patients,
        "reagent_lot_change_run": lot_change_run,
        "levels": levels,
        "eqa_events": events,
        "reference_interval_study": {
            "specimens": REFERENCE_INTERVAL_N,
            "outside_interval": outside,
            "method": "CLSI EP28-A3c transference, twenty reference individuals",
        },
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": [],
    }


def build_comparison(rng: random.Random, index: int, procedure: dict[str, Any],
                     reference: dict[str, Any], analyte: dict[str, Any],
                     anchor: datetime) -> dict[str, Any]:
    """Forty paired specimens measured on this analyser and on the site's reference."""
    decimals = analyte["decimals"]
    decision = max(analyte["medical_decision_level"], analyte["reference_high"] * 0.05)
    low = max(analyte["reference_low"], analyte["reference_high"] * 0.15)
    high = analyte["reference_high"] * 2.4
    test_cv = max(0.2, procedure["levels"][0]["laboratory_sd"]
                  / max(procedure["levels"][0]["assigned_mean"], 1e-9) * 100.0)
    reference_cv = max(0.2, reference["levels"][0]["laboratory_sd"]
                       / max(reference["levels"][0]["assigned_mean"], 1e-9) * 100.0)

    if procedure["synthetic_scenario"] == "COMPARABILITY_FAIL":
        wanted = (analyte["desirable_bias_pct"] * rng.uniform(1.8, 3.4) / 100.0
                  * decision * rng.choice([-1.0, 1.0]))
        slope = 1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.035, 0.10)
        intercept = wanted - (slope - 1.0) * decision
        if intercept < -0.25 * low:
            # A constant offset that large would drive the bottom of the measuring
            # interval below zero, so the disagreement is made proportional instead.
            slope = 1.0 + wanted / decision
            intercept = 0.0
    else:
        slope = 1.0 + rng.gauss(0.0, 0.006)
        intercept = rng.gauss(0.0, 0.0015) * decision

    # The measurement error is applied proportionally, which is both how an analyser
    # behaves above its quantitation limit and what keeps a measured concentration
    # from coming out below zero at the bottom of the interval.
    reference_sigma = math.log1p(reference_cv / 100.0)
    test_sigma = math.log1p(test_cv / 100.0)
    reference_values = []
    test_values = []
    for point in range(COMPARISON_POINTS):
        true_value = low * (high / low) ** (point / (COMPARISON_POINTS - 1.0))
        reference_values.append(round(
            true_value * math.exp(rng.gauss(0.0, reference_sigma)), decimals + 3))
        test_values.append(round(
            (intercept + slope * true_value) * math.exp(rng.gauss(0.0, test_sigma)),
            decimals + 3))
    return {
        "comparison_id": f"CMP-{index + 40001}",
        "procedure_id": procedure["procedure_id"],
        "reference_procedure_id": reference["procedure_id"],
        "analyte_id": analyte["analyte_id"],
        "site_id": procedure["site_id"],
        "performed_utc": iso_utc(anchor - timedelta(days=rng.randint(10, 200))),
        "specimens": COMPARISON_POINTS,
        "reference_values": reference_values,
        "test_values": test_values,
    }


# --------------------------------------------------------------------------- #
# Derived truth: the same statistics the service computes                     #
# --------------------------------------------------------------------------- #
def series_violations(levels: list[dict[str, Any]],
                      components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the control rules over the control results that were actually obtained.

    A rule's power function says what it would catch. This says what it did catch,
    which is a different question and the one a reviewer is asked at an inspection.
    """
    zeds = []
    for level in levels:
        spread = level["laboratory_sd"] or 1.0
        zeds.append([(value - level["laboratory_mean"]) / spread
                     for value in level["results"]])
    runs = min(len(z) for z in zeds) if zeds else 0
    out: list[dict[str, Any]] = []
    for component in components:
        code = component["code"]
        limit = component["limit_sd"]
        length = component["length"]
        mode = component["mode"]
        if mode == "WITHIN_RUN" and length == 1:
            for run in range(runs):
                for position, level in enumerate(levels):
                    if abs(zeds[position][run]) > limit:
                        out.append({"run": run + 1, "level_id": level["level_id"],
                                    "rule": code, "kind": "LIMIT"})
        elif mode == "WITHIN_RUN":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if (sum(1 for z in column if z > limit) >= length
                        or sum(1 for z in column if z < -limit) >= length):
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        elif mode == "RANGE":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if max(column) > limit and min(column) < -limit:
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        elif mode == "TWO_OF_THREE":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if len(column) < length:
                    continue
                if (sum(1 for z in column if z > limit) >= 2
                        or sum(1 for z in column if z < -limit) >= 2):
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        else:
            for position, level in enumerate(levels):
                series = zeds[position]
                for run in range(length - 1, len(series)):
                    window = series[run - length + 1:run + 1]
                    if all(z > limit for z in window) or all(z < -limit for z in window):
                        out.append({"run": run + 1, "level_id": level["level_id"],
                                    "rule": code, "kind": "TREND"})
    out.sort(key=lambda v: (v["run"], v["rule"], v["level_id"] or ""))
    # A limit rule stops the run; a trend rule says to look at the chart. Reporting
    # them together is how a quality system ends up with a thousand open incidents
    # and no idea which of them released a wrong result.
    return out


def evaluate(procedure: dict[str, Any], analyte: dict[str, Any], rule: dict[str, Any],
             comparison: dict[str, Any] | None,
             reference_cv_pct: float | None) -> dict[str, Any]:
    """Everything the laboratory needs to know about one measurand on one analyser."""
    levels = procedure["levels"]
    decimals = analyte["decimals"]
    level_views = []
    for level in levels:
        values = level["results"]
        count = len(values)
        average = mean_of(values) if count else 0.0
        spread = sd_of(values)
        zeds = [(v - level["laboratory_mean"]) / (level["laboratory_sd"] or 1.0)
                for v in values]
        slope, slope_error, degrees = ols_slope(zeds)
        drift = slope * max(count - 1, 0)
        trending = (degrees > 0 and slope_error > 0
                    and abs(slope / slope_error) > t_critical(degrees)
                    and abs(drift) >= 1.0)
        level_views.append({
            "level_id": level["level_id"],
            "control_lot": level["control_lot"],
            "points": count,
            "observed_mean": average,
            "observed_sd": spread,
            "observed_cv_pct": spread / average * 100.0 if average else 0.0,
            "assigned_mean": level["assigned_mean"],
            "assigned_sd": level["assigned_sd"],
            "laboratory_mean": level["laboratory_mean"],
            "laboratory_sd": level["laboratory_sd"],
            "sd_ratio": spread / level["assigned_sd"] if level["assigned_sd"] else 0.0,
            "drift_sd_over_window": drift,
            "drift_t": slope / slope_error if slope_error else 0.0,
            "drifting": trending,
        })

    total_points = sum(v["points"] for v in level_views)
    decision = analyte["medical_decision_level"]
    chosen = min(range(len(level_views)),
                 key=lambda i: (abs(level_views[i]["assigned_mean"] - decision),
                                level_views[i]["level_id"]))
    decision_level = level_views[chosen]
    cv_pct = decision_level["observed_cv_pct"]

    # ---- bias, which comes from the peer group and not from the control --------
    deviations = [(e["result"] - e["peer_mean"]) / e["peer_mean"] * 100.0
                  for e in procedure["eqa_events"]]
    bias_pct = mean_of(deviations)
    bias_error = sd_of(deviations) / math.sqrt(len(deviations)) if deviations else 0.0

    # ---- the sigma metric -------------------------------------------------
    regulatory = analyte["regulatory_total_error_pct"]
    biological = analyte["desirable_total_error_pct"]
    sigma = (regulatory - abs(bias_pct)) / cv_pct if cv_pct > 0 else 0.0
    sigma_biological = (biological - abs(bias_pct)) / cv_pct if cv_pct > 0 else 0.0
    critical_shift = max(0.0, sigma - TOTAL_ERROR_COVERAGE)

    components = rule["components"]
    measurements = len(levels)
    detection = rule_power(components, measurements, critical_shift) \
        if critical_shift > 0 else 0.0
    false_rejection = rule_power(components, measurements, 0.0)
    unreliable = ((1.0 / detection - 0.5) * procedure["patients_per_run"]
                  if detection > 1e-9 else None)

    # ---- measurement uncertainty, ISO/TS 20914 ----------------------------
    u_imprecision = cv_pct
    u_bias = math.sqrt(bias_pct ** 2 + bias_error ** 2)
    u_calibrator = procedure["calibrator_uncertainty_pct"]
    u_combined = math.sqrt(u_imprecision ** 2 + u_bias ** 2 + u_calibrator ** 2)
    expanded = COVERAGE_FACTOR * u_combined

    # ---- external quality assessment --------------------------------------
    eqa_views = []
    for event in procedure["eqa_events"]:
        z = ((event["result"] - event["peer_mean"]) / event["peer_sd"]
             if event["peer_sd"] else 0.0)
        deviation = (event["result"] - event["peer_mean"]) / event["peer_mean"] * 100.0
        eqa_views.append({
            "event_id": event["event_id"],
            "collected_utc": event["collected_utc"],
            "result": event["result"],
            "peer_mean": event["peer_mean"],
            "peer_sd": event["peer_sd"],
            "peer_laboratories": event["peer_laboratories"],
            "z_score": z,
            "deviation_pct": deviation,
            "acceptable": abs(z) <= EQA_Z_UNACCEPTABLE and abs(deviation) <= regulatory,
        })
    recent = eqa_views[-EQA_WINDOW_FOR_PERFORMANCE:]
    recent_failures = sum(1 for e in recent if not e["acceptable"])

    # ---- is the control stable, stepping or drifting? ---------------------
    # A step and a drift each make the other's test significant, so both are fitted
    # and the one that explains more of the scatter is the one reported. Two means and
    # a line cost the same two parameters, which is what makes the residual sums
    # comparable without an information criterion.
    lot_change = procedure["reagent_lot_change_run"]
    level = levels[chosen]
    spread = level["laboratory_sd"] or 1.0
    zeds = [(v - level["laboratory_mean"]) / spread for v in level["results"]]
    count = len(zeds)
    split = lot_change if lot_change is not None else count // 2
    step, t_value, degrees = (welch(zeds[:split], zeds[split:])
                              if 1 < split < count - 1 else (0.0, 0.0, 0))
    stepped = (degrees > 0 and abs(t_value) > t_critical(degrees)
               and abs(step) >= SHIFT_MATERIALITY_SD)
    slope, slope_error, slope_degrees = ols_slope(zeds)
    drift = slope * max(count - 1, 0)
    drifting = (slope_degrees > 0 and slope_error > 0
                and abs(slope / slope_error) > t_critical(slope_degrees)
                and abs(drift) >= DRIFT_MATERIALITY_SD)
    if 1 < split < count - 1:
        before, after = zeds[:split], zeds[split:]
        residual_step = (sum((v - mean_of(before)) ** 2 for v in before)
                         + sum((v - mean_of(after)) ** 2 for v in after))
    else:
        residual_step = float("inf")
    line = mean_of(zeds) - slope * (count - 1) / 2.0 if count else 0.0
    residual_drift = sum((zeds[i] - line - slope * i) ** 2 for i in range(count))
    if stepped and drifting:
        pattern = "STEP" if residual_step <= residual_drift else "DRIFT"
    elif stepped:
        pattern = "STEP"
    elif drifting:
        pattern = "DRIFT"
    else:
        pattern = "STABLE"
    if lot_change is not None and stepped:
        pattern = "STEP"

    violations = series_violations(levels, components)

    # ---- comparison with the site's reference analyser ---------------------
    comparison_view = None
    if comparison is not None and reference_cv_pct:
        xs = comparison["reference_values"]
        ys = comparison["test_values"]
        lam = (cv_pct / reference_cv_pct) ** 2 if reference_cv_pct > 0 else 1.0
        slope, slope_error, intercept, intercept_error = deming_jackknife(xs, ys, lam)
        level = max(decision, 1e-9)
        predicted = intercept + slope * level
        differences = [ys[i] - xs[i] for i in range(len(xs))]
        comparison_view = {
            "comparison_id": comparison["comparison_id"],
            "reference_procedure_id": comparison["reference_procedure_id"],
            "specimens": len(xs),
            "lambda": lam,
            "slope": slope,
            "slope_ci_low": slope - t_critical(len(xs) - 2) * slope_error,
            "slope_ci_high": slope + t_critical(len(xs) - 2) * slope_error,
            "intercept": intercept,
            "intercept_ci_low": intercept - t_critical(len(xs) - 2) * intercept_error,
            "intercept_ci_high": intercept + t_critical(len(xs) - 2) * intercept_error,
            "decision_level": decision,
            "predicted_at_decision_level": predicted,
            "bias_at_decision_level_pct": (predicted - level) / level * 100.0,
            "mean_difference": mean_of(differences),
            "difference_sd": sd_of(differences),
            "limit_of_agreement_low": mean_of(differences) - 1.96 * sd_of(differences),
            "limit_of_agreement_high": mean_of(differences) + 1.96 * sd_of(differences),
        }

    return {
        "levels": level_views,
        "total_points": total_points,
        "decision_level_id": decision_level["level_id"],
        "cv_pct": cv_pct,
        "bias_pct": bias_pct,
        "bias_standard_error_pct": bias_error,
        "sigma": sigma,
        "sigma_biological": sigma_biological,
        "critical_systematic_error_sd": critical_shift,
        "measurements_per_run": measurements,
        "probability_of_detection": detection,
        "probability_of_false_rejection": false_rejection,
        "unreliable_results_per_run": unreliable,
        "u_imprecision_pct": u_imprecision,
        "u_bias_pct": u_bias,
        "u_calibrator_pct": u_calibrator,
        "u_combined_pct": u_combined,
        "expanded_uncertainty_pct": expanded,
        "uncertainty_goal_pct": analyte["desirable_imprecision_pct"],
        "uncertainty_limit_pct": analyte["regulatory_total_error_pct"],
        "meets_uncertainty_goal": u_combined <= analyte["desirable_imprecision_pct"],
        "eqa": eqa_views,
        "eqa_recent_failures": recent_failures,
        "split_at_run": split,
        "step_sd": step,
        "step_t": t_value,
        "step_significant": stepped,
        "drift_sd_over_window": drift,
        "drift_t": slope / slope_error if slope_error else 0.0,
        "drift_significant": drifting,
        "residual_step": None if residual_step == float("inf") else residual_step,
        "residual_drift": residual_drift,
        "pattern": pattern,
        "violations": violations,
        "comparison": comparison_view,
        "decimals": decimals,
    }


def derive_flags(procedure: dict[str, Any], analyte: dict[str, Any],
                 rule: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if min(level["points"] for level in view["levels"]) < MIN_QC_POINTS:
        flags.append("INSUFFICIENT_QC_POINTS")
    if view["cv_pct"] > analyte["desirable_imprecision_pct"]:
        flags.append("IMPRECISION_EXCEEDS_GOAL")
    if abs(view["bias_pct"]) > analyte["desirable_bias_pct"]:
        flags.append("BIAS_EXCEEDS_GOAL")
    if abs(view["bias_pct"]) + TOTAL_ERROR_COVERAGE * view["cv_pct"] \
            > analyte["regulatory_total_error_pct"]:
        flags.append("TOTAL_ERROR_EXCEEDS_TEA")
    if view["sigma"] < SIGMA_UNACCEPTABLE:
        flags.append("SIGMA_BELOW_THREE")
    if view["sigma"] >= SIGMA_WORLD_CLASS:
        flags.append("SIGMA_WORLD_CLASS")
    if view["probability_of_detection"] < TARGET_DETECTION_PROBABILITY:
        flags.append("QC_RULE_UNDER_POWERED")
    if view["probability_of_false_rejection"] > MAX_FALSE_REJECTION:
        flags.append("QC_RULE_OVER_REJECTING")
    if view["sigma"] >= SIGMA_WORLD_CLASS and len(rule["components"]) > 1:
        flags.append("QC_DESIGN_WASTEFUL")
    if view["unreliable_results_per_run"] is None \
            or view["unreliable_results_per_run"] > MAX_UNRELIABLE_RESULTS_PER_RUN:
        flags.append("PATIENT_RISK_EXCEEDS_LIMIT")
    if view["expanded_uncertainty_pct"] > analyte["regulatory_total_error_pct"]:
        flags.append("UNCERTAINTY_EXCEEDS_GOAL")
    if view["u_calibrator_pct"] ** 2 \
            > CALIBRATOR_DOMINANCE_SHARE * view["u_combined_pct"] ** 2:
        flags.append("CALIBRATOR_UNCERTAINTY_DOMINATES")
    if any(v["kind"] == "LIMIT" for v in view["violations"]):
        flags.append("WESTGARD_RULE_VIOLATION_IN_SERIES")
    if any(v["kind"] == "TREND" for v in view["violations"]):
        flags.append("CONTROL_TREND_RULE_TRIPPED")
    if view["pattern"] == "STEP":
        if procedure["reagent_lot_change_run"] is not None:
            flags.append("REAGENT_LOT_SHIFT")
        else:
            flags.append("SHIFT_DETECTED")
    elif view["pattern"] == "DRIFT":
        flags.append("TREND_DETECTED")
    if any(level["sd_ratio"] > CONTROL_SD_RATIO_LIMIT for level in view["levels"]):
        flags.append("CONTROL_SD_EXCEEDS_ASSIGNED")
    if view["eqa"] and not view["eqa"][-1]["acceptable"]:
        flags.append("EQA_FAILURE")
    if view["eqa_recent_failures"] >= EQA_FAILURES_UNSUCCESSFUL:
        flags.append("EQA_UNSUCCESSFUL_PERFORMANCE")
    if procedure["reference_interval_study"]["outside_interval"] \
            > REFERENCE_INTERVAL_MAX_OUTSIDE:
        flags.append("REFERENCE_INTERVAL_NOT_VERIFIED")
    comparison = view["comparison"]
    if comparison is not None:
        if abs(comparison["bias_at_decision_level_pct"]) > analyte["desirable_bias_pct"]:
            flags.append("COMPARABILITY_FAILS_AT_DECISION_LEVEL")
        if not comparison["slope_ci_low"] <= 1.0 <= comparison["slope_ci_high"]:
            flags.append("PROPORTIONAL_BIAS_BETWEEN_ANALYSERS")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    analyte_rows = build_analytes()
    platform_rows = build_platforms()
    rule_rows = build_qc_rules()
    site_rows = build_sites(rng)
    instrument_rows = build_instruments(rng, site_rows, platform_rows)
    analytes = {a["analyte_id"]: a for a in analyte_rows}
    platforms = {p["platform_id"]: p for p in platform_rows}
    rules = {r["rule_id"]: r for r in rule_rows}

    # Every analyser's reference procedures first, so that a comparison always has
    # something to be compared against.
    slots: list[tuple[dict[str, Any], str]] = []
    for instrument in instrument_rows:
        panel = platforms[instrument["platform_id"]]["panel"]
        for analyte_id in panel:
            slots.append((instrument, analyte_id))
    rng.shuffle(slots)
    reference_slots = [s for s in slots if s[0]["is_site_reference"]]
    other_slots = [s for s in slots if not s[0]["is_site_reference"]]
    chosen = reference_slots + other_slots
    chosen = chosen[:count]

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    # A procedure that is to fail a method comparison must not be the reference it
    # would be compared against.
    order = sorted(range(count), key=lambda i: 0 if chosen[i][0]["is_site_reference"]
                   else 1)
    assignment: list[str] = [""] * count
    comparable = [i for i in order if not chosen[i][0]["is_site_reference"]]
    reference_only = [i for i in order if chosen[i][0]["is_site_reference"]]
    failing = [s for s in scenarios if s == "COMPARABILITY_FAIL"]
    rest = [s for s in scenarios if s != "COMPARABILITY_FAIL"]
    for position, index in enumerate(comparable):
        assignment[index] = failing[position] if position < len(failing) else ""
    pointer = 0
    for index in range(count):
        if assignment[index]:
            continue
        assignment[index] = rest[pointer]
        pointer += 1
    del reference_only

    procedures = []
    for index in range(count):
        instrument, analyte_id = chosen[index]
        procedures.append(build_procedure(
            rng, index, assignment[index], analytes[analyte_id], instrument,
            platforms[instrument["platform_id"]], anchor))

    instrument_by_id = {i["instrument_id"]: i for i in instrument_rows}
    by_key = {(p["site_id"], p["platform_id"], p["analyte_id"]): p
              for p in procedures
              if instrument_by_id[p["instrument_id"]]["is_site_reference"]}
    reference_ids = {p["procedure_id"] for p in by_key.values()}

    candidates = [p for p in procedures
                  if p["procedure_id"] not in reference_ids
                  and (p["site_id"], p["platform_id"], p["analyte_id"]) in by_key]
    wanted = [p for p in candidates if p["synthetic_scenario"] == "COMPARABILITY_FAIL"]
    others = [p for p in candidates if p["synthetic_scenario"] != "COMPARABILITY_FAIL"]
    rng.shuffle(others)
    selected = wanted + others[:max(0, COMPARISON_STUDIES - len(wanted))]
    selected.sort(key=lambda p: p["procedure_id"])
    comparisons = []
    for position, procedure in enumerate(selected):
        reference = by_key[(procedure["site_id"], procedure["platform_id"],
                            procedure["analyte_id"])]
        comparisons.append(build_comparison(rng, position, procedure, reference,
                                            analytes[procedure["analyte_id"]], anchor))

    # ---- ground truth, from the records' own numbers -----------------------
    by_id = {p["procedure_id"]: p for p in procedures}
    comparison_by_procedure = {c["procedure_id"]: c for c in comparisons}
    cv_cache: dict[str, float] = {}
    for procedure in procedures:
        analyte = analytes[procedure["analyte_id"]]
        decision = analyte["medical_decision_level"]
        pick = min(procedure["levels"],
                   key=lambda lv: (abs(lv["assigned_mean"] - decision), lv["level_id"]))
        average = mean_of(pick["results"])
        cv_cache[procedure["procedure_id"]] = (
            sd_of(pick["results"]) / average * 100.0 if average else 0.0)
    for procedure in procedures:
        analyte = analytes[procedure["analyte_id"]]
        comparison = comparison_by_procedure.get(procedure["procedure_id"])
        reference_cv = None
        if comparison is not None:
            reference_cv = cv_cache.get(comparison["reference_procedure_id"])
        view = evaluate(procedure, analyte, rules[procedure["qc_rule_id"]],
                        comparison, reference_cv)
        procedure["synthetic_expected_flags"] = derive_flags(
            procedure, analyte, rules[procedure["qc_rule_id"]], view)
    del by_id

    policy = {
        "name": "Northfield Pathology Network analytical quality policy",
        "standard": "CLSI C24 (statistical quality control), CLSI EP28-A3c (reference "
                    "intervals), CLSI EP09 and Linnet's Deming regression (method "
                    "comparison), ISO/TS 20914 (measurement uncertainty), ISO 15189, "
                    "the Westgard multirule power functions, and the desirable "
                    "specifications derived from biological variation.",
        "as_of_utc": iso_utc(anchor),
        "target_detection_probability": TARGET_DETECTION_PROBABILITY,
        "max_false_rejection": MAX_FALSE_REJECTION,
        "max_unreliable_results_per_run": MAX_UNRELIABLE_RESULTS_PER_RUN,
        "sigma_unacceptable": SIGMA_UNACCEPTABLE,
        "sigma_world_class": SIGMA_WORLD_CLASS,
        "coverage_factor": COVERAGE_FACTOR,
        "minimum_qc_points": MIN_QC_POINTS,
        "control_sd_ratio_limit": CONTROL_SD_RATIO_LIMIT,
        "shift_significance": SHIFT_SIGNIFICANCE,
        "trend_significance": TREND_SIGNIFICANCE,
        "shift_materiality_sd": SHIFT_MATERIALITY_SD,
        "drift_materiality_sd": DRIFT_MATERIALITY_SD,
        "eqa_z_unacceptable": EQA_Z_UNACCEPTABLE,
        "eqa_window_for_performance": EQA_WINDOW_FOR_PERFORMANCE,
        "eqa_failures_unsuccessful": EQA_FAILURES_UNSUCCESSFUL,
        "reference_interval_specimens": REFERENCE_INTERVAL_N,
        "reference_interval_max_outside": REFERENCE_INTERVAL_MAX_OUTSIDE,
        "calibrator_dominance_share": CALIBRATOR_DOMINANCE_SHARE,
        "total_error_coverage": TOTAL_ERROR_COVERAGE,
        "desirable_imprecision_fraction": DESIRABLE_IMPRECISION_FRACTION,
        "desirable_bias_fraction": DESIRABLE_BIAS_FRACTION,
        "control_measurement_cost": str(dec(CONTROL_MEASUREMENT_COST)),
        "rerun_cost": str(dec(RERUN_COST)),
        "sigma_basis": "REGULATORY",
        "notes": "Synthetic network. The statistics, the rule power functions and the "
                 "quality specifications are the real methods; the laboratories, the "
                 "analysers and the results are invented.",
    }

    return {
        "policy": policy,
        "analytes": analyte_rows,
        "platforms": platform_rows,
        "sites": site_rows,
        "instruments": instrument_rows,
        "qc_rules": rule_rows,
        "procedures": procedures,
        "comparisons": comparisons,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, usable statistics."""
    analytes = {a["analyte_id"]: a for a in body["analytes"]}
    platforms = {p["platform_id"]: p for p in body["platforms"]}
    sites = {s["site_id"]: s for s in body["sites"]}
    instruments = {i["instrument_id"]: i for i in body["instruments"]}
    rules = {r["rule_id"]: r for r in body["qc_rules"]}
    if len(analytes) != len(body["analytes"]):
        raise AssertionError("duplicate analyte_id")
    if len(instruments) != len(body["instruments"]):
        raise AssertionError("duplicate instrument_id")
    for analyte in body["analytes"]:
        if analyte["within_subject_cv_pct"] <= 0 or analyte["between_subject_cv_pct"] <= 0:
            raise AssertionError(f"{analyte['analyte_id']}: biological variation at zero")
        if analyte["regulatory_total_error_pct"] <= 0:
            raise AssertionError(f"{analyte['analyte_id']}: no allowable total error")
        if analyte["reference_high"] <= analyte["reference_low"]:
            raise AssertionError(f"{analyte['analyte_id']}: an inverted reference interval")
    for instrument in body["instruments"]:
        if instrument["site_id"] not in sites:
            raise AssertionError(f"{instrument['instrument_id']}: unknown site")
        if instrument["platform_id"] not in platforms:
            raise AssertionError(f"{instrument['instrument_id']}: unknown platform")
    seen = set()
    pairs = set()
    for procedure in body["procedures"]:
        pid = procedure["procedure_id"]
        if pid in seen:
            raise AssertionError(f"duplicate procedure_id {pid}")
        seen.add(pid)
        key = (procedure["instrument_id"], procedure["analyte_id"])
        if key in pairs:
            raise AssertionError(f"{pid}: the same measurand twice on one analyser")
        pairs.add(key)
        if procedure["analyte_id"] not in analytes:
            raise AssertionError(f"{pid}: unknown measurand")
        if procedure["instrument_id"] not in instruments:
            raise AssertionError(f"{pid}: unknown analyser")
        if procedure["qc_rule_id"] not in rules:
            raise AssertionError(f"{pid}: unknown control rule")
        if procedure["analyte_id"] \
                not in platforms[procedure["platform_id"]]["panel"]:
            raise AssertionError(f"{pid}: the analyser does not run this measurand")
        if not 2 <= len(procedure["levels"]) <= 3:
            raise AssertionError(f"{pid}: a control design with no levels to compare")
        lengths = {len(level["results"]) for level in procedure["levels"]}
        if len(lengths) != 1:
            raise AssertionError(f"{pid}: the control levels have different run counts")
        for level in procedure["levels"]:
            if level["assigned_sd"] <= 0 or level["laboratory_sd"] <= 0:
                raise AssertionError(f"{pid}: a control level with no dispersion")
            if level["assigned_mean"] <= 0:
                raise AssertionError(f"{pid}: a control level at or below zero")
            if any(v <= 0 for v in level["results"]):
                raise AssertionError(f"{pid}: a control result at or below zero")
        if len(procedure["eqa_events"]) != EQA_EVENT_COUNT:
            raise AssertionError(f"{pid}: the wrong number of assessment events")
        for event in procedure["eqa_events"]:
            if event["peer_sd"] <= 0 or event["peer_mean"] <= 0:
                raise AssertionError(f"{pid}: an assessment event with no peer group")
        study = procedure["reference_interval_study"]
        if not 0 <= study["outside_interval"] <= study["specimens"]:
            raise AssertionError(f"{pid}: an impossible transference study")
        if procedure["patients_per_run"] <= 0:
            raise AssertionError(f"{pid}: no patients between control events")
        if procedure["calibrator_uncertainty_pct"] <= 0:
            raise AssertionError(f"{pid}: a calibrator with no uncertainty")
        change = procedure["reagent_lot_change_run"]
        if change is not None and not 1 <= change < len(procedure["levels"][0]["results"]):
            raise AssertionError(f"{pid}: a lot change outside the control window")
    by_id = {p["procedure_id"]: p for p in body["procedures"]}
    seen_comparisons = set()
    for comparison in body["comparisons"]:
        cid = comparison["comparison_id"]
        if cid in seen_comparisons:
            raise AssertionError(f"duplicate comparison_id {cid}")
        seen_comparisons.add(cid)
        if comparison["procedure_id"] not in by_id:
            raise AssertionError(f"{cid}: unknown procedure")
        if comparison["reference_procedure_id"] not in by_id:
            raise AssertionError(f"{cid}: unknown reference procedure")
        if comparison["procedure_id"] == comparison["reference_procedure_id"]:
            raise AssertionError(f"{cid}: a procedure compared with itself")
        if len(comparison["reference_values"]) != len(comparison["test_values"]):
            raise AssertionError(f"{cid}: unpaired specimens")
        if len(comparison["reference_values"]) != COMPARISON_POINTS:
            raise AssertionError(f"{cid}: the wrong number of specimens")
        if any(v <= 0 for v in comparison["reference_values"] + comparison["test_values"]):
            raise AssertionError(f"{cid}: a measured value at or below zero")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "lab_quality", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["procedures"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Imprecision and bias are per cent of the measured "
                                  "value; the sigma metric is computed against the "
                                  "regulatory allowable total error. Synthetic data: "
                                  "no real laboratory, analyser, patient or control "
                                  "lot."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    procedures = payload["procedures"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for procedure in procedures:
        scenarios[procedure["synthetic_scenario"]] = \
            scenarios.get(procedure["synthetic_scenario"], 0) + 1
        for flag in procedure["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    points = sum(len(level["results"]) for p in procedures for level in p["levels"])
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(procedures):,} measurement procedures over "
        f"{len(payload['instruments'])} analysers at {len(payload['sites'])} sites; "
        f"{points:,} control results; {len(payload['comparisons'])} method comparisons",
    ]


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
