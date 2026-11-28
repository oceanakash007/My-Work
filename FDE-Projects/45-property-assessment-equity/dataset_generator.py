#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``assessment_roll.json`` for the Property Assessment Equity & Appeals
service.

Sections
--------
* ``jurisdiction``: assessment date, study period, level of assessment, mill
  rate, the assessment-increase cap, the appeal tolerance and the IAAO
  acceptance ranges the office holds itself to.
* ``neighbourhoods``: 10 market areas, each with its own monthly price trend,
  homogeneity (which decides the coefficient-of-dispersion range that applies),
  land rate and location factor.
* ``property_classes``: 8 classes with their economic life, replacement cost
  per square foot, typical rent and expense ratio, capitalisation rate and the
  IAAO coefficient-of-dispersion range for the class.
* ``sale_validity_codes``: the conditions of sale, and whether each one is an
  arm's-length transfer that may enter the ratio study.
* ``exemption_types``: homestead, senior freeze, disabled veteran, agricultural
  and institutional exemptions with their eligibility rules.
* ``adjustment_limits``: the net and gross adjustment limits a comparable must
  satisfy, and the per-attribute adjustment rates.
* ``market_trend``: the monthly index used to time-adjust a sale price to the
  assessment date.
* ``parcels``: the 500 assessment-roll records (the record set), each with its
  characteristics, land and improvement assessment, an independent mass-appraisal
  model value, any sale in the study period, income and cost inputs, claimed
  exemptions and the prior year's taxable value.

Seeded scenarios (``synthetic_scenario``): CLEAN, REGRESSIVE_STRATUM,
HIGH_DISPERSION, OVERASSESSED, UNDERASSESSED, NON_ARMS_LENGTH_SALE,
MISCLASSIFIED, EXEMPTION_ERROR, DATA_ERROR_LIVING_AREA, SALE_CHASING
(ground truth for tests; the service never reads these fields).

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

DATASET_FILENAME = "assessment_roll.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 452026
SCHEMA_VERSION = "1.0.0"

MILL_RATE = "18.4500"
TARGET_LEVEL = 1.00
STUDY_MONTHS = 24
APPEAL_TOLERANCE_PCT = 10.0
RATIO_FLAG_BAND = 0.20
LIVING_AREA_TOLERANCE = 0.10
ASSESSMENT_CAP_PCT = 5.0
HOMESTEAD_EXEMPTION = "45000.00"
SENIOR_FREEZE_INCOME_LIMIT = "62000.00"
SENIOR_MIN_AGE = 65
VETERAN_EXEMPTION = "28000.00"

# IAAO Standard on Ratio Studies acceptance ranges.
IAAO_MEDIAN_LOW = 0.90
IAAO_MEDIAN_HIGH = 1.10
IAAO_PRD_LOW = 0.98
IAAO_PRD_HIGH = 1.03
IAAO_PRB_LOW = -0.05
IAAO_PRB_HIGH = 0.05

# class, name, kind, economic life, RCN per sf, rent per sf per year, expense ratio,
# vacancy, cap rate, COD low, COD high
CLASSES = [
    ("SINGLE_FAMILY", "Single-family residence", "RESIDENTIAL", 60, 185.0, 0.0, 0.0, 0.0, 0.0, 5.0, 15.0),
    ("CONDOMINIUM", "Condominium unit", "RESIDENTIAL", 55, 172.0, 0.0, 0.0, 0.0, 0.0, 5.0, 15.0),
    ("SMALL_MULTIFAMILY", "Two to four family", "INCOME", 55, 158.0, 21.5, 0.38, 0.06, 0.0675, 5.0, 15.0),
    ("APARTMENT", "Apartment building", "INCOME", 50, 146.0, 19.8, 0.41, 0.07, 0.0625, 5.0, 15.0),
    ("COMMERCIAL_RETAIL", "Retail building", "INCOME", 45, 138.0, 24.0, 0.28, 0.09, 0.0750, 5.0, 15.0),
    ("COMMERCIAL_OFFICE", "Office building", "INCOME", 45, 165.0, 27.5, 0.35, 0.12, 0.0800, 5.0, 15.0),
    ("INDUSTRIAL", "Warehouse or light industrial", "INCOME", 40, 96.0, 11.4, 0.22, 0.08, 0.0725, 5.0, 15.0),
    ("VACANT_LAND", "Vacant land", "LAND", 0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 25.0),
]

# neighbourhood, name, homogeneous, monthly trend, land rate per sf, location factor, median value
NEIGHBOURHOODS = [
    ("NBHD-01", "Canal Heights", True, 0.0042, 11.5, 1.18, 528000),
    ("NBHD-02", "Old Mill District", False, 0.0028, 7.4, 0.94, 318000),
    ("NBHD-03", "Riverbend", True, 0.0036, 9.8, 1.06, 441000),
    ("NBHD-04", "Foundry Row", False, 0.0019, 5.1, 0.82, 246000),
    ("NBHD-05", "Larkspur Park", True, 0.0048, 14.2, 1.31, 672000),
    ("NBHD-06", "Eastgate", False, 0.0024, 6.3, 0.88, 282000),
    ("NBHD-07", "Harbour Flats", True, 0.0040, 12.7, 1.14, 497000),
    ("NBHD-08", "Stonebridge", False, 0.0031, 8.2, 0.99, 354000),
    ("NBHD-09", "West Quarry", False, 0.0016, 4.4, 0.76, 212000),
    ("NBHD-10", "Pinehurst", True, 0.0045, 13.1, 1.24, 603000),
]

# code, description, arm's length
VALIDITY_CODES = [
    ("ARMS_LENGTH", "Open-market transfer between unrelated parties", True),
    ("FAMILY_TRANSFER", "Transfer between family members", False),
    ("FORECLOSURE", "Transfer by a lender after foreclosure", False),
    ("SHORT_SALE", "Sale for less than the mortgage balance with lender consent", False),
    ("ESTATE_SALE", "Transfer from an estate or by a court-appointed representative", False),
    ("QUITCLAIM", "Quitclaim deed conveying whatever interest the grantor holds", False),
    ("RELATED_PARTY", "Transfer between entities under common control", False),
    ("PARTIAL_INTEREST", "Conveyance of a fractional interest only", False),
    ("TRADE", "Property exchanged rather than sold for cash", False),
    ("GOVERNMENT", "Transfer to or from a government body", False),
]

EXEMPTIONS = [
    {"code": "HOMESTEAD", "name": "Owner-occupied homestead", "amount": HOMESTEAD_EXEMPTION,
     "requires_owner_occupied": True, "requires_residential": True, "min_age": None,
     "income_limit": None, "requires_veteran": False, "requires_agricultural": False,
     "requires_institutional": False,
     "note": "Reduces the taxable value of the owner's primary residence and caps its annual increase."},
    {"code": "SENIOR_FREEZE", "name": "Senior assessment freeze", "amount": "0.00",
     "requires_owner_occupied": True, "requires_residential": True, "min_age": SENIOR_MIN_AGE,
     "income_limit": SENIOR_FREEZE_INCOME_LIMIT, "requires_veteran": False,
     "requires_agricultural": False, "requires_institutional": False,
     "note": "Freezes the taxable value at the base year for a qualifying senior below the income limit."},
    {"code": "DISABLED_VETERAN", "name": "Disabled veteran exemption", "amount": VETERAN_EXEMPTION,
     "requires_owner_occupied": True, "requires_residential": True, "min_age": None,
     "income_limit": None, "requires_veteran": True, "requires_agricultural": False,
     "requires_institutional": False,
     "note": "A fixed reduction for a veteran with a service-connected disability rating."},
    {"code": "AGRICULTURAL", "name": "Agricultural use valuation", "amount": "0.00",
     "requires_owner_occupied": False, "requires_residential": False, "min_age": None,
     "income_limit": None, "requires_veteran": False, "requires_agricultural": True,
     "requires_institutional": False,
     "note": "Values qualifying land at its agricultural use rather than its market value."},
    {"code": "INSTITUTIONAL", "name": "Religious, charitable or educational exemption",
     "amount": "0.00", "requires_owner_occupied": False, "requires_residential": False,
     "min_age": None, "income_limit": None, "requires_veteran": False,
     "requires_agricultural": False, "requires_institutional": True,
     "note": "A full exemption for property owned and used by a qualifying institution."},
]

ADJUSTMENT_LIMITS = {
    "net_adjustment_limit_pct": 15.0,
    "gross_adjustment_limit_pct": 30.0,
    "min_comparables": 3,
    "max_comparables": 8,
    "max_sale_age_months": 24,
    "living_area_rate_per_sf": "72.00",
    "lot_area_rate_per_sf": "6.50",
    "age_rate_per_year_pct": 0.35,
    "quality_rate_per_step_pct": 5.5,
    "condition_rate_per_step_pct": 4.0,
    "bathroom_rate": "7500.00",
    "garage_stall_rate": "9200.00",
    "note": "Adjustments are made to the comparable to make it resemble the subject; the net is the "
            "signed sum and the gross is the sum of absolute values, both as a share of the sale price.",
}

QUALITY_GRADES = ["LOW", "FAIR", "AVERAGE", "GOOD", "VERY_GOOD", "EXCELLENT"]
CONDITION_GRADES = ["POOR", "FAIR", "AVERAGE", "GOOD", "VERY_GOOD", "EXCELLENT"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 47), ("REGRESSIVE_STRATUM", 10), ("HIGH_DISPERSION", 10), ("OVERASSESSED", 4),
    ("UNDERASSESSED", 4), ("NON_ARMS_LENGTH_SALE", 8), ("MISCLASSIFIED", 4),
    ("EXEMPTION_ERROR", 4), ("DATA_ERROR_LIVING_AREA", 4), ("SALE_CHASING", 5),
]

STREETS = ["Alder", "Bellflower", "Cobblestone", "Dunmore", "Elmhurst", "Fairlane", "Garnet",
           "Hollybrook", "Ironwood", "Juniper", "Kestrel", "Longmeadow", "Marigold", "Northfield",
           "Oakhaven", "Primrose", "Quarrystone", "Rosemont", "Sablewood", "Thistledown"]
SUFFIXES = ["Street", "Avenue", "Lane", "Road", "Court", "Terrace", "Way", "Place"]
OWNERS = ["Aldridge", "Bellweather", "Castellano", "Driscoll", "Eriksen", "Fontaine", "Giordano",
          "Halvorsen", "Ibarra", "Jerrold", "Kowalczyk", "Lindqvist", "Marchetti", "Nakamura",
          "Oyelaran", "Pembroke", "Quintanilla", "Rosenthal", "Stavros", "Thibodeaux"]
ENTITIES = ["Meridian Holdings LLC", "Northgate Properties Trust", "Quarry Lane Partners",
            "Sablewood Capital LLC", "Thistledown Realty Group", "Harborline Investments LLC"]
INSTITUTIONS = ["Grace Fellowship Assembly", "Harbor Ridge Academy", "Westmarch Charitable Trust"]


# --------------------------------------------------------------------------- #
# Shared arithmetic (mirrors the service so the seeded records sit exactly     #
# on or off the line; the service never imports this module)                   #
# --------------------------------------------------------------------------- #
def trend_index(monthly_trend: float, months_before: int) -> float:
    """Price index at a point in the past, relative to the assessment date."""
    return (1.0 + monthly_trend) ** (-months_before)


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def cod(ratios: list[float]) -> float:
    """IAAO coefficient of dispersion: average absolute deviation from the median, as a percentage."""
    if len(ratios) < 2:
        return 0.0
    med = median(ratios)
    if med == 0:
        return 0.0
    return 100.0 * (sum(abs(r - med) for r in ratios) / len(ratios)) / med


def months_between(earlier: date, later: date) -> int:
    return (later.year - earlier.year) * 12 + (later.month - earlier.month)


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


# --------------------------------------------------------------------------- #
# Record construction                                                          #
# --------------------------------------------------------------------------- #
def build_parcel(rng: random.Random, index: int, scenario: str, assessment_date: date,
                 class_row: tuple, nbhd: tuple, stratum_mode: dict) -> dict:
    code, _name, kind, life, rcn_sf, rent_sf, expense, vacancy, cap_rate, _lo, _hi = class_row
    nb_code, _nb_name, homogeneous, trend, land_rate, location_factor, median_value = nbhd
    expected: list[str] = []

    # ----- physical characteristics ---------------------------------------
    if kind == "LAND":
        living_area = 0
        year_built = None
        bedrooms = 0
        bathrooms = 0.0
        garage_stalls = 0
        quality = "AVERAGE"
        condition = "AVERAGE"
        lot_area = int(rng.uniform(5200, 42000))
    else:
        if code in ("SINGLE_FAMILY",):
            living_area = int(rng.uniform(1050, 4200))
            lot_area = int(rng.uniform(4800, 19500))
            bedrooms = rng.randint(2, 5)
            bathrooms = round(rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 3.5]), 1)
            garage_stalls = rng.randint(0, 3)
        elif code == "CONDOMINIUM":
            living_area = int(rng.uniform(620, 1950))
            lot_area = 0
            bedrooms = rng.randint(1, 3)
            bathrooms = round(rng.choice([1.0, 1.5, 2.0]), 1)
            garage_stalls = rng.randint(0, 1)
        elif code == "SMALL_MULTIFAMILY":
            living_area = int(rng.uniform(2100, 6400))
            lot_area = int(rng.uniform(4200, 12000))
            bedrooms = rng.randint(4, 10)
            bathrooms = float(rng.randint(2, 6))
            garage_stalls = rng.randint(0, 4)
        elif code == "APARTMENT":
            living_area = int(rng.uniform(9500, 48000))
            lot_area = int(rng.uniform(14000, 68000))
            bedrooms = rng.randint(12, 72)
            bathrooms = float(rng.randint(12, 72))
            garage_stalls = rng.randint(0, 40)
        else:
            living_area = int(rng.uniform(3400, 42000))
            lot_area = int(rng.uniform(9000, 120000))
            bedrooms = 0
            bathrooms = float(rng.randint(2, 12))
            garage_stalls = 0
        year_built = rng.randint(1912, 2024) if not homogeneous else rng.randint(1978, 2024)
    quality = rng.choices(QUALITY_GRADES, weights=[4, 12, 42, 26, 11, 5], k=1)[0]
    condition = rng.choices(CONDITION_GRADES, weights=[3, 11, 44, 27, 10, 5], k=1)[0]
    age = 0 if year_built is None else max(0, assessment_date.year - year_built)

    # ----- the true market value -------------------------------------------
    quality_factor = 1.0 + (QUALITY_GRADES.index(quality) - 2) * 0.055
    condition_factor = 1.0 + (CONDITION_GRADES.index(condition) - 2) * 0.040
    land_value = lot_area * land_rate * location_factor
    if kind == "LAND":
        true_value = max(18000.0, land_value * rng.uniform(0.92, 1.12))
        improvement_true = 0.0
    else:
        depreciation = min(0.72, age / life * 0.85) if life else 0.0
        improvement_true = living_area * rcn_sf * quality_factor * condition_factor \
            * (1 - depreciation) * location_factor
        true_value = max(32000.0, (improvement_true + land_value) * rng.uniform(0.94, 1.09))
    scale = median_value / 420000.0
    true_value *= rng.uniform(0.96, 1.04) * (1.0 if kind != "LAND" else 1.0) * (0.85 + 0.3 * scale)
    true_value = round(true_value, -2)

    # ----- the assessment ----------------------------------------------------
    mode = stratum_mode.get((code, nb_code), "NORMAL")
    sigma = {"HIGH_DISPERSION": 0.195, "REGRESSIVE": 0.028}.get(mode, 0.040)
    noise = rng.gauss(0.0, sigma)
    ratio = TARGET_LEVEL + noise
    if mode == "REGRESSIVE":
        # Regressivity: the ratio falls as value rises, which is exactly what the
        # price-related differential and the price-related bias are built to measure.
        ratio *= (true_value / median_value) ** -0.32
    if scenario == "OVERASSESSED":
        ratio = TARGET_LEVEL * rng.uniform(1.26, 1.60)
    elif scenario == "UNDERASSESSED":
        ratio = TARGET_LEVEL * rng.uniform(0.48, 0.74)
    ratio = max(0.25, min(2.20, ratio))
    assessed_total = max(12000.0, round(true_value * ratio, -2))
    land_assessed = round(min(assessed_total * 0.92, land_value * ratio), -2) if kind != "LAND" \
        else assessed_total
    land_assessed = max(0.0, min(land_assessed, assessed_total))
    improvement_assessed = assessed_total - land_assessed

    # An independent mass-appraisal model estimate, used to compare sold with unsold parcels.
    model_value = round(true_value * rng.uniform(0.94, 1.06), -2)

    # ----- the sale ----------------------------------------------------------
    sale = None
    # A seeded defect that is only visible through a sale always gets one.
    forced = scenario in ("NON_ARMS_LENGTH_SALE", "SALE_CHASING", "OVERASSESSED", "UNDERASSESSED")
    has_sale = forced or rng.random() < 0.36
    if has_sale:
        months_ago = rng.randint(1, STUDY_MONTHS)
        sale_date = assessment_date - timedelta(days=int(months_ago * 30.44))
        market_at_sale = true_value * trend_index(trend, months_ago)
        if scenario == "NON_ARMS_LENGTH_SALE":
            validity = rng.choice([v[0] for v in VALIDITY_CODES if not v[2]])
            discount = {"FAMILY_TRANSFER": 0.55, "FORECLOSURE": 0.68, "SHORT_SALE": 0.72,
                        "ESTATE_SALE": 0.84, "QUITCLAIM": 0.12, "RELATED_PARTY": 0.61,
                        "PARTIAL_INTEREST": 0.44, "TRADE": 0.90, "GOVERNMENT": 0.78}[validity]
            price = max(1000.0, market_at_sale * discount * rng.uniform(0.9, 1.1))
            expected.append("SALE_EXCLUDED_FROM_STUDY")
        else:
            validity = "ARMS_LENGTH"
            price = market_at_sale * rng.uniform(0.965, 1.035)
        if scenario == "SALE_CHASING":
            # The assessor moved the value to the sale price for this sold parcel only.
            assessed_total = round(price * (1.0 + trend) ** months_ago * rng.uniform(0.995, 1.005), -2)
            land_assessed = round(min(assessed_total * 0.9, land_value), -2) if kind != "LAND" \
                else assessed_total
            land_assessed = max(0.0, min(land_assessed, assessed_total))
            improvement_assessed = assessed_total - land_assessed
        sale = {"sale_date": sale_date.isoformat(), "sale_price": str(dec(round(price, -2))),
                "validity_code": validity,
                "instrument": "WARRANTY_DEED" if validity == "ARMS_LENGTH" else
                              ("QUITCLAIM_DEED" if validity == "QUITCLAIM" else "SPECIAL_WARRANTY_DEED"),
                "months_before_assessment": months_ago,
                "verified": validity == "ARMS_LENGTH" or rng.random() < 0.8}

    # The ratio is only observable where there is a verified arm's-length sale; a parcel
    # well outside the band is over- or under-assessed on the evidence of its own sale.
    if sale is not None and sale["validity_code"] == "ARMS_LENGTH":
        adjusted_price = float(Decimal(sale["sale_price"])) \
            * (1.0 + trend) ** sale["months_before_assessment"]
        observed = assessed_total / adjusted_price if adjusted_price > 0 else 0.0
        if observed > TARGET_LEVEL * (1.0 + RATIO_FLAG_BAND):
            expected.append("RATIO_HIGH")
        elif observed < TARGET_LEVEL * (1.0 - RATIO_FLAG_BAND):
            expected.append("RATIO_LOW")

    # ----- ownership and exemptions -------------------------------------------
    institutional = False
    agricultural = False
    if kind == "RESIDENTIAL":
        owner_occupied = rng.random() < 0.72
        owner = f"{rng.choice(OWNERS)}, {rng.choice(['A.', 'B.', 'C.', 'D.', 'E.'])}"
    elif kind == "LAND":
        owner_occupied = False
        agricultural = rng.random() < 0.25
        owner = rng.choice(ENTITIES) if rng.random() < 0.6 else f"{rng.choice(OWNERS)}, F."
    else:
        owner_occupied = False
        institutional = rng.random() < 0.08
        owner = rng.choice(INSTITUTIONS) if institutional else rng.choice(ENTITIES)
    owner_age = rng.randint(28, 88) if kind == "RESIDENTIAL" else None
    owner_income = str(dec(rng.uniform(26000, 185000))) if kind == "RESIDENTIAL" else None
    veteran = kind == "RESIDENTIAL" and rng.random() < 0.07

    claimed: list[str] = []
    if kind == "RESIDENTIAL" and owner_occupied:
        claimed.append("HOMESTEAD")
        if owner_age is not None and owner_age >= SENIOR_MIN_AGE and \
                Decimal(owner_income) <= Decimal(SENIOR_FREEZE_INCOME_LIMIT) and rng.random() < 0.7:
            claimed.append("SENIOR_FREEZE")
        if veteran and rng.random() < 0.85:
            claimed.append("DISABLED_VETERAN")
    if agricultural and rng.random() < 0.8:
        claimed.append("AGRICULTURAL")
    if institutional:
        claimed.append("INSTITUTIONAL")

    # ----- class and data defects ----------------------------------------------
    recorded_class = code
    recorded_living_area = living_area
    prior_living_area = living_area
    permitted_addition = 0
    if kind != "LAND" and scenario != "DATA_ERROR_LIVING_AREA" and rng.random() < 0.09:
        # A permitted addition explains a change in the measured area, and must not be flagged.
        permitted_addition = int(living_area * rng.uniform(0.08, 0.35))
        prior_living_area = living_area - permitted_addition
    if scenario == "MISCLASSIFIED":
        alternatives = [c[0] for c in CLASSES if c[2] != kind]
        recorded_class = rng.choice(alternatives)
        expected.append("CLASS_MISMATCH")
        # A residential exemption cannot survive the parcel being recorded as something else.
        new_kind = next(c[2] for c in CLASSES if c[0] == recorded_class)
        if new_kind != "RESIDENTIAL" and \
                {"HOMESTEAD", "SENIOR_FREEZE", "DISABLED_VETERAN"} & set(claimed):
            expected.append("EXEMPTION_INELIGIBLE")
    if scenario == "DATA_ERROR_LIVING_AREA" and kind != "LAND":
        factor = rng.choice([rng.uniform(1.9, 3.4), rng.uniform(0.28, 0.52)])
        recorded_living_area = max(120, int(living_area * factor))
        expected.append("LIVING_AREA_IMPLAUSIBLE")
    if scenario == "EXEMPTION_ERROR":
        choice = rng.random()
        if choice < 0.40:
            if "HOMESTEAD" not in claimed:
                claimed.append("HOMESTEAD")
            owner_occupied = False
        elif choice < 0.72:
            if "SENIOR_FREEZE" not in claimed:
                claimed.append("SENIOR_FREEZE")
            owner_age = rng.randint(31, SENIOR_MIN_AGE - 1)
        else:
            if "DISABLED_VETERAN" not in claimed:
                claimed.append("DISABLED_VETERAN")
            veteran = False
        expected.append("EXEMPTION_INELIGIBLE")

    # ----- prior year and the cap -------------------------------------------------
    prior_assessed = round(assessed_total / (1.0 + rng.uniform(-0.02, 0.14)), -2)
    prior_taxable = max(0.0, prior_assessed - (float(Decimal(HOMESTEAD_EXEMPTION))
                                               if "HOMESTEAD" in claimed else 0.0))

    # ----- income and cost inputs -------------------------------------------------
    income = None
    if kind == "INCOME":
        income = {"rentable_area_sf": living_area,
                  "market_rent_per_sf_year": str(dec(rent_sf * rng.uniform(0.88, 1.14), "0.0001")),
                  "vacancy_and_collection_loss_pct": round(vacancy * 100 * rng.uniform(0.7, 1.5), 2),
                  "operating_expense_ratio_pct": round(expense * 100 * rng.uniform(0.9, 1.12), 2),
                  "capitalisation_rate_pct": round(cap_rate * 100 * rng.uniform(0.9, 1.12), 4)}
    cost = None
    if kind != "LAND":
        cost = {"replacement_cost_new_per_sf": str(dec(rcn_sf * quality_factor
                                                       * rng.uniform(0.95, 1.07), "0.01")),
                "economic_life_years": life,
                "effective_age_years": max(0, int(age * rng.uniform(0.55, 1.0))),
                "functional_obsolescence_pct": round(rng.choice([0.0, 0.0, 0.0, 2.5, 5.0, 8.0]), 2),
                "external_obsolescence_pct": round(rng.choice([0.0, 0.0, 0.0, 3.0, 6.0]), 2)}

    return {
        "parcel_id": f"PAR-{index + 100001}",
        "situs_address": f"{rng.randint(100, 8999)} {rng.choice(STREETS)} {rng.choice(SUFFIXES)}",
        "neighbourhood": nb_code,
        "property_class": recorded_class,
        "owner_name": owner,
        "owner_occupied": owner_occupied,
        "owner_age": owner_age,
        "owner_annual_income": owner_income,
        "veteran_disability_rating_pct": rng.randint(30, 100) if veteran else 0,
        "agricultural_use": agricultural,
        "institutional_use": institutional,
        "year_built": year_built,
        "living_area_sf": recorded_living_area,
        "prior_year_living_area_sf": prior_living_area,
        "permitted_addition_sf": permitted_addition,
        "lot_area_sf": lot_area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "garage_stalls": garage_stalls,
        "quality_grade": quality,
        "condition_grade": condition,
        "land_assessed_value": str(dec(land_assessed)),
        "improvement_assessed_value": str(dec(improvement_assessed)),
        "total_assessed_value": str(dec(assessed_total)),
        "prior_year_assessed_value": str(dec(prior_assessed)),
        "prior_year_taxable_value": str(dec(prior_taxable)),
        "mass_appraisal_model_value": str(dec(model_value)),
        "exemptions_claimed": sorted(set(claimed)),
        "sale": sale,
        "income": income,
        "cost": cost,
        "appeal_filed": rng.random() < 0.14,
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": sorted(set(expected)),
        "synthetic_true_market_value": str(dec(true_value)),
    }


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    assessment_date = date(anchor.year, 1, 1)
    scenarios = scenario_list(count)
    rng.shuffle(scenarios)

    # Two strata carry a market-wide defect rather than a parcel-level one.
    regressive = ("SINGLE_FAMILY", "NBHD-05")
    dispersed = ("SINGLE_FAMILY", "NBHD-03")
    chased = ("CONDOMINIUM", "NBHD-07")
    stratum_mode = {regressive: "REGRESSIVE", dispersed: "HIGH_DISPERSION"}

    class_weights = [26, 14, 9, 7, 11, 9, 8, 16]
    parcels: list[dict[str, Any]] = []
    for index, scenario in enumerate(scenarios):
        if scenario == "REGRESSIVE_STRATUM":
            class_row = next(c for c in CLASSES if c[0] == regressive[0])
            nbhd = next(n for n in NEIGHBOURHOODS if n[0] == regressive[1])
        elif scenario == "HIGH_DISPERSION":
            class_row = next(c for c in CLASSES if c[0] == dispersed[0])
            nbhd = next(n for n in NEIGHBOURHOODS if n[0] == dispersed[1])
        elif scenario == "SALE_CHASING":
            class_row = next(c for c in CLASSES if c[0] == chased[0])
            nbhd = next(n for n in NEIGHBOURHOODS if n[0] == chased[1])
        elif scenario == "DATA_ERROR_LIVING_AREA":
            # A living-area error only exists where there is a building.
            class_row = rng.choices([c for c in CLASSES if c[2] != "LAND"],
                                    weights=[26, 14, 9, 7, 11, 9, 8], k=1)[0]
            nbhd = rng.choice(NEIGHBOURHOODS)
        elif scenario == "EXEMPTION_ERROR":
            # The exemptions that can be claimed in error are the residential ones.
            class_row = rng.choices([c for c in CLASSES if c[2] == "RESIDENTIAL"],
                                    weights=[26, 14], k=1)[0]
            nbhd = rng.choice(NEIGHBOURHOODS)
        else:
            class_row = rng.choices(CLASSES, weights=class_weights, k=1)[0]
            nbhd = rng.choice(NEIGHBOURHOODS)
        parcels.append(build_parcel(rng, index, scenario, assessment_date, class_row, nbhd,
                                    stratum_mode))

    # The chased stratum needs unsold neighbours with ordinary, looser assessments so the
    # sold-versus-unsold comparison has something to compare against.
    chase_class = next(c for c in CLASSES if c[0] == chased[0])
    chase_nbhd = next(n for n in NEIGHBOURHOODS if n[0] == chased[1])
    filler = 0
    for parcel in parcels:
        if filler >= 16:
            break
        if parcel["synthetic_scenario"] != "CLEAN" or parcel["sale"] is not None:
            continue
        rebuilt = build_parcel(rng, int(parcel["parcel_id"].split("-")[1]) - 100001, "CLEAN",
                               assessment_date, chase_class, chase_nbhd, {})
        if rebuilt["sale"] is not None:
            continue
        # Loosen the unsold assessments so the chased sold parcels stand out.
        loose = rng.gauss(1.0, 0.11)
        total = max(12000.0, round(float(Decimal(rebuilt["total_assessed_value"])) * loose, -2))
        land = min(float(Decimal(rebuilt["land_assessed_value"])), total)
        rebuilt["total_assessed_value"] = str(dec(total))
        rebuilt["land_assessed_value"] = str(dec(land))
        rebuilt["improvement_assessed_value"] = str(dec(total - land))
        parcel.update(rebuilt)
        filler += 1

    trend_rows = []
    for months_ago in range(STUDY_MONTHS + 1):
        point = assessment_date - timedelta(days=int(months_ago * 30.44))
        trend_rows.append({"month": point.strftime("%Y-%m"), "months_before_assessment": months_ago,
                           "index": round(trend_index(0.0034, months_ago), 6)})

    jurisdiction = {
        "name": "Westmarch County Assessor",
        "state": "State of Westmarch",
        "assessment_date": assessment_date.isoformat(),
        "tax_year": assessment_date.year,
        "study_period_months": STUDY_MONTHS,
        "target_level_of_assessment": TARGET_LEVEL,
        "mill_rate_per_1000": MILL_RATE,
        "assessment_increase_cap_pct": ASSESSMENT_CAP_PCT,
        "appeal_tolerance_pct": APPEAL_TOLERANCE_PCT,
        "standard": "IAAO Standard on Ratio Studies (approved 2013, with later technical revisions)",
        "iaao_median_range": [IAAO_MEDIAN_LOW, IAAO_MEDIAN_HIGH],
        "iaao_prd_range": [IAAO_PRD_LOW, IAAO_PRD_HIGH],
        "iaao_prb_range": [IAAO_PRB_LOW, IAAO_PRB_HIGH],
        "minimum_ratio_study_sample": 8,
        "minimum_prd_sample": 20,
        "ratio_flag_band": RATIO_FLAG_BAND,
        "living_area_change_tolerance": LIVING_AREA_TOLERANCE,
        "prb_t_statistic_threshold": 1.96,
        "iaao_cod_high_homogeneous_residential": 10.0,
        "outlier_trim_iqr_multiple": 1.5,
        "notes": "Every value, owner and sale in this dataset is synthetic. The office equalises to "
                 "the median level of assessment of the parcel's own stratum.",
    }

    return {
        "jurisdiction": jurisdiction,
        "neighbourhoods": [{"neighbourhood": n[0], "name": n[1], "homogeneous": n[2],
                            "monthly_market_trend": n[3], "land_rate_per_sf": str(dec(n[4], "0.01")),
                            "location_factor": n[5], "median_value": str(dec(n[6]))}
                           for n in NEIGHBOURHOODS],
        "property_classes": [{"property_class": c[0], "name": c[1], "kind": c[2],
                              "economic_life_years": c[3],
                              "replacement_cost_new_per_sf": str(dec(c[4], "0.01")),
                              "typical_rent_per_sf_year": str(dec(c[5], "0.01")),
                              "typical_expense_ratio_pct": round(c[6] * 100, 2),
                              "typical_vacancy_pct": round(c[7] * 100, 2),
                              "typical_cap_rate_pct": round(c[8] * 100, 4),
                              "iaao_cod_low": c[9], "iaao_cod_high": c[10]} for c in CLASSES],
        "sale_validity_codes": [{"code": v[0], "description": v[1], "arms_length": v[2]}
                                for v in VALIDITY_CODES],
        "exemption_types": EXEMPTIONS,
        "adjustment_limits": ADJUSTMENT_LIMITS,
        "market_trend": trend_rows,
        "parcels": parcels,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative amounts."""
    parcels = body["parcels"]
    ids = {p["parcel_id"] for p in parcels}
    if len(ids) != len(parcels):
        raise AssertionError("duplicate parcel_id")
    classes = {c["property_class"] for c in body["property_classes"]}
    nbhds = {n["neighbourhood"] for n in body["neighbourhoods"]}
    codes = {v["code"] for v in body["sale_validity_codes"]}
    exemptions = {e["code"] for e in body["exemption_types"]}
    assessment_date = date.fromisoformat(body["jurisdiction"]["assessment_date"])
    for parcel in parcels:
        pid = parcel["parcel_id"]
        if parcel["property_class"] not in classes:
            raise AssertionError(f"{pid}: unknown property class")
        if parcel["neighbourhood"] not in nbhds:
            raise AssertionError(f"{pid}: unknown neighbourhood")
        for claim in parcel["exemptions_claimed"]:
            if claim not in exemptions:
                raise AssertionError(f"{pid}: unknown exemption {claim}")
        land = Decimal(parcel["land_assessed_value"])
        improvement = Decimal(parcel["improvement_assessed_value"])
        total = Decimal(parcel["total_assessed_value"])
        if land < 0 or improvement < 0 or total <= 0:
            raise AssertionError(f"{pid}: non-positive assessment component")
        if abs(land + improvement - total) > Decimal("0.01"):
            raise AssertionError(f"{pid}: land plus improvement does not equal the total")
        if parcel["living_area_sf"] < 0 or parcel["lot_area_sf"] < 0:
            raise AssertionError(f"{pid}: negative area")
        sale = parcel["sale"]
        if sale is not None:
            if sale["validity_code"] not in codes:
                raise AssertionError(f"{pid}: unknown sale validity code")
            if Decimal(sale["sale_price"]) <= 0:
                raise AssertionError(f"{pid}: non-positive sale price")
            if date.fromisoformat(sale["sale_date"]) > assessment_date:
                raise AssertionError(f"{pid}: sale after the assessment date")
        if parcel["income"] is not None and parcel["income"]["capitalisation_rate_pct"] <= 0:
            raise AssertionError(f"{pid}: non-positive capitalisation rate")
        if parcel["cost"] is not None and parcel["cost"]["economic_life_years"] <= 0:
            raise AssertionError(f"{pid}: non-positive economic life")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "assessment_roll", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["parcels"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "assessment_date": body["jurisdiction"]["assessment_date"],
                         "currency": "USD", "area_units": "square feet",
                         "notes": "Synthetic assessment roll for a fictional county. Money is carried "
                                  "as decimal strings. No real parcel, owner or sale is represented."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    parcels = payload["parcels"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for parcel in parcels:
        scenarios[parcel["synthetic_scenario"]] = scenarios.get(parcel["synthetic_scenario"], 0) + 1
        for flag in parcel["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    sales = [p for p in parcels if p["sale"] is not None]
    arms = [p for p in sales if p["sale"]["validity_code"] == "ARMS_LENGTH"]
    roll = sum(Decimal(p["total_assessed_value"]) for p in parcels)
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"sales: {len(sales)} of which {len(arms)} arm's length; "
            f"roll value {dec(roll)}"]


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
