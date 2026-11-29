#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``payroll_employees.json`` for the Payroll Calculation &
Multi-State Withholding service.

Sections
--------
* ``tax_tables``: every reference table the engine needs -- federal
  percentage-method annual brackets per filing status for both the standard
  and the Form W-4 Step 2 checkbox schedules, the Step 2 "unchecked"
  deduction amounts, the supplemental flat rates, Social Security and
  Medicare rates with the wage base and the Additional Medicare threshold,
  FUTA, per-state unemployment rates and wage bases, per-state income-tax
  tables (one flat state, two bracketed states, one with no income tax),
  local wage-tax jurisdictions, state reciprocity pairs, minimum wages and
  tipped cash wages, IRS Table I group-term-life rates, the federal tax levy
  exempt-amount table, and the retirement / HSA / dependent-care limits.
  **Every number is illustrative** and must be refreshed each year from IRS
  Publication 15-T, Publication 15 (Circular E), Publication 15-B, Notice
  1036, Publication 1494 and each state's own withholding tables.
* ``pay_groups``: four pay groups (weekly, biweekly, semimonthly, monthly)
  with the current period start/end, pay date, periods per year, the number
  of whole workweeks in the period, and how many periods have already been
  paid this year (which is what the year-to-date accumulators are built on).
* ``employees``: 500 employee records -- the top-level record array. Each has
  a pay basis (hourly, salaried exempt, salaried non-exempt, tipped,
  piece-rate, commission), base rate or annual salary, shift differentials,
  work locations across five states with a resident state (including
  reciprocity pairs and two local wage-tax jurisdictions), post-2020 Form W-4
  fields, state withholding certificates, pre-tax deductions (traditional
  401(k) percentage, HSA, Section 125 medical and dependent care), post-tax
  deductions (Roth 401(k), union dues), garnishment orders (child support,
  federal tax levy, student loan, creditor) with statutory priorities,
  employer contributions (match formula, health premium, group-term-life
  coverage), year-to-date accumulators consistent with the pay-period
  calendar, and a timecard for the period (regular, overtime, double-time,
  holiday, paid leave, reported tips, a non-discretionary bonus, and hours
  split across work states inside each workweek).

Seeded scenarios (``synthetic_scenario``): CLEAN, OT_WITH_BONUS, MULTI_STATE,
RECIPROCITY, SS_WAGE_BASE_CROSSOVER, ADDL_MEDICARE, 402G_LIMIT_HIT,
GARNISHMENT_CAP, TIP_CREDIT_SHORTFALL, IMPUTED_GTL (ground truth for tests).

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

DATASET_FILENAME = "payroll_employees.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 33_2026
SCHEMA_VERSION = "1.0.0"
TAX_YEAR = 2026

ILLUSTRATIVE_NOTE = (
    "ILLUSTRATIVE VALUES ONLY -- not the published rates for any tax year. Refresh federal brackets and "
    "the Step 2 deduction amounts from IRS Publication 15-T Worksheet 1A, FICA/FUTA from Publication 15 "
    "(Circular E), group-term-life Table I from Publication 15-B, levy exempt amounts from Publication "
    "1494, and every state and local table from that jurisdiction's own withholding guide, each year."
)

# --------------------------------------------------------------------------- #
# Federal percentage method (Publication 15-T, Worksheet 1A)                  #
# --------------------------------------------------------------------------- #
# (adjusted annual wage amount "at least", marginal rate). The cumulative
# "tax on the amount over" column is derived so the schedule is always
# internally consistent.
FEDERAL_BRACKET_POINTS: dict[str, list[tuple[int, str]]] = {
    "SINGLE": [(0, "0.00"), (6400, "0.10"), (18325, "0.12"), (54875, "0.22"), (109750, "0.24"),
               (203650, "0.32"), (256925, "0.35"), (632750, "0.37")],
    "MARRIED_JOINTLY": [(0, "0.00"), (17100, "0.10"), (40950, "0.12"), (114050, "0.22"), (223800, "0.24"),
                        (411700, "0.32"), (518250, "0.35"), (768700, "0.37")],
    "HEAD_OF_HOUSEHOLD": [(0, "0.00"), (13900, "0.10"), (30900, "0.12"), (76750, "0.22"), (113750, "0.24"),
                          (207700, "0.32"), (261000, "0.35"), (636800, "0.37")],
}
STEP2_UNCHECKED_DEDUCTION = {"SINGLE": 8700, "MARRIED_JOINTLY": 13000, "HEAD_OF_HOUSEHOLD": 8700}

# --------------------------------------------------------------------------- #
# State tables                                                                #
# --------------------------------------------------------------------------- #
# method FLAT -> rate * state taxable wages; BRACKETED -> annualised with
# allowances; NONE -> no state income tax. ``pretax_401k_exempt`` is false in
# the states that tax elective deferrals when they are made.
STATE_TABLES: dict[str, dict[str, Any]] = {
    "PA": {"name": "Pennsylvania", "method": "FLAT", "flat_rate": "0.0307", "allowance_value": 0,
           "pretax_401k_exempt": False, "section125_exempt": True, "hsa_exempt": True,
           "suta_rate": "0.0350", "suta_wage_base": 10000, "minimum_wage": "7.25", "tipped_cash_wage": "2.83",
           "brackets": []},
    "NJ": {"name": "New Jersey", "method": "BRACKETED", "flat_rate": "0", "allowance_value": 1000,
           "pretax_401k_exempt": False, "section125_exempt": True, "hsa_exempt": True,
           "suta_rate": "0.0280", "suta_wage_base": 43300, "minimum_wage": "15.49", "tipped_cash_wage": "5.62",
           "brackets": [(0, "0.014"), (20000, "0.0175"), (35000, "0.035"), (40000, "0.05525"),
                        (75000, "0.0637"), (500000, "0.0897"), (1000000, "0.1075")]},
    "NY": {"name": "New York", "method": "BRACKETED", "flat_rate": "0", "allowance_value": 1000,
           "pretax_401k_exempt": True, "section125_exempt": True, "hsa_exempt": True,
           "suta_rate": "0.0410", "suta_wage_base": 12800, "minimum_wage": "16.50", "tipped_cash_wage": "11.00",
           "brackets": [(0, "0.04"), (8500, "0.045"), (11700, "0.0525"), (13900, "0.055"),
                        (80650, "0.06"), (215400, "0.0685"), (1077550, "0.0965")]},
    "OH": {"name": "Ohio", "method": "FLAT", "flat_rate": "0.0325", "allowance_value": 0,
           "pretax_401k_exempt": True, "section125_exempt": True, "hsa_exempt": True,
           "suta_rate": "0.0270", "suta_wage_base": 9000, "minimum_wage": "10.70", "tipped_cash_wage": "5.35",
           "brackets": []},
    "TX": {"name": "Texas", "method": "NONE", "flat_rate": "0", "allowance_value": 0,
           "pretax_401k_exempt": True, "section125_exempt": True, "hsa_exempt": True,
           "suta_rate": "0.0270", "suta_wage_base": 9000, "minimum_wage": "7.25", "tipped_cash_wage": "2.13",
           "brackets": []},
}
LOCALITIES: dict[str, dict[str, Any]] = {
    "PHILADELPHIA": {"state": "PA", "name": "Philadelphia city wage tax",
                     "resident_rate": "0.0375", "nonresident_rate": "0.0344"},
    "COLUMBUS": {"state": "OH", "name": "Columbus municipal income tax",
                 "resident_rate": "0.0250", "nonresident_rate": "0.0250"},
}
# Symmetric reciprocity agreements: a resident of the paired state who files a
# nonresident certificate is exempt from the work state's withholding.
RECIPROCITY_PAIRS = [("PA", "NJ"), ("PA", "OH")]

# IRS Publication 15-B Table I -- cost per $1,000 of group-term-life
# protection per month, by attained age at the end of the calendar year.
GTL_TABLE_I = [(24, "0.05"), (29, "0.06"), (34, "0.08"), (39, "0.09"), (44, "0.10"), (49, "0.15"),
               (54, "0.23"), (59, "0.43"), (64, "0.66"), (69, "1.27"), (200, "2.06")]

PAY_GROUP_SPECS = [
    ("PG-WEEKLY", "WEEKLY", 52, 1, 90),
    ("PG-BIWEEKLY", "BIWEEKLY", 26, 2, 260),
    ("PG-SEMIMONTHLY", "SEMIMONTHLY", 24, 2, 100),
    ("PG-MONTHLY", "MONTHLY", 12, 4, 50),
]

DEPARTMENTS = ["ENGINEERING", "OPERATIONS", "SALES", "SUPPORT", "FINANCE", "WAREHOUSE",
               "HOSPITALITY", "MANUFACTURING"]
FIRST_NAMES = ["Avery", "Brianna", "Cedric", "Dalia", "Emmett", "Fiona", "Gideon", "Harper", "Imani",
               "Jonas", "Kiara", "Lucan", "Maren", "Nolan", "Odalys", "Priya", "Quentin", "Rosalind",
               "Soren", "Tamsin", "Ulises", "Vera", "Wyatt", "Xiomara", "Yusuf", "Zelda", "Bram",
               "Calla", "Dmitri", "Elspeth", "Ferris", "Greta", "Hollis", "Ivor", "Juno", "Keaton"]
LAST_NAMES = ["Alcott", "Baptiste", "Carrasco", "Delacroix", "Eberhardt", "Fairweather", "Gutierrez",
              "Halloran", "Ibarra", "Jessup", "Kowalczyk", "Lindqvist", "Moreau", "Nakashima",
              "Oyelaran", "Pemberton", "Quintanilla", "Rhodes", "Stavros", "Thibodeaux", "Ubwa",
              "Vasquez", "Whitfield", "Xanthos", "Yarborough", "Zamora", "Brightwater", "Castellano"]

SCENARIO_TARGETS = [
    ("SS_WAGE_BASE_CROSSOVER", 25), ("ADDL_MEDICARE", 22), ("402G_LIMIT_HIT", 24),
    ("GARNISHMENT_CAP", 30), ("TIP_CREDIT_SHORTFALL", 24), ("IMPUTED_GTL", 26),
    ("RECIPROCITY", 34), ("MULTI_STATE", 40), ("OT_WITH_BONUS", 45),
]
HIGH_EARNER_SCENARIOS = {"SS_WAGE_BASE_CROSSOVER", "ADDL_MEDICARE", "402G_LIMIT_HIT"}

SS_WAGE_BASE = 184500
SS_RATE = "0.0620"
MEDICARE_RATE = "0.0145"
ADDL_MEDICARE_RATE = "0.0090"
ADDL_MEDICARE_THRESHOLD = 200000
FUTA_RATE = "0.0060"
FUTA_WAGE_BASE = 7000
SUPPLEMENTAL_FLAT_RATE = "0.22"
SUPPLEMENTAL_MANDATORY_RATE = "0.37"
SUPPLEMENTAL_MANDATORY_THRESHOLD = 1000000
DEFERRAL_LIMIT_402G = 24500
DEFERRAL_CATCHUP_50 = 8000
HSA_LIMIT_SELF = 4400
HSA_LIMIT_FAMILY = 8750
HSA_CATCHUP_55 = 1000
DEPENDENT_CARE_LIMIT = 5000
ANNUAL_COMP_LIMIT = 360000
GTL_EXCLUDABLE_COVERAGE = 50000
FEDERAL_MINIMUM_WAGE = "7.25"
LEVY_EXEMPT_STANDARD = {"SINGLE": 15000, "MARRIED_JOINTLY": 30000, "HEAD_OF_HOUSEHOLD": 22500}
LEVY_EXEMPT_PER_DEPENDENT = 5050


def build_bracket_table(points: list[tuple[int, str]]) -> list[dict[str, str]]:
    """Expand (threshold, marginal rate) pairs into a percentage-method schedule."""
    rows: list[dict[str, str]] = []
    base = Decimal("0")
    prev_over = Decimal("0")
    prev_rate = Decimal("0")
    for over, rate in points:
        over_d = Decimal(str(over))
        rate_d = Decimal(rate)
        base = base + prev_rate * (over_d - prev_over)
        rows.append({"over": str(dec(over_d)), "base_tax": str(dec(base)), "rate": str(rate_d)})
        prev_over, prev_rate = over_d, rate_d
    return rows


def halve_points(points: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Form W-4 Step 2 checkbox schedule: every threshold is half the standard one."""
    return [(over // 2, rate) for over, rate in points]


def build_tax_tables() -> dict[str, Any]:
    states = {}
    for code, cfg in STATE_TABLES.items():
        states[code] = {
            "state": code, "name": cfg["name"], "method": cfg["method"], "flat_rate": cfg["flat_rate"],
            "allowance_value": str(dec(cfg["allowance_value"])),
            "annual_brackets": build_bracket_table(cfg["brackets"]) if cfg["brackets"] else [],
            "pretax_401k_exempt": cfg["pretax_401k_exempt"],
            "section125_exempt": cfg["section125_exempt"], "hsa_exempt": cfg["hsa_exempt"],
            "unemployment_rate": cfg["suta_rate"], "unemployment_wage_base": str(dec(cfg["suta_wage_base"])),
            "minimum_wage": cfg["minimum_wage"], "tipped_cash_wage": cfg["tipped_cash_wage"],
        }
    reciprocity: dict[str, list[str]] = {code: [] for code in STATE_TABLES}
    for left, right in RECIPROCITY_PAIRS:
        reciprocity[left].append(right)
        reciprocity[right].append(left)
    return {
        "tax_year": TAX_YEAR,
        "disclaimer": ILLUSTRATIVE_NOTE,
        "federal": {
            "percentage_method_annual_brackets": {
                "STANDARD": {fs: build_bracket_table(pts) for fs, pts in FEDERAL_BRACKET_POINTS.items()},
                "STEP2_CHECKBOX": {fs: build_bracket_table(halve_points(pts))
                                   for fs, pts in FEDERAL_BRACKET_POINTS.items()},
            },
            "step2_unchecked_deduction": {fs: str(dec(v)) for fs, v in STEP2_UNCHECKED_DEDUCTION.items()},
            "supplemental_flat_rate": SUPPLEMENTAL_FLAT_RATE,
            "supplemental_mandatory_rate": SUPPLEMENTAL_MANDATORY_RATE,
            "supplemental_mandatory_threshold": str(dec(SUPPLEMENTAL_MANDATORY_THRESHOLD)),
            "social_security_rate": SS_RATE,
            "social_security_wage_base": str(dec(SS_WAGE_BASE)),
            "medicare_rate": MEDICARE_RATE,
            "additional_medicare_rate": ADDL_MEDICARE_RATE,
            "additional_medicare_threshold": str(dec(ADDL_MEDICARE_THRESHOLD)),
            "futa_rate": FUTA_RATE,
            "futa_wage_base": str(dec(FUTA_WAGE_BASE)),
            "minimum_wage": FEDERAL_MINIMUM_WAGE,
            "levy_exempt_standard": {k: str(dec(v)) for k, v in LEVY_EXEMPT_STANDARD.items()},
            "levy_exempt_per_dependent": str(dec(LEVY_EXEMPT_PER_DEPENDENT)),
        },
        "states": states,
        "localities": {code: {"locality": code, "state": cfg["state"], "name": cfg["name"],
                              "resident_rate": cfg["resident_rate"],
                              "nonresident_rate": cfg["nonresident_rate"]}
                       for code, cfg in LOCALITIES.items()},
        "reciprocity": reciprocity,
        "group_term_life_table_i": [{"max_age": age, "monthly_cost_per_1000": rate} for age, rate in GTL_TABLE_I],
        "group_term_life_excludable_coverage": str(dec(GTL_EXCLUDABLE_COVERAGE)),
        "limits": {
            "elective_deferral_402g": str(dec(DEFERRAL_LIMIT_402G)),
            "catch_up_50_plus": str(dec(DEFERRAL_CATCHUP_50)),
            "hsa_self_only": str(dec(HSA_LIMIT_SELF)),
            "hsa_family": str(dec(HSA_LIMIT_FAMILY)),
            "hsa_catch_up_55_plus": str(dec(HSA_CATCHUP_55)),
            "dependent_care_fsa": str(dec(DEPENDENT_CARE_LIMIT)),
            "annual_compensation_limit": str(dec(ANNUAL_COMP_LIMIT)),
        },
    }


def build_pay_groups(anchor: datetime, count: int) -> list[dict[str, Any]]:
    """Current period for each pay group, anchored to the dataset anchor date."""
    pay_date = anchor.date()
    total = sum(spec[4] for spec in PAY_GROUP_SPECS)
    groups: list[dict[str, Any]] = []
    assigned = 0
    for index, (gid, freq, per_year, weeks, nominal) in enumerate(PAY_GROUP_SPECS):
        if index == len(PAY_GROUP_SPECS) - 1:
            headcount = max(0, count - assigned)
        else:
            headcount = int(round(count * nominal / total))
            headcount = min(headcount, max(0, count - assigned))
        assigned += headcount
        period_end = pay_date - timedelta(days=5)
        period_start = period_end - timedelta(days=7 * weeks - 1)
        # Align the first workweek to a Monday so weekly overtime is well defined.
        period_start = period_start - timedelta(days=period_start.weekday())
        period_end = period_start + timedelta(days=7 * weeks - 1)
        day_of_year = period_end.timetuple().tm_yday
        periods_paid = max(1, min(per_year - 1, int(per_year * (day_of_year - 1) / 366)))
        groups.append({
            "pay_group_id": gid, "frequency": freq, "periods_per_year": per_year, "workweeks_in_period": weeks,
            "period_start": period_start.isoformat(), "period_end": period_end.isoformat(),
            "pay_date": pay_date.isoformat(), "periods_paid_ytd": periods_paid,
            "period_number": periods_paid + 1, "headcount": headcount,
        })
    return groups


def table_i_rate(age: int) -> Decimal:
    for max_age, rate in GTL_TABLE_I:
        if age <= max_age:
            return Decimal(rate)
    return Decimal(GTL_TABLE_I[-1][1])


def scenario_plan(count: int, rng: random.Random) -> list[str]:
    plan: list[str] = []
    for label, nominal in SCENARIO_TARGETS:
        share = max(1, int(round(nominal * count / DEFAULT_COUNT))) if count >= 20 else 1
        plan += [label] * min(share, max(0, count - len(plan)))
    plan += ["CLEAN"] * max(0, count - len(plan))
    plan = plan[:count]
    rng.shuffle(plan)
    return plan


def pick_locations(rng: random.Random, scenario: str) -> dict[str, Any]:
    """Work locations, resident state and resident locality for one employee."""
    single_states = ["PA", "NJ", "NY", "OH", "TX"]
    if scenario == "RECIPROCITY":
        work_state, residence = rng.choice([("PA", "NJ"), ("NJ", "PA"), ("PA", "OH"), ("OH", "PA")])
        locality = "PHILADELPHIA" if work_state == "PA" and rng.random() < 0.35 else (
            "COLUMBUS" if work_state == "OH" and rng.random() < 0.35 else None)
        return {"locations": [(work_state, locality)], "residence_state": residence,
                "residence_locality": None, "reciprocity_certificate": True}
    if scenario == "MULTI_STATE":
        primary, secondary = rng.choice([("PA", "NY"), ("NJ", "NY"), ("NY", "PA"), ("OH", "PA"),
                                         ("TX", "NY"), ("PA", "TX"), ("NJ", "PA")])
        loc_a = "PHILADELPHIA" if primary == "PA" and rng.random() < 0.4 else (
            "COLUMBUS" if primary == "OH" and rng.random() < 0.4 else None)
        residence = primary
        return {"locations": [(primary, loc_a), (secondary, None)], "residence_state": residence,
                "residence_locality": loc_a if rng.random() < 0.5 else None,
                "reciprocity_certificate": False}
    if scenario == "CLEAN":
        state = rng.choice(single_states)
        return {"locations": [(state, None)], "residence_state": state, "residence_locality": None,
                "reciprocity_certificate": False}
    state = rng.choice(single_states)
    locality = None
    if state == "PA" and rng.random() < 0.25:
        locality = "PHILADELPHIA"
    elif state == "OH" and rng.random() < 0.25:
        locality = "COLUMBUS"
    residence = state
    if rng.random() < 0.12:
        residence = rng.choice([s for s in single_states if s != state and (s, state) not in RECIPROCITY_PAIRS
                                and (state, s) not in RECIPROCITY_PAIRS] or [state])
    return {"locations": [(state, locality)], "residence_state": residence,
            "residence_locality": locality if residence == state and locality and rng.random() < 0.5 else None,
            "reciprocity_certificate": False}


def pick_pay_basis(rng: random.Random, scenario: str) -> str:
    if scenario == "TIP_CREDIT_SHORTFALL":
        return "TIPPED"
    if scenario == "OT_WITH_BONUS":
        return rng.choice(["HOURLY", "HOURLY", "SALARIED_NONEXEMPT", "PIECE_RATE", "COMMISSION"])
    if scenario in HIGH_EARNER_SCENARIOS:
        return "SALARIED_EXEMPT"
    if scenario == "IMPUTED_GTL":
        return rng.choice(["SALARIED_EXEMPT", "SALARIED_EXEMPT", "HOURLY"])
    return rng.choices(["HOURLY", "SALARIED_EXEMPT", "SALARIED_NONEXEMPT", "TIPPED", "PIECE_RATE", "COMMISSION"],
                       weights=[36, 26, 13, 9, 8, 8], k=1)[0]


def build_workweeks(rng: random.Random, scenario: str, basis: str, group: dict[str, Any],
                    locations: list[tuple[str, str | None]], base_rate: Decimal,
                    tipped_cash_wage: Decimal, state_minimum: Decimal) -> list[dict[str, Any]]:
    weeks = group["workweeks_in_period"]
    start = date.fromisoformat(group["period_start"])
    exempt = basis == "SALARIED_EXEMPT"
    out: list[dict[str, Any]] = []
    for index in range(weeks):
        week_start = start + timedelta(days=7 * index)
        if exempt:
            hours = Decimal(str(round(rng.uniform(38.0, 45.0), 2)))
            overtime = Decimal("0.00")
            double_time = Decimal("0.00")
        else:
            if scenario == "OT_WITH_BONUS":
                overtime = Decimal(str(round(rng.uniform(3.0, 13.0), 2)))
            elif basis == "TIPPED":
                overtime = Decimal(str(round(rng.uniform(0.0, 5.0), 2))) if rng.random() < 0.35 else Decimal("0.00")
            else:
                overtime = Decimal(str(round(rng.uniform(1.0, 9.0), 2))) if rng.random() < 0.3 else Decimal("0.00")
            if overtime > 0:
                hours = Decimal("40.00") + overtime
                double_time = (overtime * Decimal("0.5")).quantize(Decimal("0.01")) if rng.random() < 0.18 \
                    else Decimal("0.00")
            else:
                hours = Decimal(str(round(rng.uniform(28.0, 40.0) if basis == "TIPPED"
                                          else rng.uniform(34.0, 40.0), 2)))
                double_time = Decimal("0.00")
        # Split the week's hours across the work locations.
        segments: list[dict[str, Any]] = []
        if len(locations) > 1:
            split = Decimal(str(rng.choice([0.4, 0.5, 0.6, 0.7])))
            first = (hours * split).quantize(Decimal("0.01"))
            parts = [first, hours - first]
        else:
            parts = [hours]
        multi_rate = basis in ("HOURLY", "SALARIED_NONEXEMPT") and scenario == "OT_WITH_BONUS" \
            and len(locations) == 1 and rng.random() < 0.5
        if multi_rate:
            half = (hours / 2).quantize(Decimal("0.01"))
            parts = [half, hours - half]
            segment_states = [locations[0], locations[0]]
            rates = [base_rate, (base_rate * Decimal(str(rng.choice([1.15, 1.25, 0.9])))).quantize(Decimal("0.01"))]
        else:
            segment_states = locations[:len(parts)]
            rates = [base_rate] * len(parts)
        for (state, locality), part, rate in zip(segment_states, parts, rates):
            if basis == "TIPPED":
                pay_rate = tipped_cash_wage
                flsa_rate = state_minimum
            elif basis in ("PIECE_RATE",):
                pay_rate = Decimal("0.00")
                flsa_rate = Decimal("0.00")
            elif basis in ("SALARIED_EXEMPT", "SALARIED_NONEXEMPT"):
                pay_rate = Decimal("0.00")
                flsa_rate = Decimal("0.00")
            else:
                pay_rate = rate
                flsa_rate = rate
            segments.append({"state": state, "locality": locality, "hours": str(part.quantize(Decimal("0.01"))),
                             "pay_rate": str(dec(pay_rate)), "flsa_base_rate": str(dec(flsa_rate))})
        shift_hours = Decimal("0.00")
        shift_rate = Decimal("0.00")
        if not exempt and rng.random() < (0.75 if scenario == "OT_WITH_BONUS" else 0.3):
            shift_hours = (hours * Decimal(str(rng.choice([0.25, 0.5, 1.0])))).quantize(Decimal("0.01"))
            shift_rate = Decimal(str(rng.choice([1.00, 1.50, 2.25, 3.00])))
        bonus = Decimal("0.00")
        if scenario == "OT_WITH_BONUS":
            bonus = Decimal(str(round(rng.uniform(90.0, 420.0), 2)))
        elif not exempt and rng.random() < 0.12:
            bonus = Decimal(str(round(rng.uniform(25.0, 150.0), 2)))
        tips = Decimal("0.00")
        if basis == "TIPPED":
            spread = max(Decimal("0.00"), state_minimum - tipped_cash_wage)
            factor = Decimal("0.30") if scenario == "TIP_CREDIT_SHORTFALL" else Decimal(str(round(rng.uniform(1.4, 3.2), 2)))
            tips = (hours * spread * factor).quantize(Decimal("0.01"))
        piece_units = 0
        piece_rate = Decimal("0.00")
        if basis == "PIECE_RATE":
            piece_units = rng.randint(260, 900)
            piece_rate = Decimal(str(round(rng.uniform(0.85, 3.20), 2)))
        commission = Decimal("0.00")
        if basis == "COMMISSION":
            commission = Decimal(str(round(rng.uniform(420.0, 2600.0), 2)))
        out.append({
            "week_start": week_start.isoformat(),
            "segments": segments,
            "overtime_hours": str(overtime),
            "double_time_hours": str(double_time),
            "shift_differential_hours": str(shift_hours),
            "shift_differential_rate": str(dec(shift_rate)),
            "nondiscretionary_bonus": str(dec(bonus)),
            "tips_reported": str(dec(tips)),
            "piece_units": piece_units,
            "piece_rate": str(dec(piece_rate)),
            "commission_earnings": str(dec(commission)),
        })
    return out


def estimate_period_gross(basis: str, base_rate: Decimal, annual_salary: Decimal,
                          weeks: list[dict[str, Any]], periods_per_year: int) -> Decimal:
    total = Decimal("0.00")
    for week in weeks:
        if basis in ("SALARIED_EXEMPT", "SALARIED_NONEXEMPT"):
            continue
        for segment in week["segments"]:
            total += Decimal(segment["hours"]) * Decimal(segment["pay_rate"])
        total += Decimal(week["shift_differential_hours"]) * Decimal(week["shift_differential_rate"])
        total += Decimal(week["nondiscretionary_bonus"]) + Decimal(week["tips_reported"])
        total += Decimal(week["piece_units"]) * Decimal(week["piece_rate"])
        total += Decimal(week["commission_earnings"])
    if basis in ("SALARIED_EXEMPT", "SALARIED_NONEXEMPT"):
        total += annual_salary / Decimal(periods_per_year)
        for week in weeks:
            total += Decimal(week["shift_differential_hours"]) * Decimal(week["shift_differential_rate"])
            total += Decimal(week["nondiscretionary_bonus"])
    return dec(total)


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    tables = build_tax_tables()
    groups = build_pay_groups(anchor, count)
    by_group = {g["pay_group_id"]: g for g in groups}
    membership: list[str] = []
    for group in groups:
        membership += [group["pay_group_id"]] * group["headcount"]
    rng.shuffle(membership)
    plan = scenario_plan(count, rng)
    employees: list[dict[str, Any]] = []
    for index in range(count):
        scenario = plan[index]
        group = by_group[membership[index]]
        periods_per_year = group["periods_per_year"]
        basis = pick_pay_basis(rng, scenario)
        geo = pick_locations(rng, scenario)
        locations: list[tuple[str, str | None]] = geo["locations"]
        primary_state, primary_locality = locations[0]
        state_cfg = STATE_TABLES[primary_state]
        state_minimum = Decimal(state_cfg["minimum_wage"])
        tipped_cash = Decimal(state_cfg["tipped_cash_wage"])
        age = rng.randint(21, 68)
        if scenario == "402G_LIMIT_HIT" and rng.random() < 0.5:
            age = rng.randint(50, 66)
        department = {"TIPPED": "HOSPITALITY", "PIECE_RATE": "MANUFACTURING",
                      "COMMISSION": "SALES"}.get(basis) or rng.choice(DEPARTMENTS[:6])
        base_rate = Decimal("0.00")
        annual_salary = Decimal("0.00")
        if basis == "HOURLY":
            base_rate = dec(rng.uniform(18.0, 52.0))
        elif basis == "TIPPED":
            base_rate = tipped_cash
        elif basis == "PIECE_RATE":
            base_rate = dec(rng.uniform(16.0, 24.0))
        elif basis == "COMMISSION":
            base_rate = dec(rng.uniform(15.5, 26.0))
        elif basis == "SALARIED_NONEXEMPT":
            annual_salary = dec(rng.uniform(46000.0, 78000.0))
            base_rate = dec(annual_salary / Decimal("2080"))
        else:
            if scenario in HIGH_EARNER_SCENARIOS:
                annual_salary = dec(rng.uniform(235000.0, 520000.0))
            elif scenario == "IMPUTED_GTL":
                annual_salary = dec(rng.uniform(78000.0, 190000.0))
            else:
                annual_salary = dec(rng.uniform(68000.0, 205000.0))
            base_rate = dec(annual_salary / Decimal("2080"))
        weeks = build_workweeks(rng, scenario, basis, group, locations, base_rate, tipped_cash, state_minimum)
        est_gross = estimate_period_gross(basis, base_rate, annual_salary, weeks, periods_per_year)
        annual_comp = annual_salary if annual_salary > 0 else dec(est_gross * Decimal(periods_per_year))

        filing_status = rng.choices(["SINGLE", "MARRIED_JOINTLY", "HEAD_OF_HOUSEHOLD"],
                                    weights=[48, 40, 12], k=1)[0]
        dependents = rng.choices([0, 1, 2, 3], weights=[52, 23, 18, 7], k=1)[0]
        federal_w4 = {
            "filing_status": filing_status,
            "step2_multiple_jobs": rng.random() < (0.10 if scenario == "CLEAN" else 0.22),
            "step3_dependent_credit_annual": str(dec(dependents * 2000)),
            "step4a_other_income_annual": str(dec(rng.choice([0, 0, 0, 1200, 3600, 9000]))),
            "step4b_deductions_annual": str(dec(rng.choice([0, 0, 0, 2500, 7500, 16000]))),
            "step4c_extra_withholding_per_period": str(dec(rng.choice([0, 0, 0, 0, 25, 50, 125]))),
            "exempt": False,
            "form_year": 2020,
        }
        certificates = []
        cert_states = {primary_state, geo["residence_state"]} | {s for s, _ in locations}
        for code in sorted(cert_states):
            on_file = True
            if scenario not in ("CLEAN", "RECIPROCITY") and code != geo["residence_state"] \
                    and rng.random() < 0.30:
                on_file = False
            certificates.append({
                "state": code,
                "filing_status": "MARRIED" if filing_status == "MARRIED_JOINTLY" else "SINGLE",
                "allowances": rng.randint(0, 3) if STATE_TABLES[code]["method"] == "BRACKETED" else 0,
                "additional_withholding_per_period": str(dec(rng.choice([0, 0, 0, 0, 15, 40]))),
                "exempt": False,
                "on_file": on_file,
                "reciprocity_exemption": bool(geo["reciprocity_certificate"]) and code == primary_state,
            })

        trad_pct = Decimal("0.00")
        roth_pct = Decimal("0.00")
        if scenario == "402G_LIMIT_HIT":
            trad_pct = Decimal(str(round(rng.uniform(0.12, 0.25), 4)))
            roth_pct = Decimal(str(round(rng.uniform(0.0, 0.05), 4)))
        elif rng.random() < 0.72:
            trad_pct = Decimal(str(round(rng.uniform(0.01, 0.10), 4)))
            if rng.random() < 0.3:
                roth_pct = Decimal(str(round(rng.uniform(0.01, 0.04), 4)))
        hsa_tier = rng.choice(["NONE", "SELF", "SELF", "FAMILY"])
        hsa_per_period = Decimal("0.00")
        if hsa_tier != "NONE":
            annual_target = Decimal(str(HSA_LIMIT_FAMILY if hsa_tier == "FAMILY" else HSA_LIMIT_SELF))
            factor = Decimal("1.35") if scenario == "402G_LIMIT_HIT" else Decimal(str(round(rng.uniform(0.3, 1.0), 2)))
            hsa_per_period = dec(annual_target * factor / Decimal(periods_per_year))
        pretax = {
            "traditional_401k_percent": str(trad_pct),
            "hsa_coverage_tier": hsa_tier,
            "hsa_per_period": str(dec(hsa_per_period)),
            "section125_medical_per_period": str(dec(rng.choice([0, 45, 72, 110, 165, 240]))),
            "section125_dependent_care_per_period": str(dec(
                rng.choice([0, 0, 0, 0, 95, 210, 420]) if dependents else 0)),
        }
        posttax = {
            "roth_401k_percent": str(roth_pct),
            "union_dues_per_period": str(dec(rng.choice([0, 0, 0, 0, 18, 32, 55])
                                             if basis in ("HOURLY", "PIECE_RATE", "SALARIED_NONEXEMPT") else 0)),
        }

        garnishments: list[dict[str, Any]] = []
        if scenario == "GARNISHMENT_CAP":
            supports_second = rng.random() < 0.45
            arrears = rng.random() < 0.4
            garnishments.append({
                "order_id": f"CS-{rng.randint(100000, 999999)}", "order_type": "CHILD_SUPPORT",
                "priority": 1, "amount_per_period": str(dec(est_gross * Decimal("0.72"))),
                "supports_second_family": supports_second, "arrears_12_weeks": arrears,
                "issued_on": (date.fromisoformat(group["period_start"]) - timedelta(days=rng.randint(60, 900))).isoformat(),
            })
            if rng.random() < 0.45:
                garnishments.append({
                    "order_id": f"CR-{rng.randint(100000, 999999)}", "order_type": "CREDITOR",
                    "priority": 4, "amount_per_period": str(dec(est_gross * Decimal("0.2"))),
                    "supports_second_family": False, "arrears_12_weeks": False,
                    "issued_on": (date.fromisoformat(group["period_start"]) - timedelta(days=rng.randint(30, 400))).isoformat(),
                })
        elif scenario != "CLEAN" and rng.random() < 0.16:
            kind = rng.choice(["CHILD_SUPPORT", "FEDERAL_TAX_LEVY", "STUDENT_LOAN", "CREDITOR"])
            priority = {"CHILD_SUPPORT": 1, "FEDERAL_TAX_LEVY": 2, "STUDENT_LOAN": 3, "CREDITOR": 4}[kind]
            amount = est_gross * Decimal(str(rng.choice([0.08, 0.12, 0.18, 0.95])))
            garnishments.append({
                "order_id": f"{kind[:2]}-{rng.randint(100000, 999999)}", "order_type": kind,
                "priority": priority, "amount_per_period": str(dec(amount)),
                "supports_second_family": rng.random() < 0.4, "arrears_12_weeks": False,
                "issued_on": (date.fromisoformat(group["period_start"]) - timedelta(days=rng.randint(30, 900))).isoformat(),
            })

        if scenario == "IMPUTED_GTL":
            coverage = dec(max(Decimal("120000"), annual_comp * Decimal(str(rng.choice([2, 2, 3])))))
        elif scenario == "CLEAN":
            coverage = dec(min(Decimal(str(GTL_EXCLUDABLE_COVERAGE)), annual_comp))
        else:
            coverage = dec(annual_comp if rng.random() < 0.3 else min(Decimal(str(GTL_EXCLUDABLE_COVERAGE)),
                                                                      annual_comp))
        employer = {
            "match_rate": str(Decimal(str(rng.choice([0.5, 0.5, 1.0])))),
            "match_deferral_cap_percent": str(Decimal(str(rng.choice([0.03, 0.04, 0.05, 0.06])))),
            "health_premium_per_period": str(dec(Decimal(str(rng.choice([180, 265, 340, 470, 610])))
                                                 * Decimal("12") / Decimal(periods_per_year))),
            "group_term_life_coverage": str(coverage),
        }

        periods_paid = group["periods_paid_ytd"]
        fica_base_est = dec(est_gross - Decimal(pretax["section125_medical_per_period"])
                            - Decimal(pretax["section125_dependent_care_per_period"]) - hsa_per_period)
        fica_base_est = max(Decimal("0.00"), fica_base_est)
        ytd_gross = dec(est_gross * Decimal(periods_paid))
        ytd_fica_wages = dec(fica_base_est * Decimal(periods_paid))
        if scenario == "SS_WAGE_BASE_CROSSOVER":
            ytd_ss_wages = dec(Decimal(str(SS_WAGE_BASE)) - fica_base_est * Decimal("0.45"))
            ytd_medicare_wages = max(ytd_fica_wages, ytd_ss_wages)
        elif scenario == "ADDL_MEDICARE":
            ytd_ss_wages = dec(SS_WAGE_BASE)
            ytd_medicare_wages = dec(Decimal(str(ADDL_MEDICARE_THRESHOLD)) - fica_base_est * Decimal("0.35"))
        else:
            ytd_medicare_wages = min(ytd_fica_wages, dec(Decimal(str(ADDL_MEDICARE_THRESHOLD))
                                                         - fica_base_est * Decimal("2") - Decimal("5000")))
            ytd_medicare_wages = max(Decimal("0.00"), ytd_medicare_wages)
            ytd_ss_wages = min(ytd_medicare_wages, dec(Decimal(str(SS_WAGE_BASE)) * Decimal("0.80")
                                                       - fica_base_est))
            ytd_ss_wages = max(Decimal("0.00"), ytd_ss_wages)
            ytd_gross = min(ytd_gross, dec(ytd_medicare_wages + Decimal("4000")))
        deferral_per_period = dec(est_gross * (trad_pct + roth_pct))
        applicable_limit = Decimal(str(DEFERRAL_LIMIT_402G))
        if age >= 50:
            applicable_limit += Decimal(str(DEFERRAL_CATCHUP_50))
        if scenario == "402G_LIMIT_HIT":
            room = dec(deferral_per_period * Decimal(str(round(rng.uniform(0.1, 0.6), 2))))
            ytd_trad = dec(max(Decimal("0.00"), applicable_limit - room))
            ytd_roth = Decimal("0.00")
        else:
            ytd_trad = dec(min(est_gross * trad_pct * Decimal(periods_paid),
                               Decimal(str(DEFERRAL_LIMIT_402G)) * Decimal("0.5")))
            ytd_roth = dec(min(est_gross * roth_pct * Decimal(periods_paid),
                               Decimal(str(DEFERRAL_LIMIT_402G)) * Decimal("0.2")))
        ytd = {
            "periods_paid": periods_paid,
            "gross": str(dec(max(ytd_gross, Decimal("0.00")))),
            "federal_taxable_wages": str(dec(max(Decimal("0.00"), ytd_medicare_wages - ytd_trad))),
            "social_security_wages": str(dec(min(ytd_ss_wages, Decimal(str(SS_WAGE_BASE))))),
            "medicare_wages": str(dec(ytd_medicare_wages)),
            "federal_income_tax": str(dec(ytd_medicare_wages * Decimal("0.14"))),
            "social_security_tax": str(dec(min(ytd_ss_wages, Decimal(str(SS_WAGE_BASE))) * Decimal(SS_RATE))),
            "medicare_tax": str(dec(ytd_medicare_wages * Decimal(MEDICARE_RATE))),
            "additional_medicare_tax": str(dec(max(Decimal("0.00"), ytd_medicare_wages
                                                   - Decimal(str(ADDL_MEDICARE_THRESHOLD)))
                                               * Decimal(ADDL_MEDICARE_RATE))),
            "state_income_tax": str(dec(ytd_medicare_wages * Decimal("0.03"))),
            "local_income_tax": str(dec(ytd_medicare_wages * Decimal("0.005") if primary_locality else 0)),
            "traditional_401k": str(ytd_trad),
            "roth_401k": str(ytd_roth),
            # Year-to-date can never exceed the employee's own coverage-tier limit (plus catch-up at 55),
            # and is held below it so the current period still has room the engine has to cap.
            "hsa": str(dec(min(hsa_per_period * Decimal(periods_paid),
                               (Decimal(str(HSA_LIMIT_FAMILY if hsa_tier == "FAMILY" else HSA_LIMIT_SELF))
                                + (Decimal(str(HSA_CATCHUP_55)) if age >= 55 else Decimal("0")))
                               * Decimal("0.85")))),
            "dependent_care_fsa": str(dec(min(Decimal(pretax["section125_dependent_care_per_period"])
                                              * Decimal(periods_paid),
                                              Decimal(str(DEPENDENT_CARE_LIMIT)) * Decimal("0.7")))),
            "futa_wages": str(dec(min(ytd_fica_wages, Decimal(str(FUTA_WAGE_BASE))))),
            "unemployment_wages_by_state": {
                state: str(dec(min(ytd_fica_wages, Decimal(str(STATE_TABLES[state]["suta_wage_base"])))))
                for state, _ in locations},
        }

        employees.append({
            "employee_id": f"EMP-{index + 1:05d}",
            "legal_name": f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            "department": department,
            "pay_group_id": group["pay_group_id"],
            "hire_date": (date.fromisoformat(group["period_start"])
                          - timedelta(days=rng.randint(40, 4200))).isoformat(),
            "age_at_year_end": age,
            "pay_basis": basis,
            "flsa_status": "EXEMPT" if basis == "SALARIED_EXEMPT" else "NON_EXEMPT",
            "base_hourly_rate": str(dec(base_rate)),
            "annual_salary": str(dec(annual_salary)),
            "primary_work_state": primary_state,
            "primary_work_locality": primary_locality,
            "residence_state": geo["residence_state"],
            "residence_locality": geo["residence_locality"],
            "work_locations": [{"state": s, "locality": loc} for s, loc in locations],
            "federal_w4": federal_w4,
            "state_certificates": certificates,
            "pretax_deductions": pretax,
            "posttax_deductions": posttax,
            "garnishment_orders": sorted(garnishments, key=lambda o: o["priority"]),
            "employer_contributions": employer,
            "timecard": {
                "workweeks": weeks,
                "holiday_hours": str(Decimal(str(round(rng.choice([0.0, 0.0, 0.0, 8.0]) if basis != "SALARIED_EXEMPT"
                                                       else 0.0, 2)))),
                "paid_leave_hours": str(Decimal(str(round(rng.choice([0.0, 0.0, 4.0, 8.0, 16.0])
                                                          if basis != "SALARIED_EXEMPT" else 0.0, 2)))),
            },
            "ytd": ytd,
            "synthetic_scenario": scenario,
        })
    return {"tax_tables": tables, "pay_groups": groups, "employees": employees}


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative money, bracket monotonicity."""
    tables = body["tax_tables"]
    groups = {g["pay_group_id"]: g for g in body["pay_groups"]}
    if not groups:
        raise AssertionError("no pay groups")
    for schedule in tables["federal"]["percentage_method_annual_brackets"].values():
        for status, rows in schedule.items():
            overs = [Decimal(r["over"]) for r in rows]
            if overs != sorted(overs) or overs[0] != Decimal("0.00"):
                raise AssertionError(f"federal brackets for {status} are not monotonic from zero")
            for previous, current in zip(rows, rows[1:]):
                expected = Decimal(previous["base_tax"]) + Decimal(previous["rate"]) * (
                    Decimal(current["over"]) - Decimal(previous["over"]))
                if dec(expected) != Decimal(current["base_tax"]):
                    raise AssertionError(f"federal bracket base_tax inconsistent for {status}")
    for code, cfg in tables["states"].items():
        if cfg["method"] == "BRACKETED" and not cfg["annual_brackets"]:
            raise AssertionError(f"{code}: bracketed state without brackets")
        if cfg["method"] == "FLAT" and Decimal(cfg["flat_rate"]) <= 0:
            raise AssertionError(f"{code}: flat state without a rate")
    for locality, cfg in tables["localities"].items():
        if cfg["state"] not in tables["states"]:
            raise AssertionError(f"{locality}: unknown state {cfg['state']}")
    seen: set[str] = set()
    for employee in body["employees"]:
        eid = employee["employee_id"]
        if eid in seen:
            raise AssertionError(f"duplicate employee {eid}")
        seen.add(eid)
        if employee["pay_group_id"] not in groups:
            raise AssertionError(f"{eid}: unknown pay group")
        group = groups[employee["pay_group_id"]]
        if len(employee["timecard"]["workweeks"]) != group["workweeks_in_period"]:
            raise AssertionError(f"{eid}: workweek count does not match the pay group")
        if employee["residence_state"] not in tables["states"]:
            raise AssertionError(f"{eid}: unknown residence state")
        for location in employee["work_locations"]:
            if location["state"] not in tables["states"]:
                raise AssertionError(f"{eid}: unknown work state {location['state']}")
            if location["locality"] and location["locality"] not in tables["localities"]:
                raise AssertionError(f"{eid}: unknown locality {location['locality']}")
        cert_states = {c["state"] for c in employee["state_certificates"]}
        for location in employee["work_locations"]:
            if location["state"] not in cert_states:
                raise AssertionError(f"{eid}: no certificate row for work state {location['state']}")
        for week in employee["timecard"]["workweeks"]:
            hours = sum(Decimal(s["hours"]) for s in week["segments"])
            if hours < 0:
                raise AssertionError(f"{eid}: negative hours")
            if Decimal(week["overtime_hours"]) < 0 or Decimal(week["double_time_hours"]) < 0:
                raise AssertionError(f"{eid}: negative premium hours")
            if Decimal(week["double_time_hours"]) > Decimal(week["overtime_hours"]):
                raise AssertionError(f"{eid}: double-time hours exceed overtime hours")
            if Decimal(week["overtime_hours"]) > hours:
                raise AssertionError(f"{eid}: overtime hours exceed hours worked")
            if Decimal(week["shift_differential_hours"]) > hours:
                raise AssertionError(f"{eid}: shift differential hours exceed hours worked")
        for key, value in employee["ytd"].items():
            if key in ("periods_paid", "unemployment_wages_by_state"):
                continue
            if Decimal(value) < 0:
                raise AssertionError(f"{eid}: negative year-to-date {key}")
        if Decimal(employee["ytd"]["social_security_wages"]) > Decimal(
                tables["federal"]["social_security_wage_base"]):
            raise AssertionError(f"{eid}: year-to-date Social Security wages above the wage base")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "payroll_employees", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["employees"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "tax_year": TAX_YEAR, "currency": "USD",
                         "notes": "Money as decimal strings; hours as decimal strings; rates as decimal "
                                  "fractions. All employees, employers and names are fictional. "
                                  + ILLUSTRATIVE_NOTE},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    basis: dict[str, int] = {}
    for employee in payload["employees"]:
        counts[employee["synthetic_scenario"]] = counts.get(employee["synthetic_scenario"], 0) + 1
        basis[employee["pay_basis"]] = basis.get(employee["pay_basis"], 0) + 1
    ytd = sum(Decimal(e["ytd"]["gross"]) for e in payload["employees"])
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"pay basis: {dict(sorted(basis.items()))}",
            f"pay groups: {[(g['pay_group_id'], g['headcount'], g['period_start'], g['period_end']) for g in payload['pay_groups']]}",
            f"year-to-date gross across the population: {dec(ytd)}"]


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
