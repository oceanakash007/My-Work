#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``loan_applications.json`` for the Consumer Loan & Mortgage
Underwriting service.

Sections
--------
* ``products``: underwriting guidelines for four fictional programs
  (MORTGAGE_30Y, MORTGAGE_15Y, AUTO, PERSONAL): allowed terms, amount limits,
  minimum credit score, maximum front-end and back-end DTI, maximum LTV and
  CLTV (by occupancy and for cash-out refinances), reserve months, income
  verification rules, bankruptcy waiting periods, late-payment limits and
  minimum employment history. All values are illustrative.
* ``rate_sheet``: illustrative base rates by product and credit-score band,
  a mortgage loan-level price adjustment (LLPA-style) grid in points by score
  band and LTV band, and fixed adjustments (cash-out, second home,
  investment property, auto LTV and term, personal-loan term).
* ``assumptions``: illustrative property-tax, hazard-insurance and private
  mortgage insurance (PMI) rates for the PITI estimate.
* ``applications``: 500 applications with requested amount, term, purchase
  price and appraised or book value, down payment, financed extras, gross
  monthly income with type and verification status, stated and
  credit-bureau monthly debts, credit score, late payments, bankruptcies with
  filing and discharge dates, employment months, liquid assets, closing
  costs, fees and pipeline status (PENDING, DECISIONED, FUNDED, WITHDRAWN).

No protected attribute (race, colour, religion, national origin, sex,
marital status, age, receipt of public assistance) and no geography is
generated. Applicants are identified only by a random pseudonymous token.

Ground truth (never read by the service)
----------------------------------------
* ``synthetic_true_decision``: APPROVE, APPROVE_WITH_CONDITIONS,
  COUNTER_OFFER, REFER or DECLINE, the class each scenario was built to be.
* ``synthetic_data_issues``: seeded data-quality problems.
  DOWN_PAYMENT_MISMATCH, APPRAISAL_VARIANCE, BANKRUPTCY_DATES_INCONSISTENT,
  DUPLICATE_APPLICATION, TERM_NOT_ALLOWED, INCOME_UNVERIFIED and
  NO_CREDIT_SCORE make the file a REFER; UNDISCLOSED_DEBT and
  STALE_VERIFICATION produce conditions.
* ``synthetic_scenario``: the generating scenario, for example DECLINE_SCORE
  or CONDITIONS:PMI.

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

DATASET_FILENAME = "loan_applications.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 27_2026
SCHEMA_VERSION = "1.0.0"

MORTGAGES = ("MORTGAGE_30Y", "MORTGAGE_15Y")


def _mortgage(product: str, terms: list[int], max_ltv: float, description: str) -> dict[str, Any]:
    return {
        "product": product, "description": description, "secured_by": "PROPERTY", "allowed_terms_months": terms,
        "min_amount": 50000, "max_amount": 800000, "min_credit_score": 620,
        "max_front_dti_pct": 33.0, "max_back_dti_pct": 45.0, "max_ltv_pct": max_ltv, "max_cltv_pct": 100.0,
        "cash_out_max_ltv_pct": 80.0,
        "occupancy_max_ltv_pct": {"PRIMARY": max_ltv, "SECOND_HOME": 90.0, "INVESTMENT": 85.0},
        "reserves_months_required": 2.0, "occupancy_reserves_months": {"PRIMARY": 2.0, "SECOND_HOME": 2.0, "INVESTMENT": 6.0},
        "requires_verified_income": True, "stated_income_max_amount": None,
        "bankruptcy_wait_months_ch7": 48, "bankruptcy_wait_months_ch13": 24,
        "max_lates_30d_12m": 1, "max_lates_90d_24m": 0, "min_employment_months": 6, "min_self_employed_months": 24,
    }


PRODUCTS: dict[str, dict[str, Any]] = {
    "MORTGAGE_30Y": _mortgage("MORTGAGE_30Y", [360], 97.0, "30-year fixed-rate first-lien mortgage"),
    "MORTGAGE_15Y": _mortgage("MORTGAGE_15Y", [180], 95.0, "15-year fixed-rate first-lien mortgage"),
    "AUTO": {
        "product": "AUTO", "description": "Fixed-rate auto loan secured by the vehicle", "secured_by": "VEHICLE",
        "allowed_terms_months": [36, 48, 60, 72, 84], "min_amount": 5000, "max_amount": 100000, "min_credit_score": 580,
        "max_front_dti_pct": None, "max_back_dti_pct": 45.0, "max_ltv_pct": 125.0, "max_cltv_pct": None,
        "cash_out_max_ltv_pct": None, "occupancy_max_ltv_pct": {}, "reserves_months_required": 0.0,
        "occupancy_reserves_months": {}, "requires_verified_income": False, "stated_income_max_amount": 25000,
        "bankruptcy_wait_months_ch7": 12, "bankruptcy_wait_months_ch13": 12,
        "max_lates_30d_12m": 2, "max_lates_90d_24m": 1, "min_employment_months": 6, "min_self_employed_months": 12,
    },
    "PERSONAL": {
        "product": "PERSONAL", "description": "Unsecured fixed-rate personal installment loan", "secured_by": "NONE",
        "allowed_terms_months": [24, 36, 48, 60], "min_amount": 2000, "max_amount": 50000, "min_credit_score": 640,
        "max_front_dti_pct": None, "max_back_dti_pct": 40.0, "max_ltv_pct": None, "max_cltv_pct": None,
        "cash_out_max_ltv_pct": None, "occupancy_max_ltv_pct": {}, "reserves_months_required": 0.0,
        "occupancy_reserves_months": {}, "requires_verified_income": False, "stated_income_max_amount": 10000,
        "bankruptcy_wait_months_ch7": 24, "bankruptcy_wait_months_ch13": 24,
        "max_lates_30d_12m": 1, "max_lates_90d_24m": 0, "min_employment_months": 6, "min_self_employed_months": 24,
    },
}

SCORE_BANDS = [("760-850", 760, 850), ("740-759", 740, 759), ("720-739", 720, 739), ("700-719", 700, 719),
               ("680-699", 680, 699), ("660-679", 660, 679), ("640-659", 640, 659), ("620-639", 620, 639),
               ("580-619", 580, 619), ("300-579", 300, 579)]
BASE_RATES = {
    "MORTGAGE_30Y": [6.250, 6.375, 6.500, 6.625, 6.875, 7.125, 7.375, 7.750, 8.500, 9.500],
    "MORTGAGE_15Y": [5.625, 5.750, 5.875, 6.000, 6.250, 6.500, 6.750, 7.125, 7.875, 8.875],
    "AUTO": [5.990, 6.490, 6.990, 7.490, 8.490, 9.490, 10.990, 12.490, 14.990, 18.990],
    "PERSONAL": [9.490, 10.490, 11.490, 12.990, 14.490, 16.490, 18.990, 21.990, 25.990, 29.990],
}
LTV_BANDS = [("0-60.00", 60.0), ("60.01-70.00", 70.0), ("70.01-75.00", 75.0), ("75.01-80.00", 80.0),
             ("80.01-85.00", 85.0), ("85.01-90.00", 90.0), ("90.01-95.00", 95.0), ("95.01+", 999.0)]
LLPA = {
    "760-850": [0.000, 0.000, 0.125, 0.250, 0.250, 0.250, 0.250, 0.250],
    "740-759": [0.000, 0.125, 0.250, 0.500, 0.500, 0.500, 0.500, 0.500],
    "720-739": [0.000, 0.250, 0.500, 0.750, 0.875, 0.875, 0.750, 0.750],
    "700-719": [0.000, 0.375, 0.750, 1.000, 1.125, 1.125, 1.000, 1.000],
    "680-699": [0.000, 0.625, 1.125, 1.500, 1.625, 1.625, 1.375, 1.375],
    "660-679": [0.250, 1.000, 1.625, 2.125, 2.375, 2.250, 2.000, 2.000],
    "640-659": [0.375, 1.250, 1.875, 2.500, 2.750, 2.625, 2.375, 2.375],
    "620-639": [0.500, 1.500, 2.250, 2.750, 3.000, 2.875, 2.625, 2.625],
    "580-619": [0.750, 1.750, 2.500, 3.000, 3.250, 3.125, 2.875, 2.875],
    "300-579": [1.250, 2.250, 3.000, 3.500, 3.750, 3.625, 3.375, 3.375],
}
ADJUSTMENTS = {"CASH_OUT_REFI_POINTS": 0.750, "SECOND_HOME_POINTS": 1.125, "INVESTMENT_POINTS": 2.125,
               "AUTO_LTV_OVER_100_RATE": 0.500, "AUTO_LTV_OVER_120_RATE": 1.250, "AUTO_TERM_OVER_72_RATE": 0.750,
               "PERSONAL_TERM_OVER_48_RATE": 0.500}
POINTS_TO_RATE = 0.25
TAX_PCT = 1.10
INSURANCE_PCT = 0.35
PMI_BANDS = [(85.0, 0.30), (90.0, 0.45), (95.0, 0.62), (999.0, 0.85)]
BAD_TERMS = {"MORTGAGE_30Y": [240, 300, 480], "MORTGAGE_15Y": [120, 240], "AUTO": [96, 108], "PERSONAL": [12, 72, 84]}

KINDS = [("APPROVE", 34), ("CONDITIONS", 22), ("COUNTER", 10), ("REFER", 13), ("DECLINE_SCORE", 5),
         ("DECLINE_BANKRUPTCY", 3), ("DECLINE_DELINQUENCY", 4), ("DECLINE_DTI", 4), ("DECLINE_EMPLOYMENT", 2)]
PRODUCT_WEIGHTS = [("MORTGAGE_30Y", 35), ("MORTGAGE_15Y", 13), ("AUTO", 30), ("PERSONAL", 22)]
TRUE_DECISION = {"APPROVE": "APPROVE", "CONDITIONS": "APPROVE_WITH_CONDITIONS", "COUNTER": "COUNTER_OFFER",
                 "REFER": "REFER"}
REF_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def r100(x: float) -> int:
    return int(round(x / 100.0)) * 100


def pay(principal: float, annual_pct: float, n: int) -> float:
    """Level amortized payment, rounded to the cent."""
    if principal <= 0:
        return 0.0
    r = annual_pct / 1200.0
    if r == 0:
        return round(principal / n, 2)
    return round(principal * r / (1 - (1 + r) ** -n), 2)


def band_index(score: int | None) -> int:
    if score is None:
        return len(SCORE_BANDS) - 1
    for i, (_, lo, hi) in enumerate(SCORE_BANDS):
        if lo <= score <= hi:
            return i
    return len(SCORE_BANDS) - 1


def gen_rate(product: str, score: int | None, ltv: float, purpose: str, occupancy: str | None, term: int,
             points: float) -> float:
    bi = band_index(score)
    base = BASE_RATES[product][bi]
    if product in MORTGAGES:
        li = next((i for i, (_, mx) in enumerate(LTV_BANDS) if ltv <= mx), len(LTV_BANDS) - 1)
        pts = LLPA[SCORE_BANDS[bi][0]][li]
        if purpose == "CASH_OUT_REFI":
            pts += ADJUSTMENTS["CASH_OUT_REFI_POINTS"]
        if occupancy == "SECOND_HOME":
            pts += ADJUSTMENTS["SECOND_HOME_POINTS"]
        elif occupancy == "INVESTMENT":
            pts += ADJUSTMENTS["INVESTMENT_POINTS"]
        pts -= points
        return math.ceil((base + pts * POINTS_TO_RATE) * 8 - 1e-9) / 8
    if product == "AUTO":
        add = ADJUSTMENTS["AUTO_LTV_OVER_120_RATE"] if ltv > 120 else (ADJUSTMENTS["AUTO_LTV_OVER_100_RATE"] if ltv > 100 else 0.0)
        add += ADJUSTMENTS["AUTO_TERM_OVER_72_RATE"] if term > 72 else 0.0
        return round(base + add, 3)
    return round(base + (ADJUSTMENTS["PERSONAL_TERM_OVER_48_RATE"] if term > 48 else 0.0), 3)


def max_ltv_for(g: dict[str, Any], purpose: str, occupancy: str | None) -> float | None:
    if g["max_ltv_pct"] is None:
        return None
    cap = g["max_ltv_pct"]
    if occupancy and occupancy in g["occupancy_max_ltv_pct"]:
        cap = min(cap, g["occupancy_max_ltv_pct"][occupancy])
    if purpose == "CASH_OUT_REFI" and g["cash_out_max_ltv_pct"] is not None:
        cap = min(cap, g["cash_out_max_ltv_pct"])
    return cap


def pmi_pct(ltv: float) -> float:
    if ltv <= 80:
        return 0.0
    for mx, annual in PMI_BANDS:
        if ltv <= mx:
            return annual
    return PMI_BANDS[-1][1]


def make_application(rng: random.Random, product: str, kind: str, received: datetime,
                     anchor: datetime) -> dict[str, Any] | None:
    """Build one application for a scenario; return None when the random draw does not fit (caller retries)."""
    g = PRODUCTS[product]
    mortgage = product in MORTGAGES
    min_score = g["min_credit_score"]
    if mortgage:
        purpose = rng.choices(["PURCHASE", "RATE_TERM_REFI", "CASH_OUT_REFI"], weights=[65, 20, 15], k=1)[0]
        occupancy = rng.choices(["PRIMARY", "SECOND_HOME", "INVESTMENT"], weights=[85, 7, 8], k=1)[0]
    elif product == "AUTO":
        purpose, occupancy = "PURCHASE", None
    else:
        purpose, occupancy = rng.choice(["DEBT_CONSOLIDATION", "OTHER"]), None
    sub = ""
    if kind == "CONDITIONS":
        options = ["SELF_EMPLOYED", "UNDISCLOSED_DEBT", "MINOR_LATES", "STALE_VERIFICATION", "SHORT_TENURE"]
        if mortgage:
            options += ["PMI", "PMI", "PMI", "RESERVES_SHORT", "PAYMENT_SHOCK"]
        if product == "AUTO":
            options += ["HIGH_LTV", "HIGH_LTV"]
        sub = rng.choice(options)
        if sub in ("PMI", "PAYMENT_SHOCK"):
            purpose, occupancy = "PURCHASE", "PRIMARY"
    elif kind == "COUNTER":
        options = ["DTI", "DTI"] + (["LTV"] if g["max_ltv_pct"] is not None else []) + ([] if mortgage else ["AMOUNT"])
        sub = rng.choice(options)
    elif kind == "REFER":
        options = ["BANKRUPTCY_DATES_INCONSISTENT", "TERM_NOT_ALLOWED", "NO_CREDIT_SCORE", "INCOME_UNVERIFIED"]
        if purpose == "PURCHASE":
            options += ["DOWN_PAYMENT_MISMATCH", "APPRAISAL_VARIANCE"]
        sub = rng.choice(options)

    if kind == "DECLINE_SCORE":
        score: int | None = rng.randint(max(300, min_score - 90), min_score - 1)
    elif kind.startswith("DECLINE"):
        score = rng.randint(min_score + 15, 790)
    else:
        score = rng.randint(max(min_score + 40, 660), 825)
    term = rng.choice(g["allowed_terms_months"])

    if sub == "SELF_EMPLOYED" or kind == "DECLINE_EMPLOYMENT":
        itype = "SELF_EMPLOYED"
    elif sub == "SHORT_TENURE":
        itype = rng.choice(["SALARIED", "HOURLY_VARIABLE"])
    else:
        itype = rng.choices(["SALARIED", "HOURLY_VARIABLE", "RETIREMENT_FIXED"], weights=[70, 20, 10], k=1)[0]
    if itype == "RETIREMENT_FIXED":
        employment = 0
    elif itype == "SELF_EMPLOYED":
        employment = (rng.randint(3, g["min_self_employed_months"] - 2) if kind == "DECLINE_EMPLOYMENT"
                      else rng.randint(g["min_self_employed_months"] + 6, 240))
    elif sub == "SHORT_TENURE":
        employment = rng.randint(1, g["min_employment_months"] - 1)
    else:
        employment = rng.randint(24, 360)

    # Loan structure and collateral.
    max_ltv = max_ltv_for(g, purpose, occupancy)
    price: float | None = None
    appraisal: float | None = None
    down = extras = liens = 0.0
    ltv: float | None = None
    prop_value = 0.0
    if mortgage:
        assert max_ltv is not None
        if sub == "PMI":
            ltv_t = rng.uniform(81.0, max_ltv - 0.5)
        elif kind == "COUNTER" and sub == "LTV":
            ltv_t = rng.uniform(max_ltv + 1.5, min(max_ltv + 6.0, 99.5))
        else:
            ltv_t = rng.uniform(40.0, min(80.0, max_ltv) - 0.5)
        value = 1000.0 * round(min(1_400_000.0, max(110_000.0, math.exp(rng.gauss(math.log(400_000), 0.45)))) / 1000)
        loan = float(r100(value * ltv_t / 100))
        if not g["min_amount"] <= loan <= g["max_amount"]:
            return None
        if purpose == "PURCHASE":
            price = value
            appraisal = float(r100(value * rng.uniform(1.0, 1.06)))
            down = price - loan
        else:
            appraisal = value
            if kind in ("APPROVE", "CONDITIONS") and rng.random() < 0.25:
                liens = float(r100(value * rng.uniform(0.02, 0.08)))
        prop_value = value
        ltv = round(loan / prop_value * 100, 2)
    elif product == "AUTO":
        if sub == "INCOME_UNVERIFIED":
            price = float(r100(rng.uniform(32000, 72000)))
        elif kind == "COUNTER" and sub == "AMOUNT":
            price = float(r100(rng.uniform(112000, 150000)))
        else:
            price = float(r100(rng.uniform(14000, 72000)))
        book = float(r100(price * rng.uniform(0.96, 1.04)))
        base_value = min(price, book)
        if sub == "HIGH_LTV":
            ltv_t = rng.uniform(103.0, 119.0)
        elif kind == "COUNTER" and sub == "LTV":
            ltv_t = rng.uniform(g["max_ltv_pct"] + 3.0, g["max_ltv_pct"] + 12.0)
        elif kind == "COUNTER" and sub == "AMOUNT":
            ltv_t = rng.uniform(88.0, 98.0)
        elif sub == "INCOME_UNVERIFIED":
            ltv_t = rng.uniform(82.0, 98.0)
        else:
            ltv_t = rng.uniform(55.0, 98.0)
        loan = float(r100(base_value * ltv_t / 100))
        if kind == "COUNTER" and sub == "AMOUNT":
            if not g["max_amount"] < loan <= g["max_amount"] / 0.68:
                return None
        elif not g["min_amount"] <= loan <= g["max_amount"]:
            return None
        if sub == "INCOME_UNVERIFIED" and loan <= g["stated_income_max_amount"]:
            return None
        if loan <= price:
            down = price - loan
        else:
            extras = loan - price
        appraisal = book
        prop_value = base_value
        ltv = round(loan / base_value * 100, 2)
    else:
        if kind == "COUNTER" and sub == "AMOUNT":
            loan = 500.0 * round(rng.uniform(56000, 72000) / 500)
        elif sub == "INCOME_UNVERIFIED":
            loan = 500.0 * round(rng.uniform(12000, 40000) / 500)
        else:
            loan = 500.0 * round(rng.uniform(3000, 40000) / 500)

    # Fees and closing costs.
    if mortgage:
        points = rng.choice([0.0, 0.0, 0.0, 0.25, 0.5, 1.0])
        origination = round(loan * rng.choice([0.0, 0.0025, 0.005, 0.01]), 2)
        other_pfc = float(rng.randint(495, 1495))
        third_party = float(rng.randint(1500, 4200))
        closing = round(origination + loan * points / 100 + other_pfc + third_party + loan * rng.uniform(0.004, 0.01), 2)
    elif product == "AUTO":
        points, other_pfc = 0.0, 0.0
        origination = float(rng.choice([0, 199, 399, 599]))
        third_party = float(rng.choice([0, 85, 150]))
        closing = origination + third_party
    else:
        points, other_pfc, third_party, closing = 0.0, 0.0, 0.0, 0.0
        origination = round(loan * rng.choice([0.0, 0.01, 0.03, 0.05, 0.0799]), 2)

    rate = gen_rate(product, score, ltv or 0.0, purpose, occupancy, term, points)
    pi = pay(loan, rate, term)
    tax = ins = pmi = hoa = 0.0
    if mortgage:
        tax = round(prop_value * TAX_PCT / 1200, 2)
        ins = round(prop_value * INSURANCE_PCT / 1200, 2)
        pmi = round(loan * pmi_pct(ltv or 0.0) / 1200, 2)
        hoa = float(rng.randint(40, 450)) if rng.random() < 0.3 else 0.0
    new_payment = round(pi + tax + ins + pmi + hoa, 2)

    # Current housing (primary residence) payment.
    if mortgage and occupancy == "PRIMARY":
        if purpose == "PURCHASE":
            if sub == "PAYMENT_SHOCK":
                current = float(round(new_payment * rng.uniform(0.22, 0.42)))
            elif rng.random() < 0.08:
                current = 0.0
            else:
                current = float(round(new_payment * rng.uniform(0.62, 1.1)))
        else:
            current = float(round(new_payment * rng.uniform(0.9, 1.25)))
    elif mortgage:
        current = float(rng.randint(900, 3200))
    else:
        current = 0.0 if rng.random() < 0.1 else float(rng.randint(700, 2800))
    other_housing = current if (not mortgage or occupancy != "PRIMARY") else 0.0
    fixed_housing = tax + ins + hoa

    # Debts and income (income is derived from a target back-end DTI).
    max_back = g["max_back_dti_pct"] / 100
    max_front = (g["max_front_dti_pct"] or 0) / 100
    stated = float(round(new_payment * rng.uniform(0.05, 0.45))) if mortgage else float(rng.randint(120, 1400))
    if kind == "DECLINE_DTI":
        income = new_payment / rng.uniform(0.12, 0.25)
        afford_pi = rng.uniform(0.0, 0.3) * (pi + pmi)
        debts_used = max_back * income - other_housing - fixed_housing - afford_pi
        if debts_used <= 50:
            return None
        stated = float(round(debts_used))
        bureau: float | None = float(round(stated * rng.uniform(0.98, 1.05)))
    else:
        if sub == "UNDISCLOSED_DEBT":
            bureau = stated + float(round(max(180.0, stated * rng.uniform(0.3, 0.7))))
        else:
            bureau = float(round(stated * rng.uniform(0.98, 1.06)))
        debts_used = max(stated, bureau)
        total = new_payment + debts_used + other_housing
        if kind == "COUNTER" and sub == "DTI":
            income = total / (rng.uniform(g["max_back_dti_pct"] + 4, g["max_back_dti_pct"] + 12) / 100)
            afford = max_back * income - debts_used - other_housing - fixed_housing
            if mortgage:
                afford = min(afford, max_front * income - fixed_housing)
            frac = afford / (pi + pmi)
            if not 0.62 <= frac <= 0.95 or loan * frac < g["min_amount"] * 1.1:
                return None
        else:
            income = total / (rng.uniform(18.0, g["max_back_dti_pct"] - 9) / 100)
            if mortgage:
                income = max(income, new_payment / ((g["max_front_dti_pct"] - 4) / 100))
    income = float(round(income))
    if not 1500 <= income <= 95000:
        return None

    # Assets.
    if mortgage:
        required = g["occupancy_reserves_months"].get(occupancy, g["reserves_months_required"])
        months = rng.uniform(0.2, required - 0.5) if sub == "RESERVES_SHORT" else rng.uniform(required + 1.5, required + 18)
        assets = down + closing + new_payment * months
    elif product == "AUTO":
        assets = down + closing + rng.uniform(800, 25000)
    else:
        assets = rng.uniform(500, 30000)

    # Credit history.
    lates30 = lates90 = 0
    if sub == "MINOR_LATES":
        lates30 = 1
    if kind == "DECLINE_DELINQUENCY":
        if rng.random() < 0.5:
            lates90 = g["max_lates_90d_24m"] + rng.randint(1, 2)
        else:
            lates30 = g["max_lates_30d_12m"] + rng.randint(1, 3)
    bankruptcies: list[dict[str, Any]] = []
    if kind == "DECLINE_BANKRUPTCY" or (kind in ("APPROVE", "CONDITIONS") and rng.random() < 0.07):
        chapter = rng.choice([7, 13])
        wait = g[f"bankruptcy_wait_months_ch{chapter}"]
        months_ago = rng.randint(1, max(1, wait - 3)) if kind == "DECLINE_BANKRUPTCY" else wait + rng.randint(6, 60)
        discharged = received.date() - timedelta(days=int(months_ago * 30.44) + rng.randint(0, 5))
        filed = discharged - timedelta(days=rng.randint(100, 180) if chapter == 7 else rng.randint(1100, 1800))
        bankruptcies.append({"chapter": chapter, "filed_on": filed.isoformat(), "discharged_on": discharged.isoformat()})

    verification = "VERIFIED"
    verified_on: date | None = received.date() - timedelta(days=rng.randint(0, 25))
    if sub == "STALE_VERIFICATION":
        verified_on = received.date() - timedelta(days=rng.randint(130, 220))
    elif (not mortgage and kind in ("APPROVE", "CONDITIONS") and loan <= g["stated_income_max_amount"]
          and rng.random() < 0.25):
        verification, verified_on = "STATED", None

    # Seeded data-quality problems.
    issues: list[str] = []
    if sub in ("UNDISCLOSED_DEBT", "STALE_VERIFICATION"):
        issues.append(sub)
    if kind == "REFER":
        issues.append(sub)
        if sub == "DOWN_PAYMENT_MISMATCH":
            assert price is not None
            delta = float(round(price * rng.uniform(0.03, 0.12)))
            down = down + delta if (rng.random() < 0.5 or down < delta) else down - delta
        elif sub == "APPRAISAL_VARIANCE":
            assert price is not None
            appraisal = float(r100(price * rng.uniform(1.32, 1.65)))
        elif sub == "BANKRUPTCY_DATES_INCONSISTENT":
            chapter = rng.choice([7, 13])
            variant = rng.choice(["NO_DISCHARGE", "FUTURE", "BEFORE_FILING"])
            if variant == "NO_DISCHARGE":
                filed, discharged_opt = received.date() - timedelta(days=rng.randint(200, 2500)), None
            elif variant == "FUTURE":
                discharged_opt = anchor.date() + timedelta(days=rng.randint(20, 300))
                filed = discharged_opt - timedelta(days=rng.randint(100, 180))
            else:
                discharged_opt = received.date() - timedelta(days=rng.randint(1500, 3000))
                filed = discharged_opt + timedelta(days=rng.randint(30, 400))
            bankruptcies = [{"chapter": chapter, "filed_on": filed.isoformat(),
                             "discharged_on": discharged_opt.isoformat() if discharged_opt else None}]
        elif sub == "TERM_NOT_ALLOWED":
            term = rng.choice(BAD_TERMS[product])
        elif sub == "INCOME_UNVERIFIED":
            verification, verified_on = "STATED", None
        elif sub == "NO_CREDIT_SCORE":
            score, bureau = None, None

    true = TRUE_DECISION.get(kind, "DECLINE")
    return {
        "application_id": "",
        "applicant_ref": "",
        "_received": received,
        "product": product,
        "loan_purpose": purpose,
        "occupancy": occupancy,
        "requested_amount": str(dec(loan)),
        "term_months": term,
        "purchase_price": str(dec(price)) if price is not None else None,
        "collateral_value": str(dec(appraisal)) if appraisal is not None else None,
        "down_payment": str(dec(down)),
        "financed_extras": str(dec(extras)),
        "subordinate_liens": str(dec(liens)),
        "income": {"gross_monthly": str(dec(income)), "type": itype, "verification": verification,
                   "verified_on": verified_on.isoformat() if verified_on else None},
        "current_housing_payment": str(dec(current)),
        "monthly_debts_stated": str(dec(stated)),
        "monthly_debts_bureau": str(dec(bureau)) if bureau is not None else None,
        "credit_score": score,
        "lates_30d_12m": lates30,
        "lates_90d_24m": lates90,
        "bankruptcies": bankruptcies,
        "employment_months": employment,
        "liquid_assets": str(dec(assets)),
        "estimated_closing_costs": str(dec(closing)),
        "monthly_hoa": str(dec(hoa)),
        "fees": {"origination_fee": str(dec(origination)), "discount_points_pct": str(dec(points, "0.001")),
                 "other_prepaid_finance_charges": str(dec(other_pfc)),
                 "third_party_non_finance_charges": str(dec(third_party))},
        "synthetic_scenario": f"{kind}:{sub}" if sub else kind,
        "synthetic_true_decision": true,
        "synthetic_data_issues": issues,
    }


def assign_status(rng: random.Random, app: dict[str, Any], anchor: datetime) -> None:
    received: datetime = app["_received"]
    age = (anchor - received).total_seconds() / 86400
    true = app["synthetic_true_decision"]
    app["_decided"] = None
    if true == "REFER":
        if rng.random() < 0.15 and age > 2:
            app["status"], app["_changed"] = "WITHDRAWN", received + timedelta(days=rng.uniform(1, age - 0.5))
        else:
            app["status"], app["_changed"] = "PENDING", received
        return
    if age < 5:
        app["status"], app["_changed"] = "PENDING", received
        return
    decided = received + timedelta(days=rng.uniform(0.5, min(age - 0.2, 12)))
    app["_decided"] = decided
    left = (anchor - decided).total_seconds() / 86400
    u = rng.random()
    if true != "DECLINE" and age > 25 and left > 8 and u < 0.55:
        app["status"], app["_changed"] = "FUNDED", decided + timedelta(days=rng.uniform(7, min(30, left - 0.5)))
    elif true != "DECLINE" and left > 2 and u < 0.7:
        app["status"], app["_changed"] = "WITHDRAWN", decided + timedelta(days=rng.uniform(1, left - 0.5))
    else:
        app["status"], app["_changed"] = "DECISIONED", decided


def new_ref(rng: random.Random, used: set[str]) -> str:
    while True:
        ref = "CUST-" + "".join(rng.choice(REF_ALPHABET) for _ in range(8))
        if ref not in used:
            used.add(ref)
            return ref


def make_duplicate(rng: random.Random, src: dict[str, Any], anchor: datetime) -> dict[str, Any]:
    clone = json.loads(json.dumps({k: v for k, v in src.items() if not k.startswith("_")}))
    received = src["_received"] + timedelta(days=rng.uniform(1, 20))
    if received > anchor - timedelta(hours=1):
        received = anchor - timedelta(hours=rng.uniform(1, 20))
    clone["_received"] = received.replace(microsecond=0)
    g = PRODUCTS[src["product"]]
    amount = float(r100(float(src["requested_amount"]) * rng.uniform(0.95, 1.05)))
    amount = min(max(amount, g["min_amount"]), g["max_amount"])
    clone["requested_amount"] = str(dec(amount))
    if src["purchase_price"] is not None:
        price = float(src["purchase_price"])
        clone["down_payment"] = str(dec(max(0.0, price - amount)))
        clone["financed_extras"] = str(dec(max(0.0, amount - price)))
    clone.update({"status": "PENDING", "_changed": clone["_received"], "_decided": None,
                  "synthetic_scenario": "REFER:DUPLICATE_APPLICATION", "synthetic_true_decision": "REFER",
                  "synthetic_data_issues": ["DUPLICATE_APPLICATION"]})
    return clone


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    n_dup = max(1, round(count * 0.024)) if count >= 20 else 0
    refs: set[str] = set()
    apps: list[dict[str, Any]] = []
    for _ in range(count - n_dup):
        product = rng.choices([p for p, _ in PRODUCT_WEIGHTS], weights=[w for _, w in PRODUCT_WEIGHTS], k=1)[0]
        kind = rng.choices([k for k, _ in KINDS], weights=[w for _, w in KINDS], k=1)[0]
        age_days = rng.uniform(0.2, 28) if kind == "REFER" else rng.uniform(0.2, 90)
        received = (anchor - timedelta(days=age_days)).replace(microsecond=0)
        app = None
        for _attempt in range(500):
            app = make_application(rng, product, kind, received, anchor)
            if app is not None:
                break
        if app is None:
            raise RuntimeError(f"could not build a {kind} {product} application")
        app["applicant_ref"] = new_ref(rng, refs)
        assign_status(rng, app, anchor)
        apps.append(app)
    pool = [a for a in apps if a["synthetic_true_decision"] in ("APPROVE", "APPROVE_WITH_CONDITIONS")
            and not a["synthetic_data_issues"] and 3 <= (anchor - a["_received"]).days <= 45]
    for src in rng.sample(pool, min(n_dup, len(pool))):
        if src["status"] == "WITHDRAWN":
            src["status"] = "DECISIONED" if src["_decided"] else "PENDING"
            src["_changed"] = src["_decided"] or src["_received"]
        apps.append(make_duplicate(rng, src, anchor))
    apps.sort(key=lambda a: a["_received"])
    out = []
    for i, a in enumerate(apps):
        a["application_id"] = f"APP-{i + 1:06d}"
        record = {"application_id": a["application_id"], "applicant_ref": a["applicant_ref"],
                  "received_at": iso_utc(a["_received"]), "status": a["status"],
                  "status_changed_at": iso_utc(a["_changed"]),
                  "decisioned_at": iso_utc(a["_decided"]) if a["_decided"] else None}
        record.update({k: v for k, v in a.items() if not k.startswith("_") and k not in record})
        out.append(record)
    products = [dict(PRODUCTS[p]) for p, _ in PRODUCT_WEIGHTS]
    for p in products:
        for key in ("min_amount", "max_amount", "stated_income_max_amount"):
            if p[key] is not None:
                p[key] = str(dec(p[key]))
    rate_sheet = {
        "effective_date": (anchor.date() - timedelta(days=3)).isoformat(),
        "illustrative": True,
        "points_to_rate_factor": "0.250",
        "mortgage_rate_rounding": "0.125",
        "score_bands": [{"band": b, "min_score": lo, "max_score": hi} for b, lo, hi in SCORE_BANDS],
        "base_rates_pct": {p: {SCORE_BANDS[i][0]: f"{r:.3f}" for i, r in enumerate(rates)} for p, rates in BASE_RATES.items()},
        "mortgage_ltv_bands": [{"band": b, "max_ltv_pct": f"{mx:.2f}"} for b, mx in LTV_BANDS],
        "mortgage_llpa_points": {b: [f"{v:.3f}" for v in row] for b, row in LLPA.items()},
        "adjustments": {k: f"{v:.3f}" for k, v in ADJUSTMENTS.items()},
    }
    assumptions = {
        "property_tax_rate_annual_pct": f"{TAX_PCT:.3f}",
        "hazard_insurance_rate_annual_pct": f"{INSURANCE_PCT:.3f}",
        "pmi_threshold_ltv_pct": "80.00",
        "pmi_annual_pct_by_ltv": [{"max_ltv_pct": f"{mx:.2f}", "annual_pct": f"{pct:.3f}"} for mx, pct in PMI_BANDS],
        "note": "Illustrative national-average style assumptions; replace with escrow analysis and MI quotes.",
    }
    return {"products": products, "rate_sheet": rate_sheet, "assumptions": assumptions, "applications": out}


def validate(body: dict[str, Any]) -> None:
    ids: set[str] = set()
    products = {p["product"] for p in body["products"]}
    for a in body["applications"]:
        if a["application_id"] in ids:
            raise AssertionError(f"duplicate application id {a['application_id']}")
        ids.add(a["application_id"])
        if a["product"] not in products:
            raise AssertionError(f"{a['application_id']}: unknown product")
        if Decimal(a["requested_amount"]) <= 0 or Decimal(a["income"]["gross_monthly"]) <= 0:
            raise AssertionError(f"{a['application_id']}: non-positive amount or income")
        if a["status"] in ("DECISIONED", "FUNDED") and not a["decisioned_at"]:
            raise AssertionError(f"{a['application_id']}: decisioned status without decisioned_at")
        if a["decisioned_at"] and a["decisioned_at"] < a["received_at"]:
            raise AssertionError(f"{a['application_id']}: decided before received")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "loan_applications", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["applications"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "currency": "USD",
                         "notes": ("Fictional lender, programs and applicants. Guidelines, rate sheet and tax, insurance "
                                   "and PMI rates are illustrative. No protected attributes are included.")},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    by_true: dict[str, int] = {}
    by_product: dict[str, int] = {}
    by_status: dict[str, int] = {}
    issues: dict[str, int] = {}
    for a in payload["applications"]:
        by_true[a["synthetic_true_decision"]] = by_true.get(a["synthetic_true_decision"], 0) + 1
        by_product[a["product"]] = by_product.get(a["product"], 0) + 1
        by_status[a["status"]] = by_status.get(a["status"], 0) + 1
        for code in a["synthetic_data_issues"]:
            issues[code] = issues.get(code, 0) + 1
    return [f"products: {dict(sorted(by_product.items()))}", f"status: {dict(sorted(by_status.items()))}",
            f"true decisions: {dict(sorted(by_true.items()))}", f"seeded data issues: {dict(sorted(issues.items()))}"]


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
