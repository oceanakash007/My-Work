#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``pc_claims.json`` for the P&C Insurance Claims Triage service: first
notice of loss (FNOL) for personal auto and homeowners (HO-3) business written
by a fictional carrier, Harborline Mutual Insurance Company.

Sections
--------
* ``policies``: personal auto policies (BI/PD liability, collision,
  comprehensive, uninsured motorist BI and PD, medical payments) and HO-3
  homeowners policies (Coverage A to F, all-other-perils deductible, a
  percentage wind/hail deductible in wind-exposed states, an 80 %
  insurance-to-value clause with the dwelling replacement cost, and the flood
  and earth-movement exclusions). Each has an inception and expiry date, an
  optional cancellation, the annual premium and prior claims in the last 36
  months.
* ``adjusters``: 31 field and desk adjusters with skills (AUTO_PD, AUTO_BI,
  PROPERTY, CAT, SIU), licensed states, maximum and open caseload and
  settlement authority. No AUTO_BI adjuster is licensed in New Mexico, so
  injury auto claims there have no eligible adjuster.
* ``cat_events``: five internal catastrophe event codes (hail, hurricane,
  severe convective storm, wildfire, winter freeze) with states and dates.
* ``fair_claims_rules``: per-state acknowledgement and decision day counts
  (illustrative defaults, see the README).
* ``claims``: 500 FNOL records: loss date, report time, loss type and
  description category, loss state and city, police report, injuries, the
  initial estimate broken down by component (vehicle, third-party property,
  dwelling, other structures, contents, additional living expense), vehicle
  or dwelling details, photo count, third-party involvement and fault
  percentage, the CAT code cited, the FNOL contact phone and address, and
  the current status (about a quarter were already routed).

Seeded ground truth (fields prefixed ``synthetic_``, never read by the app)
---------------------------------------------------------------------------
* ``synthetic_fraud`` / ``synthetic_fraud_patterns``: about 13 % of claims
  carry one to three fraud patterns: EARLY_LOSS (loss days after inception),
  LATE_REPORT, PRIOR_CLAIMS, NEAR_LIMIT (claimed amount just under a policy
  limit), THEFT_NO_POLICE, INCONSISTENT_DATES (police report dated before the
  loss, or the claim reported before the loss date), WEATHER_MISMATCH (a CAT
  code for an event in another state or period) and SHARED_CONTACT (three
  rings of staged auto claims on different policies sharing a phone number or
  an address). Clean claims carry realistic noise: some late reports, early
  losses, prior claims and missing photos.
* ``synthetic_true_severity`` / ``synthetic_true_severity_band``: the
  ultimate gross loss (repair supplements, injury development, total losses
  capped at actual cash value) before deductibles and limits.
* ``synthetic_coverage_issue``: NOT_IN_FORCE (lapsed, expired or cancelled
  before the loss), EXCLUDED_PERIL (surface-water flood on HO-3),
  NOT_PURCHASED (physical damage claimed on a liability-only auto policy) and
  POLICY_NOT_FOUND (three FNOLs citing an unknown policy number).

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
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "pc_claims.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 26_2026
SCHEMA_VERSION = "1.0.0"
INSURER = "Harborline Mutual Insurance Company"

# state: cities, area codes, sampling weight, homeowners wind/hail deductible % (None = all-perils deductible applies)
STATES = {
    "TX": (["Austin", "Houston", "Dallas", "San Antonio", "Lubbock"], ["512", "713", "214", "210", "806"], 18, "2.0"),
    "FL": (["Tampa", "Orlando", "Jacksonville", "Fort Myers", "Pensacola"], ["813", "407", "904", "239", "850"], 14, "2.0"),
    "CA": (["Sacramento", "Fresno", "San Diego", "Santa Rosa", "Riverside"], ["916", "559", "619", "707", "951"], 12, None),
    "GA": (["Atlanta", "Savannah", "Macon", "Augusta"], ["404", "912", "478", "706"], 8, "1.0"),
    "NC": (["Raleigh", "Wilmington", "Charlotte", "Greensboro"], ["919", "910", "704", "336"], 8, "1.0"),
    "OH": (["Columbus", "Dayton", "Toledo", "Akron"], ["614", "937", "419", "330"], 8, None),
    "IL": (["Springfield", "Peoria", "Naperville", "Rockford"], ["217", "309", "630", "815"], 9, None),
    "AZ": (["Phoenix", "Tucson", "Flagstaff", "Mesa"], ["602", "520", "928", "480"], 7, None),
    "CO": (["Denver", "Colorado Springs", "Fort Collins", "Pueblo"], ["303", "719", "970", "720"], 9, "1.0"),
    "NM": (["Albuquerque", "Santa Fe", "Las Cruces"], ["505", "575"], 5, None),
}
STREETS = ["Maple Ridge", "Juniper Hollow", "Cedar Bluff", "Willow Bend", "Quail Run", "Aspen Grove", "Harbor View",
           "Sycamore", "Prairie Wind", "Copper Canyon", "Magnolia", "Oak Meadow", "Falcon Crest", "Riverstone",
           "Lantern Hill", "Bramble", "Saddle Creek", "Pebble Brook", "Timber Trail", "Sunflower"]
SUFFIXES = ["Dr", "Ln", "Ct", "Way", "Ave", "Rd", "Pl", "Trl"]
FIRST = ["Avery", "Jordan", "Priya", "Mateo", "Hannah", "Wei", "Fatima", "Lucas", "Sofia", "Kwame", "Elena", "Noah",
         "Aisha", "Daniel", "Mei", "Omar", "Grace", "Ravi", "Chloe", "Diego", "Nora", "Samuel", "Leila", "Ethan"]
LAST = ["Nguyen", "Patel", "Garcia", "Okafor", "Schmidt", "Kim", "Rossi", "Haddad", "Johnson", "Silva", "Tanaka",
        "Mensah", "Novak", "Cohen", "Martinez", "Andersson", "Chen", "Dubois", "Kowalski", "Reyes"]
THIRD_PARTY_CARRIERS = ["Carrier Alpha Casualty", "Carrier Beta Mutual", "Carrier Gamma Indemnity",
                        "Carrier Delta Auto", "Carrier Epsilon General"]
BODY_TYPES = {"COMPACT": 22000, "SEDAN": 28000, "SUV": 38000, "PICKUP": 42000, "MINIVAN": 34000}

AUTO_TYPES = {  # loss type: (weight, [description categories])
    "COLLISION": (38, ["REAR_ENDED", "REAR_END_INSURED_FAULT", "INTERSECTION", "SINGLE_VEHICLE", "PARKING_LOT",
                       "LANE_CHANGE"]),
    "COMP_THEFT": (7, ["VEHICLE_STOLEN", "VEHICLE_STOLEN_RECOVERED"]),
    "COMP_GLASS": (12, ["WINDSHIELD_CHIP", "WINDSHIELD_REPLACE"]),
    "COMP_WEATHER": (11, ["HAIL_DAMAGE", "FALLEN_TREE", "FLOOD_DAMAGE"]),
    "COMP_ANIMAL": (7, ["DEER_STRIKE"]),
    "LIABILITY": (17, ["INSURED_REAR_ENDED_OTHER", "INSURED_RAN_LIGHT"]),
    "UNINSURED_MOTORIST": (8, ["HIT_BY_UNINSURED", "HIT_AND_RUN"]),
}
HOME_TYPES = {
    "FIRE": (12, ["KITCHEN_FIRE", "ELECTRICAL_FIRE", "WILDFIRE"]),
    "WIND_HAIL": (30, ["ROOF_HAIL", "ROOF_WIND", "TREE_ON_HOUSE"]),
    "WATER_DAMAGE": (30, ["PIPE_BURST", "APPLIANCE_LEAK", "ROOF_LEAK_STORM"]),
    "THEFT": (14, ["BURGLARY"]),
    "LIABILITY": (8, ["SLIP_AND_FALL", "DOG_BITE"]),
}
# Mean development of the initial estimate to the ultimate loss (supplements, hidden damage); illustrative.
DEV = {"COLLISION": 1.15, "COMP_THEFT": 1.0, "COMP_GLASS": 1.0, "COMP_WEATHER": 1.10, "COMP_ANIMAL": 1.12,
       "LIABILITY": 1.20, "UNINSURED_MOTORIST": 1.15, "FIRE": 1.25, "WIND_HAIL": 1.15, "WATER_DAMAGE": 1.20,
       "THEFT": 1.05, "FLOOD": 1.20}
INJURY_MEAN = {"MINOR": 6000, "MODERATE": 25000, "SEVERE": 100000}
TOTAL_LOSS_THRESHOLD = 0.75

FRAUD_PATTERNS = ["EARLY_LOSS", "LATE_REPORT", "PRIOR_CLAIMS", "NEAR_LIMIT", "THEFT_NO_POLICE", "INCONSISTENT_DATES",
                  "WEATHER_MISMATCH"]
PATTERN_WEIGHTS = [16, 16, 14, 12, 12, 10, 10]
PATTERN_TYPES = {
    "THEFT_NO_POLICE": {("AUTO", "COMP_THEFT"), ("HOME", "THEFT")},
    "NEAR_LIMIT": {("AUTO", "LIABILITY"), ("HOME", "THEFT"), ("HOME", "FIRE")},
    "WEATHER_MISMATCH": {("AUTO", "COMP_WEATHER"), ("HOME", "WIND_HAIL")},
    "INCONSISTENT_DATES": {("AUTO", "COLLISION"), ("AUTO", "COMP_THEFT"), ("AUTO", "LIABILITY"),
                           ("AUTO", "UNINSURED_MOTORIST"), ("HOME", "THEFT"), ("HOME", "FIRE")},
}
ALL_TYPES = {("AUTO", t) for t in AUTO_TYPES} | {("HOME", t) for t in HOME_TYPES}
WEATHER_PERILS = {("AUTO", "COMP_WEATHER"): {"HAIL", "HURRICANE", "SEVERE_CONVECTIVE"},
                  ("HOME", "WIND_HAIL"): {"HAIL", "HURRICANE", "SEVERE_CONVECTIVE"},
                  ("HOME", "FIRE"): {"WILDFIRE"}, ("HOME", "WATER_DAMAGE"): {"WINTER_FREEZE", "HURRICANE"},
                  ("HOME", "FLOOD"): {"HURRICANE"}}
ADJUSTER_PROFILES = [  # skills, count, caseload range, settlement authority
    (["AUTO_PD"], 6, (110, 150), 25000), (["AUTO_PD", "AUTO_BI"], 5, (80, 110), 100000),
    (["AUTO_BI"], 2, (70, 90), 150000), (["PROPERTY"], 6, (90, 130), 75000),
    (["PROPERTY", "CAT"], 3, (120, 160), 150000), (["AUTO_PD", "CAT"], 2, (120, 160), 50000),
    (["SIU"], 4, (35, 50), 50000), (["SIU", "AUTO_BI"], 1, (35, 45), 100000),
    (["PROPERTY", "AUTO_PD"], 2, (90, 120), 50000),
]
CORE_SKILLS = ["AUTO_PD", "AUTO_BI", "PROPERTY", "SIU"]
NO_BI_STATE = "NM"


def money_s(value: float | Decimal) -> str:
    return str(dec(value))


def lognorm(rng: random.Random, median: float, sigma: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, median * math.exp(rng.gauss(0, sigma))))


def band(amount: float) -> str:
    if amount < 5000:
        return "LOW"
    if amount < 25000:
        return "MODERATE"
    if amount < 100000:
        return "HIGH"
    return "SEVERE"


class Ctx:
    """Mutable allocators for unique phone numbers, addresses and ids."""

    def __init__(self, rng: random.Random, anchor: datetime) -> None:
        self.rng = rng
        self.anchor = anchor
        self.today = anchor.date()
        self.phones: dict[str, list[str]] = {}
        for st, (_, areas, _, _) in sorted(STATES.items()):
            pool = [f"({a}) 555-01{n:02d}" for a in areas for n in range(100)]
            rng.shuffle(pool)
            self.phones[st] = pool
        self.addresses: set[str] = set()
        self.policy_seq = 0
        self.police_seq = 0
        self.policies: list[dict[str, Any]] = []

    def phone(self, st: str) -> str:
        return self.phones[st].pop()

    def address(self, st: str) -> tuple[str, str]:
        city = self.rng.choice(STATES[st][0])
        while True:
            addr = (f"{self.rng.randint(100, 9899)} {self.rng.choice(STREETS)} {self.rng.choice(SUFFIXES)}, "
                    f"{city}, {st}")
            if addr not in self.addresses:
                self.addresses.add(addr)
                return addr, city

    def police_number(self, st: str) -> str:
        self.police_seq += 1
        return f"PD-{st}-26-{self.police_seq:05d}"


def build_policy(ctx: Ctx, line: str, st: str, loss: date, required: set[str], liability_only: bool,
                 early: bool, issue: str | None) -> dict[str, Any]:
    rng = ctx.rng
    ctx.policy_seq += 1
    term = 365 if line == "HOME" or rng.random() < 0.55 else 182
    if early:
        age = rng.randint(1, 20)
    elif rng.random() < 0.03:
        age = rng.randint(5, 29)  # legitimate loss on a new policy
    else:
        age = rng.randint(31, term - 2)
    inception = loss - timedelta(days=age)
    expiry = inception + timedelta(days=term)
    cancellation, reason = None, None
    if issue == "NOT_IN_FORCE":
        if rng.random() < 0.5:
            cancellation = loss - timedelta(days=rng.randint(3, 40))
            inception = min(inception, cancellation - timedelta(days=rng.randint(20, 120)))
            expiry = inception + timedelta(days=term)
            reason = "NON_PAYMENT"
        else:
            expiry = loss - timedelta(days=rng.randint(1, 25))
            inception = expiry - timedelta(days=term)
    addr, city = ctx.address(st)
    coverages: list[dict[str, Any]] = []
    policy: dict[str, Any] = {
        "policy_number": f"{'PA' if line == 'AUTO' else 'HO'}-{st}-{100000 + ctx.policy_seq}",
        "line": line,
        "form": "PERSONAL_AUTO" if line == "AUTO" else "HO-3",
        "insured_name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
        "phone": ctx.phone(st),
        "address": addr,
        "city": city,
        "state": st,
        "inception_date": inception.isoformat(),
        "expiry_date": expiry.isoformat(),
        "cancellation_date": cancellation.isoformat() if cancellation else None,
        "cancellation_reason": reason,
        "status": ("CANCELLED" if cancellation and cancellation <= ctx.today else
                   "EXPIRED" if expiry <= ctx.today else "IN_FORCE"),
        "annual_premium": "0.00",
        "coverages": coverages,
        "wind_hail_deductible_pct": None,
        "dwelling_replacement_cost": None,
        "coinsurance_pct": None,
        "exclusions": [],
        "prior_claims_36m": rng.choices([0, 1, 2, 3], weights=[70, 20, 8, 2], k=1)[0],
        "prior_paid_36m": "0.00",
        "vehicle": None,
        "dwelling": None,
    }
    if line == "AUTO":
        bi = rng.choice([(30000, 60000), (50000, 100000), (100000, 300000), (250000, 500000)])
        coverages.append({"code": "BI", "limit": money_s(bi[0]), "per_accident_limit": money_s(bi[1]),
                          "deductible": "0.00"})
        coverages.append({"code": "PD", "limit": money_s(rng.choice([25000, 50000, 100000])),
                          "per_accident_limit": None, "deductible": "0.00"})
        if not liability_only:
            coverages.append({"code": "COLL", "limit": None, "per_accident_limit": None,
                              "deductible": money_s(rng.choice([250, 500, 500, 1000]))})
            coverages.append({"code": "COMP", "limit": None, "per_accident_limit": None,
                              "deductible": money_s(rng.choice([250, 500, 1000]))})
        has_um = "UM" in required or rng.random() < 0.8
        if has_um:
            coverages.append({"code": "UM", "limit": money_s(bi[0]), "per_accident_limit": money_s(bi[1]),
                              "deductible": "0.00"})
        if "UMPD" in required or (has_um and rng.random() < 0.4):
            coverages.append({"code": "UMPD", "limit": "25000.00", "per_accident_limit": None, "deductible": "250.00"})
        if "MEDPAY" in required or rng.random() < 0.65:
            coverages.append({"code": "MEDPAY", "limit": money_s(rng.choice([5000, 10000])),
                              "per_accident_limit": None, "deductible": "0.00"})
        body = rng.choice(sorted(BODY_TYPES))
        policy["vehicle"] = {"model_year": rng.randint(2009, 2026), "body_type": body,
                             "vin_last6": f"{rng.randint(0, 999999):06d}"}
        policy["annual_premium"] = money_s(rng.uniform(700, 1500) * (1.6 if not liability_only else 1.0))
    else:
        rc = rng.uniform(180000, 520000) * (1.45 if st == "CA" else 1.0)
        itv = rng.uniform(0.62, 0.79) if rng.random() < 0.2 else rng.uniform(0.85, 1.05)
        cov_a = round(rc * itv / 1000) * 1000
        aop = rng.choice([1000, 1000, 2500])
        for code, lim in (("COV_A", cov_a), ("COV_B", cov_a * 0.1), ("COV_C", cov_a * 0.5), ("COV_D", cov_a * 0.2)):
            coverages.append({"code": code, "limit": money_s(lim), "per_accident_limit": None,
                              "deductible": money_s(aop if code in ("COV_A", "COV_B", "COV_C") else 0)})
        coverages.append({"code": "COV_E", "limit": money_s(rng.choice([100000, 300000, 300000, 500000])),
                          "per_accident_limit": None, "deductible": "0.00"})
        coverages.append({"code": "COV_F", "limit": "5000.00", "per_accident_limit": None, "deductible": "0.00"})
        policy["wind_hail_deductible_pct"] = STATES[st][3]
        policy["dwelling_replacement_cost"] = money_s(round(rc / 1000) * 1000)
        policy["coinsurance_pct"] = 80
        policy["exclusions"] = ["FLOOD", "EARTH_MOVEMENT"]
        policy["dwelling"] = {"year_built": rng.randint(1955, 2024), "construction": rng.choice(["FRAME", "MASONRY"]),
                              "roof_age_years": rng.randint(1, 24)}
        rate = {"FL": 0.011, "TX": 0.009, "CA": 0.0045}.get(st, 0.006)
        policy["annual_premium"] = money_s(cov_a * rate * rng.uniform(0.85, 1.15))
    if policy["prior_claims_36m"]:
        policy["prior_paid_36m"] = money_s(policy["prior_claims_36m"] * rng.uniform(1500, 9000))
    ctx.policies.append(policy)
    return policy


def cov(policy: dict[str, Any], code: str) -> dict[str, Any] | None:
    return next((c for c in policy["coverages"] if c["code"] == code), None)


def make_estimates(rng: random.Random, line: str, lt: str, cat_desc: str, policy: dict[str, Any] | None,
                   patterns: list[str], ring: bool, force_injury: bool) -> dict[str, Any]:
    """Initial estimate breakdown, injuries, vehicle/property details and the true ultimate severity."""
    br: dict[str, float] = {}
    true = 0.0
    injured, severity = 0, "NONE"
    vehicle, prop = None, None
    total_loss = False

    def noise() -> float:
        return math.exp(rng.gauss(0, 0.18) - 0.0162)  # mean-one lognormal

    if line == "AUTO":
        pv = policy["vehicle"] if policy else {"model_year": rng.randint(2010, 2025),
                                                "body_type": rng.choice(sorted(BODY_TYPES))}
        age = max(0, 2026 - pv["model_year"])
        acv = max(2500.0, BODY_TYPES[pv["body_type"]] * 0.86 ** age * rng.uniform(0.9, 1.1))
        vehicle = {"model_year": pv["model_year"], "body_type": pv["body_type"], "acv": money_s(acv),
                   "drivable": True, "airbags_deployed": False}
        v = 0.0
        if lt == "COLLISION":
            v = lognorm(rng, 4200, 0.75, 600, acv * 1.1)
        elif lt == "COMP_THEFT":
            v = acv if cat_desc == "VEHICLE_STOLEN" else acv * rng.uniform(0.15, 0.5)
        elif lt == "COMP_GLASS":
            v = rng.uniform(150, 450) if cat_desc == "WINDSHIELD_CHIP" else rng.uniform(450, 1400)
        elif lt == "COMP_WEATHER":
            v = acv if cat_desc == "FLOOD_DAMAGE" else lognorm(rng, 4200, 0.5, 1200, acv)
        elif lt == "COMP_ANIMAL":
            v = lognorm(rng, 4200, 0.4, 1500, acv)
        elif lt == "UNINSURED_MOTORIST":
            v = lognorm(rng, 4800, 0.6, 1200, acv)
        if lt == "LIABILITY":
            tp = lognorm(rng, 5000, 0.7, 900, 30000)
            if "NEAR_LIMIT" in patterns and policy:
                tp = float(cov(policy, "PD")["limit"]) * rng.uniform(0.91, 0.99)
            br["THIRD_PARTY_PROPERTY"] = tp
            true += tp * DEV[lt] * noise()
        else:
            br["VEHICLE"] = v
            if v >= TOTAL_LOSS_THRESHOLD * acv:
                total_loss = True
                true += acv
            else:
                true += min(acv, v * DEV[lt] * noise())
        if lt in ("COLLISION", "LIABILITY", "UNINSURED_MOTORIST"):
            p = {"COLLISION": 0.25, "LIABILITY": 0.4, "UNINSURED_MOTORIST": 0.55}[lt]
            if ring or force_injury or (rng.random() < p and "NEAR_LIMIT" not in patterns):
                injured = rng.choice([1, 1, 2, 3]) if ring else rng.choice([1, 1, 1, 2])
                severity = "MINOR" if ring else rng.choices(["MINOR", "MODERATE", "SEVERE"], weights=[70, 25, 5], k=1)[0]
        if lt == "COLLISION" and (total_loss or injured) and rng.random() < 0.6:
            vehicle["airbags_deployed"] = True
        vehicle["drivable"] = not (total_loss or lt == "COMP_THEFT" or (v > 6000 and rng.random() < 0.5))
    else:
        rc = float(policy["dwelling_replacement_cost"]) if policy else 300000.0
        cov_a = float(cov(policy, "COV_A")["limit"]) if policy else 250000.0
        if lt == "FIRE":
            if "NEAR_LIMIT" in patterns:
                d = cov_a * rng.uniform(0.92, 0.99)
            elif cat_desc == "WILDFIRE" and rng.random() < 0.4:
                d = rc * rng.uniform(0.85, 1.0)
            elif cat_desc == "KITCHEN_FIRE":
                d = lognorm(rng, 18000, 0.6, 4000, 90000)
            else:
                d = lognorm(rng, 45000, 0.7, 8000, rc)
            br["DWELLING"] = d
            br["CONTENTS"] = d * rng.uniform(0.25, 0.55)
            if d > 15000:
                br["ALE"] = min(cov_a * 0.2 * 0.85, d * rng.uniform(0.05, 0.15))
        elif lt == "WIND_HAIL":
            br["DWELLING"] = lognorm(rng, 11000, 0.5, 3500, 45000)
            if rng.random() < 0.35:
                br["OTHER_STRUCTURES"] = rng.uniform(600, 5000)
        elif lt == "WATER_DAMAGE":
            br["DWELLING"] = lognorm(rng, 9000, 0.6, 2500, 45000)
            if rng.random() < 0.6:
                br["CONTENTS"] = rng.uniform(500, 9000)
            if br["DWELLING"] > 15000 and rng.random() < 0.6:
                br["ALE"] = rng.uniform(1500, 5000)
        elif lt == "THEFT":
            c = lognorm(rng, 4200, 0.7, 800, 18000)
            if "NEAR_LIMIT" in patterns:
                c = float(cov(policy, "COV_C")["limit"]) * rng.uniform(0.91, 0.99)
            br["CONTENTS"] = c
        elif lt == "FLOOD":
            br["DWELLING"] = lognorm(rng, 30000, 0.5, 8000, 90000)
            br["CONTENTS"] = rng.uniform(3000, 25000)
        elif lt == "LIABILITY":
            injured = 1
            severity = rng.choices(["MINOR", "MODERATE"], weights=[70, 30], k=1)[0]
        for k, amt in br.items():
            if k == "DWELLING":
                true += min(rc * 1.05, amt * DEV[lt] * noise())
            elif k == "ALE":
                true += amt * noise()
            else:
                true += amt * DEV[lt] * noise()
        prop = {"dwelling_type": "SINGLE_FAMILY" if rng.random() < 0.8 else "TOWNHOUSE",
                "roof_age_years": policy["dwelling"]["roof_age_years"] if policy else rng.randint(1, 24),
                "rooms_affected": 0 if lt in ("LIABILITY", "THEFT") else rng.randint(1, 6),
                "habitable": not ("ALE" in br)}
    for _ in range(injured):
        true += INJURY_MEAN[severity] * math.exp(rng.gauss(0, 0.4) - 0.08)
    breakdown = {k: money_s(v) for k, v in br.items()}
    total = sum((Decimal(v) for v in breakdown.values()), Decimal("0"))
    return {"breakdown": breakdown, "estimate": money_s(total), "injured": injured, "severity": severity,
            "vehicle": vehicle, "property": prop, "true": true, "total_loss": total_loss}


def pick_patterns(rng: random.Random) -> tuple[list[str], set[tuple[str, str]]]:
    while True:
        n = 2 if rng.random() < 0.8 else 3
        chosen: list[str] = []
        while len(chosen) < n:
            p = rng.choices(FRAUD_PATTERNS, weights=PATTERN_WEIGHTS, k=1)[0]
            if p not in chosen:
                chosen.append(p)
        if "THEFT_NO_POLICE" in chosen and "INCONSISTENT_DATES" in chosen:
            continue
        allowed = set(ALL_TYPES)
        for p in chosen:
            allowed &= PATTERN_TYPES.get(p, ALL_TYPES)
        if allowed:
            return chosen, allowed


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    ctx = Ctx(rng, anchor)
    today = anchor.date()
    cat_events = [
        {"cat_code": "CAT-26-01", "name": "Central Texas and Front Range hail outbreak", "peril": "HAIL",
         "states": ["TX", "CO"], "start": today - timedelta(days=96), "days": 3},
        {"cat_code": "CAT-26-02", "name": "Hurricane landfall, Gulf and South Atlantic coast", "peril": "HURRICANE",
         "states": ["FL", "GA", "NC"], "start": today - timedelta(days=41), "days": 4},
        {"cat_code": "CAT-26-03", "name": "Midwest derecho and severe convective storms", "peril": "SEVERE_CONVECTIVE",
         "states": ["IL", "OH"], "start": today - timedelta(days=13), "days": 2},
        {"cat_code": "CAT-26-04", "name": "Southwest wildfire complex", "peril": "WILDFIRE",
         "states": ["CA", "AZ"], "start": today - timedelta(days=27), "days": 6},
        {"cat_code": "CAT-26-05", "name": "Texas winter freeze", "peril": "WINTER_FREEZE",
         "states": ["TX"], "start": today - timedelta(days=9), "days": 3},
    ]
    for e in cat_events:
        e["end"] = e["start"] + timedelta(days=e["days"] - 1)
    state_names = sorted(STATES)
    state_weights = [STATES[s][2] for s in state_names]

    # ---- adjusters ----
    adjusters: list[dict[str, Any]] = []
    cat_states = sorted({s for e in cat_events for s in e["states"]})
    for skills, n, (lo, hi), authority in ADJUSTER_PROFILES:
        for _ in range(n):
            if "CAT" in skills:
                lic = list(cat_states)
            else:
                lic = rng.sample(state_names, k=rng.randint(2, 4))
            adjusters.append({"adjuster_id": f"ADJ-{101 + len(adjusters)}",
                              "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "skills": list(skills),
                              "licensed_states": lic, "max_caseload": rng.randint(lo, hi), "open_caseload": 0,
                              "authority_limit": money_s(authority)})
    for a in adjusters:
        if "AUTO_BI" in a["skills"] and NO_BI_STATE in a["licensed_states"]:
            a["licensed_states"].remove(NO_BI_STATE)
    for st in state_names:
        for skill in CORE_SKILLS:
            if skill == "AUTO_BI" and st == NO_BI_STATE:
                continue
            holders = [a for a in adjusters if skill in a["skills"] and st in a["licensed_states"]]
            pool = [a for a in adjusters if skill in a["skills"] and st not in a["licensed_states"]
                    and not (st == NO_BI_STATE and "AUTO_BI" in a["skills"])]
            rng.shuffle(pool)
            while len(holders) < 2 and pool:
                a = pool.pop()
                a["licensed_states"].append(st)
                holders.append(a)
    for a in adjusters:
        a["licensed_states"] = sorted(a["licensed_states"])
        a["open_caseload"] = int(a["max_caseload"] * rng.uniform(0.45, 0.8))

    # ---- claims ----
    specs: list[dict[str, Any]] = []
    rings = [("TX", 4, "PHONE"), ("FL", 4, "ADDRESS"), ("GA", 3, "PHONE")]
    for st, size, kind in rings:
        shared = ctx.phone(st) if kind == "PHONE" else ctx.address(st)[0]
        for _ in range(size):
            pats = ["SHARED_CONTACT"] + (["LATE_REPORT"] if rng.random() < 0.25 else [])
            specs.append({"fraud": pats, "line": "AUTO", "lt": rng.choice(["COLLISION", "COLLISION", "UNINSURED_MOTORIST"]),
                          "state": st, "ring": (kind, shared), "issue": None})
    for k in range(3):
        specs.append({"fraud": [], "line": "AUTO" if k < 2 else "HOME", "lt": None, "state": None, "ring": None,
                      "issue": "POLICY_NOT_FOUND"})
    for _ in range(2):  # injury auto claims in the state with no licensed AUTO_BI adjuster
        specs.append({"fraud": [], "line": "AUTO", "lt": "COLLISION", "state": NO_BI_STATE, "ring": None,
                      "issue": None, "injury": True})
    while len(specs) < count:
        r = rng.random()
        if r < 0.11:
            pats, allowed = pick_patterns(rng)
            line, lt = rng.choice(sorted(allowed))
            specs.append({"fraud": pats, "line": line, "lt": lt, "state": None, "ring": None, "issue": None})
        elif r < 0.18:
            issue = rng.choices(["NOT_IN_FORCE", "EXCLUDED_PERIL", "NOT_PURCHASED"], weights=[40, 30, 30], k=1)[0]
            if issue == "EXCLUDED_PERIL":
                line, lt = "HOME", "FLOOD"
            elif issue == "NOT_PURCHASED":
                line, lt = "AUTO", rng.choice(["COLLISION", "COLLISION", "COMP_GLASS", "COMP_WEATHER", "COMP_ANIMAL"])
            else:
                line = "AUTO" if rng.random() < 0.6 else "HOME"
                lt = None
            specs.append({"fraud": [], "line": line, "lt": lt, "state": None, "ring": None, "issue": issue})
        else:
            specs.append({"fraud": [], "line": "AUTO" if rng.random() < 0.6 else "HOME", "lt": None, "state": None,
                          "ring": None, "issue": None})
    specs = specs[:count]

    claims: list[dict[str, Any]] = []
    reusable: list[dict[str, Any]] = []
    for spec in specs:
        fraud, issue, ring = spec["fraud"], spec["issue"], spec["ring"]
        policy = None
        reuse = (not fraud and issue is None and not spec.get("injury") and reusable and rng.random() < 0.12)
        if reuse:
            policy = rng.choice(reusable)
            reusable.remove(policy)
            line, st = policy["line"], policy["state"]
            covs = {c["code"] for c in policy["coverages"]}
            pool = AUTO_TYPES if line == "AUTO" else HOME_TYPES
            options = [t for t in sorted(pool) if line == "HOME" or t in ("LIABILITY",)
                       or (t.startswith("COMP") and "COMP" in covs) or (t == "COLLISION" and "COLL" in covs)
                       or (t == "UNINSURED_MOTORIST" and "UM" in covs and ("UMPD" in covs or "COLL" in covs))]
            lt = rng.choices(options, weights=[pool[t][0] for t in options], k=1)[0]
        else:
            line = spec["line"]
            st = spec["state"] or rng.choices(state_names, weights=state_weights, k=1)[0]
            pool = AUTO_TYPES if line == "AUTO" else HOME_TYPES
            lt = spec["lt"] or rng.choices(sorted(pool), weights=[pool[t][0] for t in sorted(pool)], k=1)[0]
        cats = AUTO_TYPES[lt][1] if line == "AUTO" and lt in AUTO_TYPES else (
            HOME_TYPES[lt][1] if lt in HOME_TYPES else ["SURFACE_WATER"])
        desc = rng.choice(cats)
        if "WEATHER_MISMATCH" in fraud and lt == "COMP_WEATHER":
            desc = "HAIL_DAMAGE"
        if "WEATHER_MISMATCH" in fraud and lt == "WIND_HAIL":
            desc = rng.choice(["ROOF_HAIL", "ROOF_WIND"])
        # ---- dates ----
        if issue == "POLICY_NOT_FOUND" or ring or spec.get("injury"):
            age_days = rng.uniform(0, 17)
        else:
            age_days = rng.uniform(0, 18) if rng.random() < 0.65 else rng.uniform(19, 120)
        if "LATE_REPORT" in fraud:
            lag = rng.randint(35, 150)
        elif rng.random() < 0.04 and not fraud:
            lag = rng.randint(31, 60)  # legitimate late report (e.g. slow-developing water damage)
        else:
            lag = min(int(rng.expovariate(1 / 2.0)), 20) if line == "AUTO" else min(int(rng.expovariate(1 / 3.0)), 25)
        reported_at = anchor - timedelta(days=age_days, minutes=rng.randint(0, 600))
        reported_at = reported_at.replace(second=0)
        loss = reported_at.date() - timedelta(days=lag)
        cat_code = None
        perils = WEATHER_PERILS.get((line, lt), set())
        if desc in ("KITCHEN_FIRE", "ELECTRICAL_FIRE", "APPLIANCE_LEAK"):
            perils = set()
        if desc == "WILDFIRE":
            perils = {"WILDFIRE"}
        events = [e for e in cat_events if e["peril"] in perils and st in e["states"]]
        if "WEATHER_MISMATCH" in fraud:
            wrong = [e for e in cat_events if e["peril"] in perils and st not in e["states"]]
            e = rng.choice(wrong) if wrong else rng.choice([x for x in cat_events if x["peril"] in perils])
            cat_code = e["cat_code"]
            if not wrong:
                loss = e["end"] + timedelta(days=rng.randint(20, 50))
                if loss >= today:
                    loss = e["start"] - timedelta(days=rng.randint(20, 50))
                reported_at = datetime.combine(min(today, loss + timedelta(days=lag)), time(rng.randint(8, 19)),
                                               tzinfo=timezone.utc)
        elif events and (desc == "WILDFIRE" or rng.random() < 0.6):
            e = rng.choice(events)
            loss = e["start"] + timedelta(days=rng.randint(0, e["days"] - 1))
            report_day = min(loss + timedelta(days=lag), today)
            reported_at = datetime.combine(report_day, time(rng.randint(7, 20), rng.randint(0, 59)), tzinfo=timezone.utc)
            if reported_at > anchor:
                reported_at = anchor - timedelta(minutes=rng.randint(5, 300))
            cat_code = e["cat_code"]
        if loss > reported_at.date():
            loss = reported_at.date()
        loss_after_report = "INCONSISTENT_DATES" in fraud and rng.random() < 0.3
        if loss_after_report:
            loss = reported_at.date() + timedelta(days=rng.randint(2, 9))
        # ---- policy ----
        required: set[str] = set()
        liability_only = False
        if line == "AUTO":
            if lt == "COLLISION":
                required.add("COLL")
            elif lt.startswith("COMP"):
                required.add("COMP")
            elif lt == "UNINSURED_MOTORIST":
                required |= {"UM", "UMPD"}
            elif lt == "LIABILITY":
                liability_only = rng.random() < 0.35
        if issue == "NOT_PURCHASED":
            liability_only, required = True, set()
        if policy is None and issue != "POLICY_NOT_FOUND":
            policy = build_policy(ctx, line, st, loss, required, liability_only, "EARLY_LOSS" in fraud, issue)
            if "PRIOR_CLAIMS" in fraud:
                policy["prior_claims_36m"] = rng.randint(3, 6)
                policy["prior_paid_36m"] = money_s(policy["prior_claims_36m"] * rng.uniform(2500, 12000))
            if not fraud and issue is None and policy["prior_claims_36m"] <= 1:
                reusable.append(policy)
        elif policy is not None:
            start = date.fromisoformat(policy["inception_date"])
            end = min(date.fromisoformat(policy["expiry_date"]) - timedelta(days=1), today)
            used = [date.fromisoformat(c["loss_date"]) for c in claims if c["policy_number"] == policy["policy_number"]]
            for _ in range(20):
                cand = start + timedelta(days=rng.randint(0, max(0, (end - start).days)))
                if all(abs((cand - u).days) >= 20 for u in used):
                    break
            loss = cand
            reported_at = datetime.combine(min(today, loss + timedelta(days=min(lag, 6))),
                                           time(rng.randint(7, 20), rng.randint(0, 59)), tzinfo=timezone.utc)
            if reported_at > anchor:
                reported_at = anchor - timedelta(minutes=rng.randint(5, 300))
            cat_code = None
        est = make_estimates(rng, line, lt, desc, policy, fraud, ring is not None, spec.get("injury", False))
        city = policy["city"] if policy else rng.choice(STATES[st][0])
        # ---- police report ----
        p_police = {"COLLISION": 0.8 if desc not in ("SINGLE_VEHICLE", "PARKING_LOT") else 0.35,
                    "COMP_THEFT": 1.0, "LIABILITY": 0.85 if line == "AUTO" else 0.1, "UNINSURED_MOTORIST": 0.95,
                    "THEFT": 0.97, "FIRE": 0.5, "COMP_ANIMAL": 0.2}.get(lt, 0.0)
        police = None
        if "INCONSISTENT_DATES" in fraud or ring:
            p_police = 1.0
        if "THEFT_NO_POLICE" in fraud:
            p_police = 0.0
        if rng.random() < p_police:
            police = {"report_number": ctx.police_number(st),
                      "report_date": min(loss + timedelta(days=rng.choice([0, 0, 0, 1, 2])), reported_at.date()).isoformat()}
        if "INCONSISTENT_DATES" in fraud:
            if loss_after_report:
                police["report_date"] = loss.isoformat()
            else:
                police["report_date"] = (loss - timedelta(days=rng.randint(2, 12))).isoformat()
        # ---- third party ----
        tp_involved, fault, tp_carrier = False, None, None
        if line == "AUTO":
            if lt == "COLLISION" and desc != "SINGLE_VEHICLE":
                tp_involved = True
                fault = {"REAR_ENDED": 100, "REAR_END_INSURED_FAULT": 0}.get(
                    desc, rng.choice([0, 20, 50, 70, 80, 100]))
                tp_carrier = rng.choice(THIRD_PARTY_CARRIERS)
            elif lt == "LIABILITY":
                tp_involved, fault, tp_carrier = True, 0, rng.choice(THIRD_PARTY_CARRIERS)
            elif lt == "UNINSURED_MOTORIST":
                tp_involved, fault = True, 100
        else:
            if desc == "ELECTRICAL_FIRE" and rng.random() < 0.25:
                tp_involved, fault, tp_carrier = True, rng.choice([60, 80, 100]), rng.choice(THIRD_PARTY_CARRIERS)
            elif desc == "APPLIANCE_LEAK" and rng.random() < 0.35:
                tp_involved, fault, tp_carrier = True, 100, rng.choice(THIRD_PARTY_CARRIERS)
            elif lt == "LIABILITY":
                tp_involved, fault = True, 0
        # ---- photos, contact ----
        if line == "AUTO":
            photos = rng.randint(1, 4) if lt == "COMP_GLASS" else rng.randint(3, 12)
        else:
            photos = rng.randint(0, 3) if lt == "LIABILITY" else rng.randint(4, 28)
        if (not fraud and rng.random() < 0.05) or (fraud and not ring and rng.random() < 0.45):
            photos = 0
        phone = policy["phone"] if policy else ctx.phone(st)
        address = policy["address"] if policy else ctx.address(st)[0]
        if ring:
            if ring[0] == "PHONE":
                phone = ring[1]
            else:
                address = ring[1]
        true = est["true"]
        if issue == "POLICY_NOT_FOUND":
            policy_number = f"{'PA' if line == 'AUTO' else 'HO'}-{st}-9{rng.randint(10000, 99999)}"
        else:
            policy_number = policy["policy_number"]
        claims.append({
            "policy_number": policy_number,
            "line": line,
            "loss_date": loss.isoformat(),
            "reported_at": reported_at,
            "loss_type": lt,
            "description_category": desc,
            "loss_state": st,
            "loss_city": city,
            "police_report": police,
            "injured_count": est["injured"],
            "injury_severity": est["severity"],
            "estimate_amount": est["estimate"],
            "estimate_breakdown": est["breakdown"],
            "vehicle": est["vehicle"],
            "property": est["property"],
            "photos_count": photos,
            "third_party_involved": tp_involved,
            "third_party_fault_pct": fault,
            "third_party_insurer": tp_carrier,
            "cat_code": cat_code,
            "contact_phone": phone,
            "contact_address": address,
            "status": "NEW",
            "assigned_adjuster_id": None,
            "synthetic_fraud": bool(fraud),
            "synthetic_fraud_patterns": sorted(fraud),
            "synthetic_true_severity": money_s(true),
            "synthetic_true_severity_band": band(true),
            "synthetic_coverage_issue": issue,
        })
    claims.sort(key=lambda c: c["reported_at"])
    for i, c in enumerate(claims):
        c["claim_id"] = f"CLM-26-{i + 1:06d}"
    # ---- historical routing of older claims (about three quarters of those reported 19+ days ago) ----
    for c in claims:
        age = (anchor - c["reported_at"]).total_seconds() / 86400
        if age < 19 or c["synthetic_coverage_issue"] == "POLICY_NOT_FOUND" or rng.random() < 0.25:
            continue
        small = (Decimal(c["estimate_amount"]) < 3000 and c["injured_count"] == 0 and c["photos_count"] > 0
                 and c["loss_type"] not in ("LIABILITY", "UNINSURED_MOTORIST"))
        if c["synthetic_coverage_issue"]:
            status = "DENIAL_PENDING_REVIEW"
        elif c["synthetic_fraud"] and rng.random() < 0.7:
            status = "SIU_REFERRED"
        elif small and not c["synthetic_fraud"]:
            status = "FAST_TRACK_PAID"
        else:
            status = "ASSIGNED"
        if status != "FAST_TRACK_PAID":
            if status == "SIU_REFERRED":
                need = {"SIU"}
            elif c["line"] == "HOME":
                need = {"PROPERTY"}
            else:
                need = {"AUTO_BI" if c["injured_count"] else "AUTO_PD"}
            cands = [a for a in adjusters if need <= set(a["skills"]) and c["loss_state"] in a["licensed_states"]
                     and a["open_caseload"] < a["max_caseload"]]
            if not cands:
                continue
            a = min(cands, key=lambda x: (x["open_caseload"] / x["max_caseload"], x["adjuster_id"]))
            a["open_caseload"] += 1
            c["assigned_adjuster_id"] = a["adjuster_id"]
        c["status"] = status
    full = [a for a in adjusters if a["skills"] == ["AUTO_PD"]]
    if full:
        full[0]["open_caseload"] = full[0]["max_caseload"]
    out_claims = []
    for c in claims:
        row = {"claim_id": c["claim_id"]}
        row.update({k: v for k, v in c.items() if k != "claim_id"})
        row["reported_at"] = iso_utc(c["reported_at"])
        out_claims.append(row)
    for p in ctx.policies:
        p.pop("city")
    rules = []
    for st in state_names:
        ack, decide, pay, ref = 15, 40, 30, "NAIC Unfair Claims Settlement Practices model (illustrative default)"
        if st == "FL":
            ack, decide, pay, ref = 7, 60, 60, "Florida Statutes s. 627.70131 (illustrative values; verify current text)"
        elif st == "CA":
            ack, decide, pay, ref = 15, 40, 30, "10 CCR s. 2695.5 and s. 2695.7 (illustrative values; verify current text)"
        elif st == "TX":
            ack, decide, pay, ref = 15, 15, 5, "Texas Insurance Code ch. 542 (illustrative values; verify current text)"
        rules.append({"state": st, "acknowledge_days": ack, "decision_days": decide, "payment_days": pay,
                      "reference": ref})
    events_out = [{"cat_code": e["cat_code"], "name": e["name"], "peril": e["peril"], "states": e["states"],
                   "start_date": e["start"].isoformat(), "end_date": e["end"].isoformat()} for e in cat_events]
    return {"insurer": {"name": INSURER, "fictional": True}, "cat_events": events_out, "fair_claims_rules": rules,
            "adjusters": adjusters, "policies": ctx.policies, "claims": out_claims}


def validate(body: dict[str, Any]) -> None:
    policies = {p["policy_number"] for p in body["policies"]}
    adjusters = {a["adjuster_id"]: a for a in body["adjusters"]}
    if len(policies) != len(body["policies"]):
        raise AssertionError("duplicate policy numbers")
    seen = set()
    for c in body["claims"]:
        if c["claim_id"] in seen:
            raise AssertionError(f"duplicate claim {c['claim_id']}")
        seen.add(c["claim_id"])
        if c["policy_number"] not in policies and c["synthetic_coverage_issue"] != "POLICY_NOT_FOUND":
            raise AssertionError(f"{c['claim_id']}: unknown policy")
        total = sum((Decimal(v) for v in c["estimate_breakdown"].values()), Decimal("0"))
        if total != Decimal(c["estimate_amount"]):
            raise AssertionError(f"{c['claim_id']}: breakdown does not sum to the estimate")
        if c["assigned_adjuster_id"] and c["assigned_adjuster_id"] not in adjusters:
            raise AssertionError(f"{c['claim_id']}: unknown adjuster")
    for a in body["adjusters"]:
        if a["open_caseload"] > a["max_caseload"]:
            raise AssertionError(f"{a['adjuster_id']}: caseload above maximum")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "pc_claims", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["claims"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "policy_count": len(body["policies"]), "adjuster_count": len(body["adjusters"]),
                         "currency": "USD",
                         "notes": "Fictional insurer, insureds, adjusters and carriers. Limits, development factors "
                                  "and fair-claims day counts are illustrative."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    claims = payload["claims"]
    pats: dict[str, int] = {}
    issues: dict[str, int] = {}
    status: dict[str, int] = {}
    for c in claims:
        for p in c["synthetic_fraud_patterns"]:
            pats[p] = pats.get(p, 0) + 1
        if c["synthetic_coverage_issue"]:
            issues[c["synthetic_coverage_issue"]] = issues.get(c["synthetic_coverage_issue"], 0) + 1
        status[c["status"]] = status.get(c["status"], 0) + 1
    return [f"policies: {len(payload['policies'])}, adjusters: {len(payload['adjusters'])}",
            f"fraud claims: {sum(1 for c in claims if c['synthetic_fraud'])} patterns {dict(sorted(pats.items()))}",
            f"coverage issues: {dict(sorted(issues.items()))}",
            f"status: {dict(sorted(status.items()))}",
            f"CAT-coded claims: {sum(1 for c in claims if c['cat_code'])}"]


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
