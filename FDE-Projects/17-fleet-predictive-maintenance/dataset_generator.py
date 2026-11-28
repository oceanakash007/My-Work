#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``fleet_telematics.json`` for the Fleet Predictive Maintenance
service.

Sections
--------
* ``depots``: 5 maintenance depots with bays, bay-hours per day, labour rate,
  hours already booked for the next 45 days, parts inventory and replenishment
  lead times.
* ``component_catalog``: serviceable components with labour hours, part SKU,
  parts cost, a safety-critical flag and the unplanned failure cost (road call,
  tow and downtime days).
* ``maintenance_policy``: service intervals (miles, engine hours, days) per
  vehicle class, plus wear limits (service and legal out-of-service values for
  brake linings and tyre tread, modelled on 49 CFR 393.47 and 393.75).
* ``vehicles``: 500 units (Class 8 tractors, Class 6 box trucks, cargo vans,
  refuse trucks and transit buses) with a VIN carrying a valid check digit,
  odometer, engine hours, 30 days of daily telematics (miles, engine hours,
  idle %, max coolant temperature, min oil pressure, min cranking voltage, DPF
  soot load, harsh-brake events), brake and tyre inspection history, last
  service records, active J1939 fault codes (SPN/FMI) and dates the unit is
  committed to routes.

Seeded conditions (``synthetic_condition``) give ground truth for testing:
NONE, BRAKE_WEAR, TIRE_WEAR, OIL_OVERDUE, BATTERY_DECLINE, DPF_LOADING,
COOLING_OVERHEAT, OIL_PRESSURE_LOW, SCR_INDUCEMENT, DOT_INSPECTION_DUE and
OOS_TIRE.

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

DATASET_FILENAME = "fleet_telematics.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 17_2026
SCHEMA_VERSION = "1.0.0"
TELEMETRY_DAYS = 30
BOOKING_DAYS = 45

VIN_MAP = {**{str(d): d for d in range(10)}, "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8, "J": 1,
           "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9, "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9}
VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
VIN_YEAR = {2015: "F", 2016: "G", 2017: "H", 2018: "J", 2019: "K", 2020: "L", 2021: "M", 2022: "N", 2023: "P",
            2024: "R", 2025: "S", 2026: "T"}
VIN_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"

# class: models, miles/day range, avg speed mph, idle % range, brake type, lining new mm, wear mm per 10k mi,
#        steer tread new, other tread new, steer wear 32nds per 10k mi, other wear per 10k mi, weekend operation
CLASSES = {
    "TRACTOR_CLASS8": (["Freightliner Cascadia", "Kenworth T680", "Peterbilt 579", "Volvo VNL 760"], (300, 600), 52,
                       (12, 30), "DRUM", 19.0, 0.35, 18, 26, 0.7, 0.45, True),
    "BOX_TRUCK_CLASS6": (["Freightliner M2 106", "International MV", "Isuzu FTR"], (100, 230), 30, (15, 35), "DISC",
                         20.0, 1.9, 16, 18, 1.0, 0.9, False),
    "CARGO_VAN": (["Ford Transit 250", "Ram ProMaster 2500", "Mercedes-Benz Sprinter 2500"], (70, 170), 26, (10, 25),
                  "DISC", 12.0, 2.2, 11, 11, 1.2, 1.1, False),
    "REFUSE_TRUCK": (["Mack LR Electric-ready", "Peterbilt 520", "Autocar ACX"], (50, 110), 12, (35, 55), "DRUM", 19.0,
                     4.0, 18, 22, 1.6, 1.4, False),
    "TRANSIT_BUS": (["Gillig Low Floor", "New Flyer Xcelsior", "Nova Bus LFS"], (140, 240), 14, (25, 40), "DRUM", 19.0,
                    2.2, 16, 16, 1.0, 0.9, True),
}
CLASS_WEIGHTS = {"TRACTOR_CLASS8": 30, "BOX_TRUCK_CLASS6": 22, "CARGO_VAN": 28, "REFUSE_TRUCK": 10, "TRANSIT_BUS": 10}
CLASS_COST_FACTOR = {"TRACTOR_CLASS8": 1.5, "BOX_TRUCK_CLASS6": 1.0, "CARGO_VAN": 0.6, "REFUSE_TRUCK": 1.3,
                     "TRANSIT_BUS": 1.4}
# OIL, COOLANT, TRANS_FLUID, PM_A intervals as (miles, engine hours, days); None means not used.
POLICY = {
    "TRACTOR_CLASS8": {"ENGINE_OIL": (40000, 1000, 365), "COOLANT": (300000, 6000, 730), "TRANS_FLUID": (250000, None, 1095),
                       "PM_A": (25000, 600, 90), "DPF": (300000, 6000, None), "BATTERY": (None, None, 1460)},
    "BOX_TRUCK_CLASS6": {"ENGINE_OIL": (15000, 500, 180), "COOLANT": (150000, 4000, 730), "TRANS_FLUID": (150000, None, 1095),
                         "PM_A": (10000, 300, 90), "DPF": (200000, 4500, None), "BATTERY": (None, None, 1460)},
    "CARGO_VAN": {"ENGINE_OIL": (7500, None, 180), "COOLANT": (100000, None, 1825), "TRANS_FLUID": (150000, None, None),
                  "PM_A": (7500, None, 90), "BATTERY": (None, None, 1460)},
    "REFUSE_TRUCK": {"ENGINE_OIL": (None, 600, 180), "COOLANT": (None, 6000, 730), "TRANS_FLUID": (None, 3000, 1095),
                     "PM_A": (None, 250, 60), "DPF": (None, 4500, None), "BATTERY": (None, None, 1095)},
    "TRANSIT_BUS": {"ENGINE_OIL": (12000, 500, 180), "COOLANT": (150000, 6000, 730), "TRANS_FLUID": (100000, 4000, 1095),
                    "PM_A": (6000, 250, 45), "DPF": (200000, 6000, None), "BATTERY": (None, None, 1095)},
}
CATALOG = [
    # component, name, labour h, part sku, parts cost, safety critical, road call + tow, downtime days
    ("BRAKES", "Brake linings / pads and drums or rotors", 4.0, "PRT-BRK-KIT", 420.0, True, 950.0, 2.0),
    ("TIRES", "Tyre replacement (axle set)", 2.0, "PRT-TIRE-SET", 1100.0, True, 850.0, 1.0),
    ("ENGINE_OIL", "Engine oil and filter change", 1.0, "PRT-OIL-KIT", 160.0, False, 600.0, 1.5),
    ("COOLANT", "Coolant flush and refill", 1.5, "PRT-ELC-COOLANT", 140.0, False, 700.0, 2.0),
    ("TRANS_FLUID", "Transmission fluid and filter", 2.0, "PRT-TRANS-KIT", 260.0, False, 900.0, 3.0),
    ("PM_A", "PM-A lube, inspect and adjust", 1.5, "PRT-PM-KIT", 60.0, False, 400.0, 0.5),
    ("ANNUAL_DOT", "Annual periodic inspection (49 CFR 396.17)", 2.0, "PRT-NONE", 0.0, True, 0.0, 1.0),
    ("DPF", "DPF clean (ash) and sensor check", 3.0, "PRT-DPF-GASKETS", 380.0, False, 1200.0, 2.0),
    ("AFTERTREATMENT_SCR", "SCR / DEF dosing diagnosis and repair", 3.0, "PRT-DEF-DOSER", 900.0, False, 1500.0, 2.5),
    ("BATTERY", "Battery set replacement", 1.0, "PRT-BATT-GRP31", 520.0, False, 450.0, 0.5),
    ("COOLING_SYSTEM", "Cooling system diagnosis (thermostat, pump, fan clutch)", 3.5, "PRT-THERMO-PUMP", 650.0, False,
     4500.0, 4.0),
    ("ENGINE_LUBRICATION", "Low oil pressure diagnosis (pump, sensor, bearings)", 4.0, "PRT-OILP-SENSOR", 300.0, False,
     9000.0, 6.0),
]
DOWNTIME_COST_PER_DAY = {"TRACTOR_CLASS8": 1100.0, "BOX_TRUCK_CLASS6": 650.0, "CARGO_VAN": 350.0,
                         "REFUSE_TRUCK": 900.0, "TRANSIT_BUS": 800.0}
DEPOTS = [("DEP-CHI", "Chicago South", "Chicago, IL", 6, 10, 135.0), ("DEP-DAL", "Dallas Midway", "Dallas, TX", 5, 10, 118.0),
          ("DEP-ATL", "Atlanta Forest Park", "Atlanta, GA", 4, 10, 112.0), ("DEP-PHX", "Phoenix West", "Phoenix, AZ", 4, 9, 115.0),
          ("DEP-NWK", "Newark Port", "Newark, NJ", 5, 10, 148.0)]
SCENARIOS = ["NONE", "BRAKE_WEAR", "TIRE_WEAR", "OIL_OVERDUE", "BATTERY_DECLINE", "DPF_LOADING", "COOLING_OVERHEAT",
             "OIL_PRESSURE_LOW", "SCR_INDUCEMENT", "DOT_INSPECTION_DUE", "OOS_TIRE"]
SCENARIO_WEIGHTS = [52, 7, 6, 7, 5, 5, 4, 3, 3, 5, 3]


def vin(rng: random.Random, year: int) -> str:
    body = ["1", "Z", "Z"] + [rng.choice(VIN_CHARS) for _ in range(5)] + ["0", VIN_YEAR[year]] + \
        [rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ")] + [str(rng.randint(0, 9)) for _ in range(6)]
    total = sum(VIN_MAP[c] * w for c, w in zip(body, VIN_WEIGHTS))
    check = total % 11
    body[8] = "X" if check == 10 else str(check)
    return "".join(body)


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    depots = []
    for dep_id, name, city, bays, hours, rate in DEPOTS:
        capacity = bays * hours
        booked = {(today + timedelta(days=d)).isoformat(): round(capacity * rng.uniform(0.25, 0.75) *
                                                              (0.3 if (today + timedelta(days=d)).weekday() == 6 else 1.0), 1)
                  for d in range(BOOKING_DAYS)}
        inventory = {c[3]: rng.randint(0, 8) for c in CATALOG if c[3] != "PRT-NONE"}
        lead = {c[3]: rng.randint(1, 6) for c in CATALOG if c[3] != "PRT-NONE"}
        depots.append({"depot_id": dep_id, "name": name, "city": city, "bays": bays, "bay_hours_per_day": hours,
                       "labor_rate_per_hour": str(dec(rate)), "closed_weekdays": [6], "booked_hours": booked,
                       "parts_inventory": inventory, "parts_lead_time_days": lead})
    catalog = [{"component": c[0], "name": c[1], "labor_hours": c[2], "part_sku": c[3], "parts_cost": str(dec(c[4])),
                "safety_critical": c[5], "road_call_and_tow_cost": str(dec(c[6])), "unplanned_downtime_days": c[7]}
               for c in CATALOG]
    policy = {
        "intervals": {cls: {comp: {"miles": v[0], "engine_hours": v[1], "days": v[2]} for comp, v in comps.items()}
                      for cls, comps in POLICY.items()},
        "annual_inspection_days": 365,
        "brake_limits_mm": {"DRUM": {"service": 8.0, "legal": 6.4}, "DISC": {"service": 4.0, "legal": 3.2}},
        "tread_limits_32nds": {"steer": {"service": 6, "legal": 4}, "other": {"service": 4, "legal": 2}},
        "battery_crank_voltage_min": 9.6,
        "dpf_soot_service_pct": 85.0,
        "coolant_overheat_c": 105.0,
        "oil_pressure_low_kpa": 70.0,
        "downtime_cost_per_day": {k: str(dec(v)) for k, v in DOWNTIME_COST_PER_DAY.items()},
        "class_cost_factor": CLASS_COST_FACTOR,
    }
    vehicles = []
    for i in range(count):
        cls = rng.choices(list(CLASSES), weights=list(CLASS_WEIGHTS.values()), k=1)[0]
        (models, mpd_range, speed, idle_range, brake_type, lining_new, wear10k, steer_new, other_new, steer_w, other_w,
         weekends) = CLASSES[cls]
        year = rng.randint(2016, 2026 if anchor.month >= 7 else 2025)
        age_days = max(120, (today - date(year, rng.randint(1, 6), 1)).days)
        mpd = rng.uniform(*mpd_range)
        idle = rng.uniform(*idle_range)
        odometer_start = mpd * age_days * rng.uniform(0.75, 0.95)
        scenario = rng.choices(SCENARIOS, weights=SCENARIO_WEIGHTS, k=1)[0]
        if scenario == "DPF_LOADING" and cls == "CARGO_VAN":
            scenario = "BRAKE_WEAR"
        if scenario == "SCR_INDUCEMENT" and cls == "CARGO_VAN":
            scenario = "BATTERY_DECLINE"
        # Telemetry.
        telemetry = []
        odometer = odometer_start
        hours_total = odometer_start / speed * (1 + idle / 100)
        soot = rng.uniform(20, 45)
        volt_base = rng.uniform(10.4, 10.9)
        for back in range(TELEMETRY_DAYS, 0, -1):
            d = today - timedelta(days=back)
            day_idx = TELEMETRY_DAYS - back
            off = (not weekends and d.weekday() >= 5) or rng.random() < 0.05
            miles = 0.0 if off else max(0.0, rng.gauss(mpd, mpd * 0.2))
            if not weekends and not off:
                miles *= 7 / 5
            eh = 0.0 if off else miles / speed * (1 + idle / 100)
            odometer += miles
            hours_total += eh
            coolant = rng.gauss(91, 2.5)
            oilp = rng.gauss(205, 18)
            volt = rng.gauss(volt_base, 0.12)
            soot = soot + rng.uniform(4, 12) if soot < 60 else rng.uniform(15, 30)  # passive regen saw-tooth
            soot_reading = soot
            if scenario == "COOLING_OVERHEAT" and day_idx >= 18 and rng.random() < 0.55:
                coolant = rng.uniform(105.5, 112)
            if scenario == "OIL_PRESSURE_LOW":
                oilp = max(35.0, 205 - day_idx * rng.uniform(4.0, 5.5) + rng.gauss(0, 8))
            if scenario == "BATTERY_DECLINE":
                volt = volt_base - (volt_base - 9.3) * (day_idx / (TELEMETRY_DAYS - 1)) + rng.gauss(0, 0.08)
            if scenario == "DPF_LOADING":
                soot_reading = min(99.0, 45 + day_idx * 1.45 + rng.gauss(0, 3))
            telemetry.append({"date": d.isoformat(), "miles": round(miles, 1), "engine_hours": round(eh, 2),
                              "idle_pct": round(max(0.0, rng.gauss(idle, 4)), 1) if not off else 0.0,
                              "max_coolant_c": round(coolant, 1) if not off else None,
                              "min_oil_pressure_kpa": round(oilp, 1) if not off else None,
                              "crank_voltage_min": round(volt, 2),
                              "dpf_soot_pct": round(soot_reading, 1) if cls != "CARGO_VAN" and not off else None,
                              "harsh_brake_events": 0 if off else rng.choice([0, 0, 0, 1, 1, 2, 3])})
        avg_mpd = sum(t["miles"] for t in telemetry) / TELEMETRY_DAYS
        # Inspection history (wear trends).
        brake_hist, tire_hist = [], []
        brake_limits = policy["brake_limits_mm"][brake_type]
        rate_noise = rng.uniform(0.8, 1.25)
        miles_since_reline = rng.uniform(0.1, 0.6) * (lining_new - brake_limits["service"]) / (wear10k * rate_noise) * 10000
        if scenario == "BRAKE_WEAR":
            remaining_target_mm = rng.uniform(0.15, 0.9)  # mm above the service limit today
            miles_since_reline = (lining_new - brake_limits["service"] - remaining_target_mm) / (wear10k * rate_noise) * 10000
        tread_rate_s = steer_w * rng.uniform(0.85, 1.2)
        tread_rate_o = other_w * rng.uniform(0.85, 1.2)
        miles_since_tires = rng.uniform(0.1, 0.55) * (steer_new - 6) / tread_rate_s * 10000
        if scenario in ("TIRE_WEAR", "OOS_TIRE"):
            target = rng.uniform(0.2, 0.8) if scenario == "TIRE_WEAR" else -rng.uniform(1.2, 2.5)
            miles_since_tires = (steer_new - 6 - target) / tread_rate_s * 10000
        spacing = max(300.0, min(avg_mpd * rng.uniform(25, 45), miles_since_reline / 3.5, miles_since_tires / 3.5))
        for k in range(3, 0, -1):
            odo = odometer - k * spacing
            insp_date = today - timedelta(days=int((odometer - odo) / max(avg_mpd, 5)))
            worn = max(0.0, miles_since_reline - (odometer - odo))
            brake_hist.append({"date": insp_date.isoformat(), "odometer_mi": int(odo),
                               "min_lining_mm": round(lining_new - worn / 10000 * wear10k * rate_noise + rng.gauss(0, 0.25), 1)})
            worn_t = max(0.0, miles_since_tires - (odometer - odo))
            tire_hist.append({"date": insp_date.isoformat(), "odometer_mi": int(odo),
                              "steer_min_32nds": max(0, int(round(steer_new - worn_t / 10000 * tread_rate_s + rng.gauss(0, 0.4)))),
                              "other_min_32nds": max(0, int(round(other_new - worn_t / 10000 * tread_rate_o + rng.gauss(0, 0.4))))})
        if scenario == "OOS_TIRE":
            last = today - timedelta(days=rng.randint(0, 2))
            tire_hist.append({"date": last.isoformat(), "odometer_mi": int(odometer - avg_mpd),
                              "steer_min_32nds": rng.choice([2, 3]), "other_min_32nds": rng.randint(2, 6)})
        # Last services.
        intervals = POLICY[cls]
        last_service = {}
        for comp, (mi, hrs, days) in intervals.items():
            frac = rng.uniform(0.05, 0.6)
            if scenario == "OIL_OVERDUE" and comp == "ENGINE_OIL":
                frac = rng.uniform(1.02, 1.3)
            used_days = int((days or 365) * frac) if days else int(rng.uniform(30, 700))
            used_miles = mi * frac if mi else avg_mpd * used_days
            used_hours = hrs * frac if hrs else used_miles / speed * (1 + idle / 100)
            if comp == "BATTERY":
                used_days = int(days * rng.uniform(0.1, 0.7))
                used_miles = avg_mpd * used_days
                used_hours = used_miles / speed * (1 + idle / 100)
            last_service[comp] = {"date": (today - timedelta(days=used_days)).isoformat(),
                                  "odometer_mi": max(0, int(odometer - used_miles)),
                                  "engine_hours": round(max(0.0, hours_total - used_hours), 1)}
        dot_days_ago = rng.randint(30, 320)
        if scenario == "DOT_INSPECTION_DUE":
            dot_days_ago = rng.randint(352, 372)
        dot_days_ago = min(dot_days_ago, age_days)
        last_service["ANNUAL_DOT"] = {"date": (today - timedelta(days=dot_days_ago)).isoformat(),
                                      "odometer_mi": max(0, int(odometer - avg_mpd * dot_days_ago)),
                                      "engine_hours": round(max(0.0, hours_total - dot_days_ago * avg_mpd / speed), 1)}
        faults = []
        if scenario == "COOLING_OVERHEAT" and rng.random() < 0.7:
            faults.append({"spn": 110, "fmi": 0, "occurrences": rng.randint(2, 9)})
        if scenario == "OIL_PRESSURE_LOW" and rng.random() < 0.8:
            faults.append({"spn": 100, "fmi": rng.choice([1, 18]), "occurrences": rng.randint(1, 6)})
        if scenario == "SCR_INDUCEMENT":
            faults.append({"spn": 4364, "fmi": 18, "occurrences": rng.randint(3, 20)})
            faults.append({"spn": 5246, "fmi": rng.choice([0, 15, 16]), "occurrences": rng.randint(1, 4)})
        if scenario == "DPF_LOADING" and rng.random() < 0.6:
            faults.append({"spn": 3719, "fmi": 16, "occurrences": rng.randint(1, 5)})
        if scenario == "BATTERY_DECLINE" and rng.random() < 0.5:
            faults.append({"spn": 168, "fmi": 18, "occurrences": rng.randint(1, 8)})
        if rng.random() < 0.08:
            faults.append({"spn": 639, "fmi": 14, "occurrences": rng.randint(1, 3)})  # J1939 network noise
        for f in faults:
            first = today - timedelta(days=rng.randint(1, 20))
            f["first_seen"] = first.isoformat()
            f["last_seen"] = (first + timedelta(days=rng.randint(0, (today - first).days))).isoformat()
        unavailable = sorted({(today + timedelta(days=rng.randint(1, 30))).isoformat() for _ in range(rng.randint(0, 12))})
        vehicles.append({
            "vehicle_id": f"UNIT-{1001 + i}",
            "vin": vin(rng, year),
            "vehicle_class": cls,
            "make_model": rng.choice(models),
            "model_year": year,
            "depot_id": rng.choice(DEPOTS)[0],
            "fuel": "GASOLINE" if cls == "CARGO_VAN" else "DIESEL",
            "brake_type": brake_type,
            "odometer_mi": int(odometer),
            "engine_hours": round(hours_total, 1),
            "status": "ACTIVE",
            "daily_telemetry": telemetry,
            "brake_inspections": brake_hist,
            "tire_inspections": tire_hist,
            "last_service": last_service,
            "active_faults": faults,
            "unavailable_dates": unavailable,
            "synthetic_condition": scenario,
        })
    return {"depots": depots, "component_catalog": catalog, "maintenance_policy": policy, "vehicles": vehicles}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    depots = {d["depot_id"] for d in body["depots"]}
    for v in body["vehicles"]:
        if v["vehicle_id"] in ids:
            raise AssertionError("duplicate vehicle")
        ids.add(v["vehicle_id"])
        for comp, rec in v["last_service"].items():
            if rec["odometer_mi"] < 0 or rec["engine_hours"] < 0 or rec["odometer_mi"] > v["odometer_mi"]:
                raise AssertionError(f"{v['vehicle_id']}: bad {comp} service record")
        if v["depot_id"] not in depots or len(v["daily_telemetry"]) != TELEMETRY_DAYS:
            raise AssertionError(f"{v['vehicle_id']}: bad depot or telemetry")
        total = sum(VIN_MAP[c] * w for c, w in zip(v["vin"], VIN_WEIGHTS)) % 11
        if v["vin"][8] != ("X" if total == 10 else str(total)):
            raise AssertionError(f"{v['vehicle_id']}: VIN check digit")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "fleet_telematics", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["vehicles"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "telemetry_days": TELEMETRY_DAYS, "as_of_date": anchor.date().isoformat(),
                         "units": {"distance": "miles", "temperature": "celsius", "pressure": "kPa",
                                   "lining": "mm", "tread": "32nds of an inch"}}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for v in payload["vehicles"]:
        sc[v["synthetic_condition"]] = sc.get(v["synthetic_condition"], 0) + 1
    return [f"conditions: {dict(sorted(sc.items()))}"]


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
