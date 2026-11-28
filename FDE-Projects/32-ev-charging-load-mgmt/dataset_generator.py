#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``ev_charging_site.json`` for the EV Charging Load Management
service: one fictional workplace car park plus fleet depot behind a single
utility service.

Sections
--------
* ``site``: service rating (transformer kVA, power factor, main breaker
  amps, service voltage), five distribution circuits (the panels and
  feeders the chargers hang off, each with its own voltage, phases and
  feeder breaker), the building base-load profile per 15 minutes of
  the local day (weekday and weekend), a rooftop solar forecast per 15
  minutes, an illustrative time-of-use (TOU) energy tariff, and the demand
  charge per kW with the billing period's peak so far.
* ``chargers``: 46 chargers in three zones (workplace, fleet depot,
  public visitor bays): AC Level 2 at 7.7 to 19.2 kW (single phase,
  240 V) and DC fast chargers at 50 and 150 kW, with connector type, the
  distribution circuit they sit on, the last OCPP 1.6 status and error
  code, and the last heartbeat. Every circuit is deliberately
  oversubscribed: the sum of the nameplate ratings on it is 1.5 to 2.5
  times its continuous feeder capacity, which is what NEC 625.42 permits
  when an energy management system (NEC Article 750) holds the load down.
* ``vehicles``: 190 vehicles (fleet vans, employee and visitor cars) with
  battery size, maximum AC and DC rates, accepted connectors and a charging
  taper curve (fraction of maximum acceptance by state of charge).
* ``sessions``: 500 charging sessions. Historical sessions are COMPLETED
  with OCPP meter readings (energy delivered, peak power, stop reason).
  Sessions plugged in at the anchor time are PLUGGED_IN (energy so far),
  and arrivals in the next 24 hours are PLANNED. The site runs seven days a
  week (logistics shifts), with lighter weekend demand. Each has arrival, expected
  departure, state of charge (SOC) at arrival, a target SOC or a requested
  energy, and a priority (FLEET, EMPLOYEE or VISITOR).

Ground truth
------------
* Historical sessions were logged before load management went live, so
  their metered energy is what uncontrolled charging actually delivered
  (with per-session efficiency, supply-voltage and cold-battery variation
  the service does not know). It is the reference for the service's
  charging model.
* ``synthetic_fault`` on chargers: NONE, REPORTED_FAULT (OCPP Faulted after
  two dead sessions), SILENT_NO_OUTPUT (reports Available but delivers no
  energy), DERATED (delivers about half its rating) and COMMS_LOSS (no
  heartbeat for hours). ``synthetic_fault_affected`` on sessions marks
  sessions hit by a fault. About 2 % of healthy sessions end with no energy
  for vehicle-side reasons, as noise.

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
from collections import defaultdict
from zoneinfo import ZoneInfo

DATASET_FILENAME = "ev_charging_site.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 32_2026
SCHEMA_VERSION = "1.0.0"

SITE_TZ = "America/Los_Angeles"
FUTURE_HOURS = 24
AC_VOLTAGE = 240

TAPERS = {
    "DC_A": [(0, 1.0), (55, 1.0), (70, 0.75), (80, 0.5), (90, 0.28), (100, 0.06)],
    "DC_B": [(0, 1.0), (60, 1.0), (80, 0.7), (90, 0.4), (100, 0.08)],
    "AC_ONLY": [(0, 1.0), (90, 1.0), (100, 0.3)],
}
# model, pool, battery kWh, max AC kW, max DC kW, connectors, taper, pool weight
MODELS = [
    ("Kestrel CargoVan E", "FLEET", 113.0, 19.2, 120.0, ["J1772", "CCS1"], "DC_A", 3),
    ("Brisa Step Van", "FLEET", 88.0, 11.5, 80.0, ["J1772", "CCS1"], "DC_B", 2),
    ("Lumen Hatch", "CAR", 40.0, 6.6, 50.0, ["J1772", "CCS1"], "DC_B", 2),
    ("Corvid Crossover", "CAR", 64.0, 7.7, 100.0, ["J1772", "CCS1"], "DC_B", 3),
    ("Halcyon SUV", "CAR", 91.0, 11.5, 150.0, ["J1772", "CCS1"], "DC_A", 2),
    ("Ardent Sedan", "CAR", 75.0, 11.5, 250.0, ["NACS", "J1772", "CCS1"], "DC_A", 3),
    ("Ardent Compact", "CAR", 57.0, 11.5, 170.0, ["NACS", "J1772", "CCS1"], "DC_A", 2),
    ("Vireo PHEV", "CAR", 17.0, 3.6, 0.0, ["J1772"], "AC_ONLY", 1),
]
FAULT_ERROR_CODES = ["GroundFailure", "PowerSwitchFailure", "HighTemperature", "OverCurrentFailure"]
CONTINUOUS_FACTOR = 0.8  # NEC 210.20(A)/215.3: a continuous load may use 80 % of the breaker rating.
# circuit id, name, zone, feeder voltage, phases, feeder breaker amps
CIRCUITS = [
    ("PNL-W1", "Workplace panel A, bays W01-W12", "WORKPLACE", 208.0, 3, 250.0),
    ("PNL-W2", "Workplace panel B, bays W13-W24", "WORKPLACE", 208.0, 3, 250.0),
    ("PNL-FA", "Depot AC panel, overnight van bays", "FLEET_DEPOT", 208.0, 3, 400.0),
    ("PNL-FD", "Depot DC feeder", "FLEET_DEPOT", 480.0, 3, 300.0),
    ("PNL-PB", "Public bays feeder", "PUBLIC", 480.0, 3, 250.0),
]


def circuit_limit_kw(voltage: float, phases: int, breaker_a: float) -> float:
    root = math.sqrt(3) if phases == 3 else 1.0
    return root * voltage * breaker_a * CONTINUOUS_FACTOR / 1000


def r1(x: float) -> float:
    return round(x, 1)


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def taper(curve: list[tuple[float, float]], soc: float) -> float:
    if soc <= curve[0][0]:
        return curve[0][1]
    for (s0, f0), (s1, f1) in zip(curve, curve[1:]):
        if soc <= s1:
            return f0 + (f1 - f0) * (soc - s0) / (s1 - s0)
    return curve[-1][1]


def local_dt(day: date, hour: float, tz: ZoneInfo) -> datetime:
    base = datetime(day.year, day.month, day.day, tzinfo=tz)
    return (base + timedelta(minutes=round(hour * 60))).astimezone(timezone.utc)


def build_site(rng: random.Random, anchor: datetime, tz: ZoneInfo) -> dict[str, Any]:
    weekday, weekend = [], []
    for k in range(96):
        h = k / 4
        occ = smooth((h - 6.0) / 2.5) - smooth((h - 17.0) / 3.0)
        hvac = 28 * math.exp(-((h - 15.0) / 2.5) ** 2)
        weekday.append(r1(72 + 140 * occ + hvac + rng.uniform(-3, 3)))
        weekend.append(r1(60 + 38 * (smooth((h - 8.0) / 2) - smooth((h - 16.0) / 2)) + rng.uniform(-2, 2)))
    cloud = rng.uniform(0.65, 1.0)
    solar = []
    for k in range(96):
        h = k / 4 + 0.125
        solar.append(r1(180 * 0.78 * cloud * math.sin(math.pi * (h - 7.0) / 11.5) ** 1.3) if 7.0 < h < 18.5 else 0.0)
    local_anchor = anchor.astimezone(tz)
    peak_at = anchor - timedelta(days=rng.uniform(1.5, 9.0))
    return {
        "site_id": "SITE-BAYFRONT-01",
        "name": "Bayfront Commerce Park workplace and fleet depot (fictional)",
        "timezone": SITE_TZ,
        "currency": "USD",
        "service": {"transformer_kva": 500.0, "power_factor": 0.95, "main_breaker_a": 800.0,
                    "service_voltage_v": 480.0, "phases": 3},
        "circuits": [{"circuit_id": cid, "name": name, "zone": zone, "voltage_v": v, "phases": ph,
                      "breaker_a": amps} for cid, name, zone, v, ph, amps in CIRCUITS],
        "base_load_kw": {"weekday": weekday, "weekend": weekend},
        "solar": {"capacity_kwp": 180.0, "forecast_date": local_anchor.date().isoformat(), "forecast_kw": solar},
        "tariff": {
            "name": "Illustrative commercial TOU, secondary voltage",
            "default_price_per_kwh": "0.14",
            "periods": [
                {"name": "MID_PEAK", "day_type": "WEEKDAY", "start": "06:00", "end": "09:00", "price_per_kwh": "0.24"},
                {"name": "SUPER_OFF_PEAK", "day_type": "WEEKDAY", "start": "09:00", "end": "14:00", "price_per_kwh": "0.11"},
                {"name": "MID_PEAK", "day_type": "WEEKDAY", "start": "14:00", "end": "16:00", "price_per_kwh": "0.24"},
                {"name": "ON_PEAK", "day_type": "WEEKDAY", "start": "16:00", "end": "21:00", "price_per_kwh": "0.42"},
                {"name": "MID_PEAK", "day_type": "WEEKEND", "start": "16:00", "end": "21:00", "price_per_kwh": "0.26"},
            ],
        },
        "demand": {"charge_per_kw_month": "18.50", "interval_minutes": 15,
                   "billing_period_start": (local_anchor.date() - timedelta(days=10)).isoformat(),
                   "period_peak_kw": r1(max(weekday) + rng.uniform(150, 175)), "period_peak_at": iso_utc(peak_at)},
    }


def build_chargers() -> list[dict[str, Any]]:
    chargers = []

    def add(cid: str, zone: str, circuit: str, ctype: str, connector: str, kw: float, amps: float | None) -> None:
        chargers.append({"charger_id": cid, "zone": zone, "circuit_id": circuit, "type": ctype,
                         "connector": connector, "max_power_kw": kw,
                         "phases": 1 if ctype == "AC_L2" else 3, "voltage_v": AC_VOLTAGE if ctype == "AC_L2" else None,
                         "max_current_a": amps, "ocpp_status": "Available", "error_code": "NoError",
                         "last_heartbeat": None, "synthetic_fault": "NONE"})

    for i in range(24):
        amps = [32, 40, 48][i % 3]
        add(f"CHG-W{i + 1:02d}", "WORKPLACE", "PNL-W1" if i < 12 else "PNL-W2", "AC_L2",
            "NACS" if i >= 20 else "J1772", round(amps * AC_VOLTAGE / 1000, 2), amps)
    for i in range(10):
        add(f"CHG-F{i + 1:02d}", "FLEET_DEPOT", "PNL-FA", "AC_L2", "J1772", 19.2, 80)
    for i in range(10, 14):
        add(f"CHG-F{i + 1:02d}", "FLEET_DEPOT", "PNL-FD", "DC_FAST", "CCS1", 50.0, None)
    for i in range(14, 16):
        add(f"CHG-F{i + 1:02d}", "FLEET_DEPOT", "PNL-FD", "DC_FAST", "CCS1", 150.0, None)
    add("CHG-P01", "PUBLIC", "PNL-PB", "DC_FAST", "CCS1", 150.0, None)
    add("CHG-P02", "PUBLIC", "PNL-PB", "DC_FAST", "NACS", 150.0, None)
    for i in range(2, 6):
        add(f"CHG-P{i + 1:02d}", "PUBLIC", "PNL-PB", "AC_L2", "J1772", 11.52, 48)
    return chargers


def build_vehicles(rng: random.Random) -> list[dict[str, Any]]:
    vehicles = []
    fleet = [m for m in MODELS if m[1] == "FLEET"]
    cars = [m for m in MODELS if m[1] == "CAR"]
    plan = [("FLEET", fleet, 30), ("EMPLOYEE", cars, 100), ("VISITOR", cars, 60)]
    n = 0
    for owner, models, count in plan:
        for _ in range(count):
            m = rng.choices(models, weights=[x[7] for x in models], k=1)[0]
            n += 1
            vehicles.append({"vehicle_id": f"VEH-{n:04d}", "model": m[0], "owner_type": owner, "battery_kwh": m[2],
                             "max_ac_kw": m[3], "max_dc_kw": m[4], "connectors": list(m[5]),
                             "taper_curve": [{"soc_pct": s, "fraction": f} for s, f in TAPERS[m[6]]]})
    return vehicles


def candidate_sessions(rng: random.Random, vehicles: list[dict[str, Any]], anchor: datetime, tz: ZoneInfo,
                       days_back: int) -> list[dict[str, Any]]:
    pools = {o: [v for v in vehicles if v["owner_type"] == o] for o in ("FLEET", "EMPLOYEE", "VISITOR")}
    today = anchor.astimezone(tz).date()
    out = []

    def add(v: dict[str, Any], prio: str, arr: datetime, dep: datetime, soc: float, target: float | None,
            req: float | None, zones: list[str], types: list[str]) -> None:
        out.append({"vehicle": v, "priority": prio, "arrival": arr, "expected_departure": dep, "soc": r1(soc),
                    "target": target, "req": req, "zones": zones, "types": types})

    for offset in range(-days_back, 2):
        d = today + timedelta(days=offset)
        weekday = d.weekday() < 5
        vans = rng.sample(pools["FLEET"], rng.randint(12, 15) if weekday else rng.randint(9, 12))
        for v in vans:
            arr = local_dt(d, rng.uniform(16.5, 19.5), tz)
            dep = local_dt(d + timedelta(days=1), rng.uniform(5.25, 6.75), tz)
            types = ["DC_FAST"] if rng.random() < 0.22 else ["AC_L2"]
            add(v, "FLEET", arr, dep, rng.uniform(12, 45), rng.choice([90.0, 95.0, 100.0]), None, ["FLEET_DEPOT"], types)
        for v in rng.sample(pools["FLEET"], rng.randint(2, 4) if weekday else rng.randint(1, 2)):
            arr = local_dt(d, rng.uniform(11.0, 13.5), tz)
            add(v, "FLEET", arr, arr + timedelta(hours=rng.uniform(0.6, 1.5)), rng.uniform(18, 40), 80.0, None,
                ["FLEET_DEPOT", "PUBLIC"], ["DC_FAST"])
        for v in rng.sample(pools["EMPLOYEE"], rng.randint(30, 40) if weekday else rng.randint(18, 26)):
            if rng.random() < 0.8:
                arr = local_dt(d, rng.uniform(7.0, 10.0), tz)
            else:
                arr = local_dt(d, rng.uniform(12.0, 14.0), tz)
            stay = rng.uniform(7.5, 9.5) if rng.random() < 0.72 else rng.uniform(2.5, 5.0)
            soc = rng.uniform(20, 70)
            target, req = None, None
            if rng.random() < 0.5:
                target = float(rng.choice([80, 85, 90]))
            else:
                req = round(rng.uniform(8, 35) * 2) / 2
            if rng.random() < 0.08:
                stay, req, target, soc = rng.uniform(2.0, 3.0), round(rng.uniform(30, 45) * 2) / 2, None, rng.uniform(10, 25)
            add(v, "EMPLOYEE", arr, arr + timedelta(hours=stay), soc, target, req, ["WORKPLACE", "PUBLIC"], ["AC_L2"])
        for v in rng.sample(pools["VISITOR"], rng.randint(10, 16) if weekday else rng.randint(8, 12)):
            arr = local_dt(d, rng.uniform(8.5, 17.5), tz)
            if v["max_dc_kw"] > 0 and rng.random() < 0.55:
                req = round(rng.uniform(20, 50) * 2) / 2 if rng.random() < 0.7 else None
                add(v, "VISITOR", arr, arr + timedelta(hours=rng.uniform(0.4, 1.2)), rng.uniform(10, 40),
                    None if req else 80.0, req, ["PUBLIC", "FLEET_DEPOT"], ["DC_FAST"])
            else:
                add(v, "VISITOR", arr, arr + timedelta(hours=rng.uniform(1.0, 3.0)), rng.uniform(15, 60), None,
                    round(rng.uniform(5, 20) * 2) / 2, ["PUBLIC", "WORKPLACE"], ["AC_L2"])
    out.sort(key=lambda s: (s["arrival"], s["vehicle"]["vehicle_id"]))
    return out


def simulate(rng: random.Random, v: dict[str, Any], c: dict[str, Any], soc0: float, target: float | None,
             req: float | None, start: datetime, end: datetime, derate: float) -> tuple[float, float, float]:
    """1-minute uncontrolled charging: returns (metered kWh, peak kW, SOC at end)."""
    dc = c["type"] == "DC_FAST"
    eff = rng.uniform(0.92, 0.95) if dc else rng.uniform(0.87, 0.92)
    supply = rng.uniform(0.97, 1.0) if dc else rng.uniform(0.95, 1.0)
    cold = dc and rng.random() < 0.12
    curve = [(p["soc_pct"], p["fraction"]) for p in v["taper_curve"]]
    basis = max(v["max_dc_kw"], v["max_ac_kw"])
    rate = v["max_dc_kw"] if dc else v["max_ac_kw"]
    soc, energy, peak = soc0, 0.0, 0.0
    for minute in range(int((end - start).total_seconds() // 60)):
        if soc >= 100 or (target is not None and soc >= target) or (req is not None and energy >= req):
            break
        acc = taper(curve, soc) * basis * (0.7 if cold and minute < 20 else 1.0)
        p = min(c["max_power_kw"] * supply * derate, rate, acc)
        step = p / 60
        if req is not None:
            step = min(step, req - energy)
        energy += step
        soc += step * eff / v["battery_kwh"] * 100
        peak = max(peak, p)
    return energy, peak, soc


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    tz = ZoneInfo(SITE_TZ)
    site = build_site(rng, anchor, tz)
    chargers = build_chargers()
    by_id = {c["charger_id"]: c for c in chargers}
    vehicles = build_vehicles(rng)

    # Seed charger faults.
    def pick(pool: list[str], used: set[str]) -> str:
        cid = rng.choice([p for p in pool if p not in used])
        used.add(cid)
        return cid

    used: set[str] = set()
    depot_ac = [f"CHG-F{i:02d}" for i in range(1, 11)]
    work_ac = [f"CHG-W{i:02d}" for i in range(1, 21)]
    faults = {
        pick(depot_ac, used): "REPORTED_FAULT", pick(work_ac, used): "REPORTED_FAULT",
        pick(depot_ac, used): "SILENT_NO_OUTPUT", pick(work_ac, used): "SILENT_NO_OUTPUT",
        pick([f"CHG-F{i}" for i in range(11, 15)], used): "DERATED", pick(work_ac, used): "DERATED",
        pick(work_ac, used): "COMMS_LOSS",
    }
    reported_at = {cid: anchor - timedelta(hours=rng.uniform(4, 30)) for cid, f in faults.items() if f == "REPORTED_FAULT"}
    comms_lost_at = {cid: anchor - timedelta(hours=rng.uniform(3, 9)) for cid, f in faults.items() if f == "COMMS_LOSS"}
    for cid, f in faults.items():
        by_id[cid]["synthetic_fault"] = f

    days_back = math.ceil(count / 55) + 2
    while True:
        cands = candidate_sessions(rng, vehicles, anchor, tz, days_back)
        busy: dict[str, datetime] = {}
        assigned = []
        for s in cands:
            v = s["vehicle"]
            arr = s["arrival"]
            if s["priority"] == "FLEET":
                actual = s["expected_departure"] + timedelta(minutes=rng.uniform(-15, 10))
            else:
                actual = s["expected_departure"] + timedelta(minutes=rng.gauss(0, 15))
            actual = max(actual, arr + timedelta(minutes=12))
            chosen = None
            for zone in s["zones"]:
                opts = []
                for c in chargers:
                    cid = c["charger_id"]
                    if c["zone"] != zone or c["type"] not in s["types"] or c["connector"] not in v["connectors"]:
                        continue
                    if c["type"] == "DC_FAST" and v["max_dc_kw"] <= 0:
                        continue
                    if busy.get(cid, arr - timedelta(days=1)) > arr:
                        continue
                    if cid in reported_at and arr >= reported_at[cid] and not (arr > anchor and s["priority"] == "FLEET"):
                        continue
                    if cid in comms_lost_at and comms_lost_at[cid] <= arr <= anchor:
                        continue
                    opts.append(c)
                if opts:
                    nacs = [c for c in opts if c["connector"] == "NACS"]
                    chosen = rng.choice(nacs) if nacs and rng.random() < 0.6 else rng.choice(opts)
                    break
            if chosen is None:
                continue
            busy[chosen["charger_id"]] = max(s["expected_departure"], actual)
            s["charger"] = chosen
            s["actual"] = actual
            assigned.append(s)
        window = [s for s in assigned if s["arrival"] <= anchor + timedelta(hours=FUTURE_HOURS)]
        if len(window) >= count:
            break
        days_back += 3
    sessions = window[-count:]

    for s in sessions:
        if s["actual"] <= anchor:
            s["status"] = "COMPLETED"
        elif s["arrival"] <= anchor:
            s["status"] = "PLUGGED_IN"
            s["expected_departure"] = max(s["expected_departure"], s["actual"])
        else:
            s["status"] = "PLANNED"

    # Fault onsets anchored to each charger's own completed history.
    completed_on: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sessions:
        if s["status"] == "COMPLETED":
            completed_on[s["charger"]["charger_id"]].append(s)
    silent_from: dict[str, datetime] = {}
    derate_from: dict[str, tuple[datetime, float]] = {}
    dead_reported: set[int] = set()
    for cid, f in faults.items():
        hist = completed_on.get(cid, [])
        if f == "SILENT_NO_OUTPUT" and hist:
            k = min(len(hist), rng.randint(3, 5))
            silent_from[cid] = hist[-k]["arrival"] - timedelta(minutes=1)
        elif f == "DERATED" and hist:
            k = min(len(hist), rng.randint(5, 7))
            derate_from[cid] = (hist[-k]["arrival"] - timedelta(minutes=1), rng.uniform(0.42, 0.55))
        elif f == "REPORTED_FAULT":
            for s in [x for x in hist if x["arrival"] < reported_at[cid]][-2:]:
                dead_reported.add(id(s))

    out = []
    tx = 100_000
    for i, s in enumerate(sessions):
        v, c = s["vehicle"], s["charger"]
        cid = c["charger_id"]
        status = s["status"]
        derate = 1.0
        dead = False
        affected = False
        if cid in silent_from and s["arrival"] >= silent_from[cid]:
            dead = affected = True
        if id(s) in dead_reported:
            dead = affected = True
        if cid in derate_from and s["arrival"] >= derate_from[cid][0]:
            derate = derate_from[cid][1]
            affected = True
        rec = {"session_id": f"SES-{i + 1:06d}", "vehicle_id": v["vehicle_id"], "charger_id": cid, "connector_id": 1,
               "priority": s["priority"], "status": status, "arrival": iso_utc(s["arrival"]),
               "expected_departure": iso_utc(s["expected_departure"]), "actual_departure": None,
               "soc_arrival_pct": s["soc"], "target_soc_pct": s["target"], "energy_requested_kwh": s["req"],
               "energy_delivered_kwh": None, "peak_power_kw": None, "stop_reason": None, "ocpp_transaction_id": None,
               "synthetic_fault_affected": affected}
        if status == "COMPLETED":
            tx += 1
            rec["ocpp_transaction_id"] = tx
            actual = s["actual"]
            noise_dead = not affected and rng.random() < 0.02
            if dead or noise_dead:
                actual = min(actual, s["arrival"] + timedelta(minutes=rng.uniform(10, 40)))
                rec.update(energy_delivered_kwh=0.0, peak_power_kw=0.0,
                           stop_reason="EVDisconnected" if dead else rng.choice(["Other", "EVDisconnected"]))
            else:
                e, peak, _ = simulate(rng, v, c, s["soc"], s["target"], s["req"], s["arrival"], actual, derate)
                rec.update(energy_delivered_kwh=round(e, 2), peak_power_kw=round(peak, 2),
                           stop_reason=rng.choices(["EVDisconnected", "Local", "Remote"], weights=[85, 10, 5], k=1)[0])
            rec["actual_departure"] = iso_utc(actual)
        elif status == "PLUGGED_IN":
            tx += 1
            rec["ocpp_transaction_id"] = tx
            if dead:
                rec.update(energy_delivered_kwh=0.0, peak_power_kw=0.0)
            else:
                e, peak, _ = simulate(rng, v, c, s["soc"], s["target"], s["req"], s["arrival"], anchor, derate * 0.6)
                rec.update(energy_delivered_kwh=round(e, 2), peak_power_kw=round(peak, 2))
        out.append(rec)

    plugged = {r["charger_id"] for r in out if r["status"] == "PLUGGED_IN"}
    for c in chargers:
        cid = c["charger_id"]
        c["last_heartbeat"] = iso_utc(anchor - timedelta(seconds=rng.randint(5, 290)))
        if cid in plugged:
            c["ocpp_status"] = "Charging"
        if c["synthetic_fault"] == "REPORTED_FAULT":
            c["ocpp_status"] = "Faulted"
            c["error_code"] = rng.choice(FAULT_ERROR_CODES)
        elif c["synthetic_fault"] == "COMMS_LOSS":
            c["last_heartbeat"] = iso_utc(comms_lost_at[cid])
    return {"site": site, "chargers": chargers, "vehicles": vehicles, "sessions": out}


def validate(body: dict[str, Any]) -> None:
    chargers = {c["charger_id"]: c for c in body["chargers"]}
    vehicles = {v["vehicle_id"]: v for v in body["vehicles"]}
    circuits = {c["circuit_id"]: c for c in body["site"]["circuits"]}
    if len(circuits) != len(body["site"]["circuits"]):
        raise AssertionError("duplicate circuit_id")
    for c in body["chargers"]:
        circ = circuits.get(c["circuit_id"])
        if circ is None:
            raise AssertionError(f"{c['charger_id']}: unknown circuit {c['circuit_id']}")
        if circ["zone"] != c["zone"]:
            raise AssertionError(f"{c['charger_id']}: circuit {circ['circuit_id']} is in another zone")
        cap = circuit_limit_kw(circ["voltage_v"], circ["phases"], circ["breaker_a"])
        if c["max_power_kw"] > cap:
            raise AssertionError(f"{c['charger_id']}: single charger exceeds its circuit capacity")
    for cid, circ in circuits.items():
        nameplate = sum(c["max_power_kw"] for c in body["chargers"] if c["circuit_id"] == cid)
        if nameplate <= 0:
            raise AssertionError(f"{cid}: no chargers on this circuit")
        if nameplate <= circuit_limit_kw(circ["voltage_v"], circ["phases"], circ["breaker_a"]):
            raise AssertionError(f"{cid}: not oversubscribed, so load management would be pointless")
    ids: set[str] = set()
    last_end: dict[str, str] = {}
    for s in sorted(body["sessions"], key=lambda x: x["arrival"]):
        if s["session_id"] in ids:
            raise AssertionError(f"duplicate session {s['session_id']}")
        ids.add(s["session_id"])
        c, v = chargers.get(s["charger_id"]), vehicles.get(s["vehicle_id"])
        if c is None or v is None:
            raise AssertionError(f"{s['session_id']}: unknown charger or vehicle")
        if c["connector"] not in v["connectors"]:
            raise AssertionError(f"{s['session_id']}: connector mismatch")
        if s["expected_departure"] <= s["arrival"]:
            raise AssertionError(f"{s['session_id']}: departure before arrival")
        if (s["target_soc_pct"] is None) == (s["energy_requested_kwh"] is None):
            raise AssertionError(f"{s['session_id']}: exactly one of target SOC or requested energy")
        if s["charger_id"] in last_end and s["arrival"] < last_end[s["charger_id"]]:
            raise AssertionError(f"{s['session_id']}: overlaps on {s['charger_id']}")
        last_end[s["charger_id"]] = max(s["actual_departure"] or s["expected_departure"], s["expected_departure"])
    if len(body["site"]["base_load_kw"]["weekday"]) != 96 or len(body["site"]["solar"]["forecast_kw"]) != 96:
        raise AssertionError("profiles must have 96 quarter-hour values")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "ev_charging_site", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["sessions"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "site_timezone": SITE_TZ, "charger_count": len(body["chargers"]),
                         "vehicle_count": len(body["vehicles"]),
                         "notes": "Fictional site, vehicles and models. Tariff, demand charge, taper curves and "
                                  "solar forecast are illustrative."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    status: dict[str, int] = defaultdict(int)
    prio: dict[str, int] = defaultdict(int)
    for s in payload["sessions"]:
        status[s["status"]] += 1
        prio[s["priority"]] += 1
    faults = {c["charger_id"]: c["synthetic_fault"] for c in payload["chargers"] if c["synthetic_fault"] != "NONE"}
    affected = sum(1 for s in payload["sessions"] if s["synthetic_fault_affected"])
    circuits = []
    for circ in payload["site"]["circuits"]:
        nameplate = sum(c["max_power_kw"] for c in payload["chargers"] if c["circuit_id"] == circ["circuit_id"])
        cap = circuit_limit_kw(circ["voltage_v"], circ["phases"], circ["breaker_a"])
        circuits.append(f"{circ['circuit_id']} {nameplate:.0f}/{cap:.0f} kW")
    return [f"sessions by status: {dict(sorted(status.items()))}", f"by priority: {dict(sorted(prio.items()))}",
            f"seeded charger faults: {faults}", f"fault-affected sessions: {affected}",
            "circuit nameplate/continuous capacity: " + ", ".join(circuits)]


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
