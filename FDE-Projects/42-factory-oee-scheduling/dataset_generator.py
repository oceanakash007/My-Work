#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``production_orders.json`` for the Factory OEE & Changeover
Sequencing service.

Sections
--------
* ``plant``: shift pattern, calendar minutes, JIPM world-class benchmarks,
  cost rates and the planning conventions (minimum campaign, colour resets).
* ``work_centres``: the three work centres of the plant.
* ``lines``: six production lines, each with its work centre, nameplate rate,
  shift pattern, conversion cost per minute and the tooling families it takes.
* ``products``: 24 finished goods with colour and colour darkness, allergen,
  material grade, tooling family, per-line ideal cycle time in seconds,
  scrap rate, quality specification, minimum campaign size, work-in-progress
  stability limit and contribution margin.
* ``changeover_matrix``: a full sequence-dependent from-product to-product
  matrix in minutes (plus a ``__START__`` row for a cold line). Deliberately
  asymmetric: light to dark is a flush, dark to light is a full clean, and
  leaving an allergen behind forces a validated wash-down.
* ``tooling``: dies and mould sets with the lines they fit, their maintenance
  interval, minutes run since the last service and their maintenance window.
* ``operators``: certified operators by line, skill level and shift, with
  rest days.
* ``materials``: packaging and ingredient grades with supplier, lead time,
  on-hand units, first availability date and inbound receipts.
* ``production_events``: the last 14 days of shift-level events per line
  (run, planned stop, unplanned stop with a reason code, minor stop, reduced
  speed, changeover, start-up) with good and scrapped unit counts. The events
  of a shift tile the 480-minute shift exactly, with no gaps and no overlaps.
* ``shift_plans``: one plan row per line, date and shift with the planned unit
  target and the crew, labelled with ``synthetic_scenario``.
* ``production_orders``: the 500 order-book records (the record set) with
  product, quantity, release time, due date, priority, penalty clause and
  ``synthetic_scenario``.

Seeded scenarios (``synthetic_scenario``): CLEAN, CHANGEOVER_HEAVY,
ALLERGEN_SEQUENCE, TOOLING_CONFLICT, MATERIAL_SHORTAGE, OPERATOR_SKILL_GAP,
SPEED_LOSS, QUALITY_SPIRAL, LATE_RISK, MICRO_STOPS, BOTTLENECK_STARVED
(ground truth for tests; the service never reads these fields).

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "production_orders.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 42_2026
SCHEMA_VERSION = "1.0.0"

HISTORY_DAYS = 14
SHIFT_MINUTES = 480
SHIFTS = (("A", 6), ("B", 14), ("C", 22))
PLANNING_HORIZON_DAYS = 7

# JIPM / Nakajima world-class benchmarks for discrete and process manufacturing.
WORLD_CLASS = {"availability": 0.90, "performance": 0.95, "quality": 0.999, "oee": 0.85}

WORK_CENTRES = [
    ("WC-A", "Hot Fill", "Jacketed kettles and hot-fill jar lines"),
    ("WC-B", "Cold Fill", "Carbonated and still cold-fill bottle and can lines"),
    ("WC-C", "Dry Pack", "Vertical form-fill-seal bagging and bar wrapping"),
]

# line_id, work centre, name, nameplate units/hour, shifts operated, conversion cost per minute
LINES = [
    ("LN-01", "WC-A", "Hot-Fill Line Alpha", 1200, ("A", "B", "C"), 3.40),
    ("LN-02", "WC-A", "Hot-Fill Line Bravo", 900, ("A", "B"), 2.95),
    ("LN-03", "WC-B", "Cold-Fill Line Charlie", 2300, ("A", "B", "C"), 3.80),
    ("LN-04", "WC-B", "Cold-Fill Line Delta", 1700, ("A", "B"), 3.10),
    ("LN-05", "WC-C", "Dry-Pack Line Echo", 760, ("A", "B", "C"), 2.60),
    ("LN-06", "WC-C", "Dry-Pack Line Foxtrot", 600, ("A", "B"), 2.35),
]

# product_id, name, family, colour, darkness 1-10, allergen, material grade,
# tooling family, base ideal cycle time (s) on the primary line, eligible lines, role
PRODUCTS = [
    ("PRD-01", "Still Water 500ml", "BEVERAGE", "CLEAR", 1, None, "PET-CLEAR", "BOT-500", 1.6, ("LN-03", "LN-04"), "NORMAL"),
    ("PRD-02", "Lemon Sparkling 500ml", "BEVERAGE", "PALE_YELLOW", 2, None, "PET-CLEAR", "BOT-500", 1.8, ("LN-03", "LN-04"), "NORMAL"),
    ("PRD-03", "Apple Juice 1L", "BEVERAGE", "AMBER", 4, None, "PET-AMBER", "BOT-1000", 2.4, ("LN-03", "LN-04"), "NORMAL"),
    ("PRD-04", "Iced Tea 1L", "BEVERAGE", "TEA_BROWN", 6, None, "PET-AMBER", "BOT-1000", 2.6, ("LN-03", "LN-04"), "MICRO"),
    ("PRD-05", "Cola 330ml", "BEVERAGE", "DARK_BROWN", 9, None, "PET-DARK", "CAN-330", 1.4, ("LN-03",), "TOOL_SCARCE"),
    ("PRD-06", "Cold Brew Latte 250ml", "BEVERAGE", "NEAR_BLACK", 10, "MILK", "PET-DARK", "CAN-330", 1.9, ("LN-03", "LN-04"), "ALLERGEN"),
    ("PRD-07", "Orange Nectar 1L", "BEVERAGE", "ORANGE", 5, None, "PET-AMBER", "BOT-1000", 2.2, ("LN-03", "LN-04"), "SPEED"),
    ("PRD-08", "Cucumber Tonic 330ml", "BEVERAGE", "PALE_GREEN", 3, None, "PET-CLEAR", "BOT-330", 2.1, ("LN-03", "LN-04"), "NORMAL"),
    ("PRD-09", "Mayonnaise 400g", "SAUCE", "IVORY", 2, "EGG", "GLASS-400", "JAR-400", 3.2, ("LN-01", "LN-02"), "ALLERGEN"),
    ("PRD-10", "Garlic Aioli 250g", "SAUCE", "CREAM", 2, "EGG", "GLASS-250", "JAR-250", 3.6, ("LN-01", "LN-02"), "SKILL"),
    ("PRD-11", "Tomato Ketchup 500g", "SAUCE", "RED", 7, None, "GLASS-500", "JAR-500", 2.8, ("LN-01", "LN-02"), "NORMAL"),
    ("PRD-12", "Chilli Sauce 250g", "SAUCE", "DEEP_RED", 8, None, "GLASS-250", "JAR-250", 3.4, ("LN-01", "LN-02"), "SKILL"),
    ("PRD-13", "Barbecue Sauce 500g", "SAUCE", "DARK_BROWN", 9, "SOY", "GLASS-500", "JAR-500", 3.0, ("LN-01", "LN-02"), "ALLERGEN"),
    ("PRD-14", "Mustard 250g", "SAUCE", "YELLOW", 3, None, "GLASS-250", "JAR-250", 3.3, ("LN-01", "LN-02"), "NORMAL"),
    ("PRD-15", "Basil Pesto 190g", "SAUCE", "GREEN", 5, "MILK", "GLASS-190", "JAR-190", 4.1, ("LN-01", "LN-02"), "MATERIAL"),
    ("PRD-16", "Caramel Topping 320g", "SAUCE", "CARAMEL", 7, None, "GLASS-320", "JAR-320", 3.8, ("LN-01", "LN-02"), "QUALITY"),
    ("PRD-17", "Salted Crisps 150g", "SNACK", "PALE_GOLD", 2, None, "FILM-MATT", "BAG-150", 5.0, ("LN-05", "LN-06"), "NORMAL"),
    ("PRD-18", "Paprika Crisps 150g", "SNACK", "PAPRIKA_RED", 6, None, "FILM-MATT", "BAG-150", 5.2, ("LN-05", "LN-06"), "MICRO"),
    ("PRD-19", "Peanut Brittle 120g", "CONFECTION", "AMBER", 4, "PEANUT", "FILM-GLOSS", "BAG-120", 6.4, ("LN-05", "LN-06"), "ALLERGEN"),
    ("PRD-20", "Dark Chocolate Bar 90g", "CONFECTION", "NEAR_BLACK", 10, "MILK", "FOIL-DARK", "BAR-90", 4.6, ("LN-05", "LN-06"), "QUALITY"),
    ("PRD-21", "Milk Chocolate Bar 90g", "CONFECTION", "MILK_BROWN", 7, "MILK", "FOIL-DARK", "BAR-90", 4.4, ("LN-05", "LN-06"), "HEAVY_CHANGE"),
    ("PRD-22", "Oat Biscuits 200g", "SNACK", "GOLDEN", 3, "GLUTEN", "FILM-MATT", "BAG-200", 5.6, ("LN-05",), "TOOL_SCARCE"),
    ("PRD-23", "Rice Crackers 100g", "SNACK", "OFF_WHITE", 1, None, "FILM-GLOSS", "BAG-120", 5.8, ("LN-05", "LN-06"), "SPEED"),
    ("PRD-24", "Liquorice Twists 180g", "CONFECTION", "NEAR_BLACK", 10, "GLUTEN", "FILM-GLOSS", "BAG-200", 6.0, ("LN-05", "LN-06"), "HEAVY_CHANGE"),
]

ROLE_SCENARIO = {
    "NORMAL": "CLEAN",
    "MICRO": "MICRO_STOPS",
    "TOOL_SCARCE": "TOOLING_CONFLICT",
    "ALLERGEN": "ALLERGEN_SEQUENCE",
    "SPEED": "SPEED_LOSS",
    "SKILL": "OPERATOR_SKILL_GAP",
    "QUALITY": "QUALITY_SPIRAL",
    "HEAVY_CHANGE": "CHANGEOVER_HEAVY",
    "MATERIAL": "MATERIAL_SHORTAGE",
}

# Grades whose supply arrives after the planning horizon opens.
LATE_GRADES = {"GLASS-190": 5}
# Tooling families the plant owns exactly one die for, so the die serialises across lines.
SINGLE_DIE_FAMILIES = ("CAN-330", "BAG-200")
# Shift calendar: nights are not worked at the weekend, afternoons not on Sundays.
SHIFT_EXCLUDED_WEEKDAYS = {"A": [], "B": [6], "C": [5, 6]}

STOP_REASONS = [
    ("MECHANICAL_FAILURE", 0.26), ("ELECTRICAL_FAULT", 0.12), ("FILLER_JAM", 0.18),
    ("LABELLER_FAULT", 0.12), ("SEALER_TEMPERATURE", 0.10), ("CAPPER_MISFEED", 0.10),
    ("CIP_OVERRUN", 0.07), ("UTILITY_LOSS", 0.05),
]
MINOR_REASONS = ["PACK_MISFEED", "SENSOR_BLOCKED", "CARTON_JAM", "WEB_SPLICE", "REJECT_GATE"]
CUSTOMERS = [
    "Northwind Grocers", "Harbour Foods", "Alpine Retail Group", "Meridian Wholesale",
    "Blue Lantern Markets", "Copper Creek Stores", "Driftwood Distribution", "Evergreen Convenience",
    "Fairweather Supermarkets", "Granite Bay Trading", "Halcyon Food Service", "Ironbridge Cash & Carry",
]
SUPPLIERS = [
    "Lakeside Packaging Ltd", "Castleford Resins", "Nordfjord Glassworks", "Pennine Films",
    "Riverbend Foils", "Saltmarsh Containers",
]
FIRST_NAMES = ["Ana", "Bilal", "Carys", "Dmitri", "Elif", "Farai", "Greta", "Hiroshi", "Ines", "Jonas",
               "Kaisa", "Lucia", "Mateo", "Nadia", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tomas",
               "Ulla", "Viktor", "Wen", "Xiomara", "Yusuf", "Zara", "Aled", "Bruna", "Cato", "Dilara",
               "Eero", "Frida", "Gaspar", "Hanne", "Idris", "Janka"]
LAST_NAMES = ["Abara", "Brecht", "Costa", "Dahl", "Eriksen", "Fontana", "Gudmund", "Haveli", "Ivens",
              "Jaksic", "Kovac", "Lindqvist", "Moreau", "Nurmi", "Okafor", "Pereira", "Quill", "Rask",
              "Soriano", "Tanaka", "Uvarov", "Vidal", "Weiss", "Xavier", "Ybarra", "Zoric", "Arlen",
              "Benko", "Carrow", "Demir", "Ekstrom", "Falk", "Gallas", "Hollis", "Imrie", "Janus"]


def _product_index() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pid, name, family, colour, dark, allergen, grade, tooling, ict, lines, role in PRODUCTS:
        out[pid] = {"product_id": pid, "name": name, "family": family, "colour": colour,
                    "colour_darkness": dark, "allergen": allergen, "material_grade": grade,
                    "tooling_family": tooling, "base_cycle_time_seconds": ict, "lines": list(lines),
                    "role": role}
    return out


PIDX = _product_index()


# --------------------------------------------------------------------------- #
# Sequence-dependent changeover matrix                                        #
# --------------------------------------------------------------------------- #
def changeover_entry(a: dict[str, Any] | None, b: dict[str, Any]) -> dict[str, Any]:
    """One cell of the asymmetric sequence-dependent setup matrix, in minutes.

    SMED decomposition: a base setup, a die/mould change, a material purge, a
    family change, the colour transition and the allergen rule.  The colour
    term is the asymmetric one (a flush going light to dark, a full strip-down
    clean going dark to light) and leaving an allergen behind forces a
    validated wash-down with a protein swab before the next product.
    """
    if a is not None and a["product_id"] == b["product_id"]:
        return {"minutes": 0, "reasons": [], "washdown": False, "colour_reset": False}
    reasons: list[str] = []
    if a is None:
        minutes = 20.0
        reasons.append("COLD_START_SETUP")
        reasons.append("TOOLING_CHANGE")
        minutes += 10.0
        key = f"__START__>{b['product_id']}"
        washdown = False
        colour_reset = False
    else:
        minutes = 12.0
        reasons.append("BASE_SETUP")
        washdown = a["allergen"] is not None and b["allergen"] != a["allergen"]
        if a["tooling_family"] != b["tooling_family"]:
            minutes += 10.0
            reasons.append("TOOLING_CHANGE")
        if a["material_grade"] != b["material_grade"]:
            minutes += 6.0
            reasons.append("MATERIAL_PURGE")
        if a["family"] != b["family"]:
            minutes += 5.0
            reasons.append("FAMILY_CHANGE")
        colour_reset = False
        if washdown:
            # A full validated wash-down also clears the colour, so no colour term.
            minutes += 90.0
            reasons.append("ALLERGEN_WASHDOWN")
        else:
            delta = b["colour_darkness"] - a["colour_darkness"]
            if delta >= 0:
                minutes += 4.0 + 1.5 * delta
                reasons.append("COLOUR_LIGHT_TO_DARK")
            else:
                minutes += 35.0 + 4.0 * (-delta)
                colour_reset = True
                reasons.append("COLOUR_DARK_TO_LIGHT_FULL_CLEAN")
        if b["allergen"] is not None and b["allergen"] != a["allergen"]:
            minutes += 8.0
            reasons.append("ALLERGEN_INTRODUCTION")
        key = f"{a['product_id']}>{b['product_id']}"
    jitter = (int(hashlib.sha256(key.encode()).hexdigest()[:6], 16) % 7) - 3
    minutes = max(5.0, minutes + jitter)
    return {"minutes": int(round(minutes)), "reasons": reasons, "washdown": washdown,
            "colour_reset": colour_reset}


def build_matrix() -> dict[str, dict[str, dict[str, Any]]]:
    matrix: dict[str, dict[str, dict[str, Any]]] = {"__START__": {}}
    for b in PIDX.values():
        matrix["__START__"][b["product_id"]] = changeover_entry(None, b)
    for a in PIDX.values():
        row: dict[str, dict[str, Any]] = {}
        for b in PIDX.values():
            row[b["product_id"]] = changeover_entry(a, b)
        matrix[a["product_id"]] = row
    return matrix


# --------------------------------------------------------------------------- #
# Lookup sections                                                             #
# --------------------------------------------------------------------------- #
def build_products(rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    for pid, name, family, colour, dark, allergen, grade, tooling, ict, lines, role in PRODUCTS:
        cycle = {}
        for i, line in enumerate(lines):
            cycle[line] = round(ict * (1.0 if i == 0 else 1.25 + 0.05 * i), 3)
        scrap = {"QUALITY": 0.090, "MATERIAL": 0.015}.get(role, 0.012)
        if role == "QUALITY":
            scrap = round(rng.uniform(0.105, 0.135), 4)
        else:
            scrap = round(rng.uniform(0.006, 0.018), 4)
        speed = round(rng.uniform(0.70, 0.76), 3) if role == "SPEED" else round(rng.uniform(0.950, 0.985), 3)
        minor_rate = round(rng.uniform(9.0, 12.0), 2) if role == "MICRO" else round(rng.uniform(1.0, 2.2), 2)
        skill = 3 if role == "SKILL" else (2 if allergen else 1)
        rows.append({
            "product_id": pid, "name": name, "family": family, "colour": colour,
            "colour_darkness": dark, "allergen": allergen, "material_grade": grade,
            "tooling_family": tooling, "ideal_cycle_time_seconds_by_line": cycle,
            "eligible_lines": list(lines),
            "nominal_speed_factor": speed,
            "base_scrap_rate": scrap,
            "startup_scrap_rate": round(min(0.45, scrap * rng.uniform(7.0, 11.0)), 4),
            "minor_stops_per_run_hour": minor_rate,
            "required_skill_level": skill,
            "quality_spec": {"attribute": "fill_weight_g" if family == "SAUCE" else
                             ("fill_volume_ml" if family == "BEVERAGE" else "net_weight_g"),
                             "target": round(rng.uniform(90, 520), 1),
                             "lower_spec_limit_pct": -2.0, "upper_spec_limit_pct": 3.0},
            "min_campaign_units": int(round(1800 / ict / 10) * 10) * 2,
            "wip_stability_hours": 24 if family == "SAUCE" else (36 if family == "BEVERAGE" else 72),
            "contribution_margin_per_unit": str(dec(rng.uniform(0.18, 1.45))),
            "synthetic_role": role,
        })
    return rows


def build_tooling(rng: random.Random, anchor: datetime) -> list[dict[str, Any]]:
    families: dict[str, set[str]] = {}
    for p in PIDX.values():
        families.setdefault(p["tooling_family"], set()).update(p["lines"])
    dies = []
    n = 0
    for family in sorted(families):
        count = 1 if family in SINGLE_DIE_FAMILIES else 2
        for k in range(count):
            n += 1
            interval = rng.choice([2400, 2880, 3600])
            window_start = None
            window_end = None
            if family in SINGLE_DIE_FAMILIES or rng.random() < 0.25:
                offset_h = rng.randint(18, 24 * PLANNING_HORIZON_DAYS - 10)
                window_start = anchor + timedelta(hours=offset_h)
                window_end = window_start + timedelta(minutes=rng.choice([90, 120, 180]))
            dies.append({
                "die_id": f"DIE-{n:03d}",
                "tooling_family": family,
                "description": f"{family} tool set {k + 1}",
                "compatible_lines": sorted(families[family]),
                "maintenance_interval_minutes": interval,
                "minutes_since_maintenance": rng.randint(200, interval - 400),
                "maintenance_window_start_utc": iso_utc(window_start) if window_start else None,
                "maintenance_window_end_utc": iso_utc(window_end) if window_end else None,
                "status": "AVAILABLE",
            })
    return dies


def build_operators(rng: random.Random) -> list[dict[str, Any]]:
    operators = []
    n = 0
    for shift, _ in SHIFTS:
        for li, line in enumerate(LINES):
            for slot in range(2):
                n += 1
                first = FIRST_NAMES[(n * 7) % len(FIRST_NAMES)]
                last = LAST_NAMES[(n * 11) % len(LAST_NAMES)]
                primary = line[0]
                neighbour = LINES[(li + 1) % len(LINES)][0]
                level = 2
                if shift == "A" and primary in ("LN-01", "LN-02"):
                    level = 3
                certs = {primary: level, neighbour: 1}
                operators.append({
                    "operator_id": f"OP-{n:03d}",
                    "name": f"{first} {last}",
                    "shift": shift,
                    "certified_lines": certs,
                    "rest_weekdays": [5] if slot == 0 else [6],
                    "allergen_handling_certified": level >= 2,
                })
    rng.shuffle(operators)
    operators.sort(key=lambda o: o["operator_id"])
    return operators


def build_materials(rng: random.Random, anchor: datetime) -> list[dict[str, Any]]:
    grades = sorted({p["material_grade"] for p in PIDX.values()})
    rows = []
    for i, grade in enumerate(grades):
        late_days = LATE_GRADES.get(grade, 0)
        available = anchor + timedelta(days=late_days)
        rows.append({
            "material_id": f"MAT-{i + 1:02d}",
            "grade": grade,
            "description": f"{grade} converting stock",
            "supplier": SUPPLIERS[i % len(SUPPLIERS)],
            "lead_time_days": rng.randint(3, 21),
            "unit_cost": str(dec(rng.uniform(0.04, 0.38), "0.0001")),
            "on_hand_units": 0 if late_days else rng.randint(400_000, 900_000),
            "available_from_utc": iso_utc(available.replace(minute=0, second=0, microsecond=0)),
            "inbound_receipts": [{"available_from_utc": iso_utc((available + timedelta(days=d))
                                                                .replace(minute=0, second=0, microsecond=0)),
                                  "units": rng.randint(150_000, 400_000)}
                                 for d in (0, 7) if late_days or d == 7],
        })
    return rows


# --------------------------------------------------------------------------- #
# Production events (14 days of shift history)                                #
# --------------------------------------------------------------------------- #
def shift_operated(line: dict[str, Any], shift: str, day: date) -> bool:
    if shift not in line["shifts_operated"]:
        return False
    return day.weekday() not in SHIFT_EXCLUDED_WEEKDAYS.get(shift, [])


def split_evenly(total: int, parts: int) -> list[int]:
    if parts <= 0:
        return []
    base = total // parts
    out = [base] * parts
    for i in range(total - base * parts):
        out[i] += 1
    return out


def build_history(rng: random.Random, anchor: datetime, products: list[dict[str, Any]],
                  matrix: dict[str, dict[str, dict[str, Any]]],
                  operators: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pmap = {p["product_id"]: p for p in products}
    lines = [{"line_id": lid, "work_centre_id": wc, "shifts_operated": sh} for lid, wc, _n, _np, sh, _c in LINES]
    rotation: dict[str, list[str]] = {}
    for line in lines:
        eligible = [p for p in products if line["line_id"] in p["eligible_lines"]]
        # The historical wheel follows the plant's own house rule: allergen-free first,
        # light to dark inside each allergen group, allergens grouped and run last.
        eligible.sort(key=lambda p: (p["allergen"] is not None, p["allergen"] or "",
                                     p["colour_darkness"], p["product_id"]))
        rotation[line["line_id"]] = [p["product_id"] for p in eligible]
    cursor = {line["line_id"]: 0 for line in lines}
    last_product: dict[str, str | None] = {line["line_id"]: None for line in lines}
    events: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    eid = 0
    start_day = anchor.date() - timedelta(days=HISTORY_DAYS)
    for offset in range(HISTORY_DAYS):
        day = start_day + timedelta(days=offset)
        for line in lines:
            lid = line["line_id"]
            for shift, hour in SHIFTS:
                shift_start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(hours=hour)
                shift_id = f"SH-{lid}-{day.strftime('%Y%m%d')}-{shift}"
                if not shift_operated(line, shift, day):
                    eid += 1
                    events.append(_event(eid, lid, line["work_centre_id"], shift_id, day, shift, 1,
                                         shift_start, SHIFT_MINUTES, "PLANNED_STOP", "NOT_SCHEDULED",
                                         None, None, 0, 0))
                    plans.append({"shift_id": shift_id, "line_id": lid, "work_centre_id": line["work_centre_id"],
                                  "shift_date": day.isoformat(), "shift": shift, "operated": False,
                                  "planned_units": 0, "crew": [], "synthetic_scenario": "NOT_SCHEDULED"})
                    continue
                segs, scenario, picked = _build_shift(rng, lid, shift, pmap, matrix, rotation, cursor,
                                                      last_product)
                last_product[lid] = picked[-1]
                seq = 0
                cursor_min = 0
                net_minutes = 0.0
                good = 0
                total = 0
                for seg in segs:
                    seq += 1
                    eid += 1
                    events.append(_event(eid, lid, line["work_centre_id"], shift_id, day, shift, seq,
                                         shift_start + timedelta(minutes=cursor_min), seg["minutes"],
                                         seg["type"], seg.get("reason"), seg.get("product_id"),
                                         seg.get("ict"), seg.get("good", 0), seg.get("scrap", 0)))
                    cursor_min += seg["minutes"]
                    if seg.get("ict") and (seg.get("good", 0) + seg.get("scrap", 0)) > 0:
                        net_minutes += seg["ict"] * (seg["good"] + seg["scrap"]) / 60.0
                        good += seg["good"]
                        total += seg["good"] + seg["scrap"]
                if cursor_min != SHIFT_MINUTES:
                    raise AssertionError(f"{shift_id}: segments sum to {cursor_min}")
                ppt = SHIFT_MINUTES - sum(s["minutes"] for s in segs if s["type"] == "PLANNED_STOP")
                ict_mix = (net_minutes * 60.0 / total) if total else 3.0
                planned_units = int(round(ppt * 60.0 / ict_mix * 0.85 * rng.uniform(0.94, 1.06)))
                crew = [o["operator_id"] for o in operators
                        if o["shift"] == shift and lid in o["certified_lines"]
                        and day.weekday() not in o["rest_weekdays"]][:2]
                plans.append({"shift_id": shift_id, "line_id": lid, "work_centre_id": line["work_centre_id"],
                              "shift_date": day.isoformat(), "shift": shift, "operated": True,
                              "planned_units": planned_units, "crew": crew,
                              "synthetic_scenario": scenario})
    return events, plans


def _event(eid: int, line_id: str, wc: str, shift_id: str, day: date, shift: str, seq: int,
           start: datetime, minutes: int, etype: str, reason: str | None, product_id: str | None,
           ict: float | None, good: int, scrap: int) -> dict[str, Any]:
    return {
        "event_id": f"EVT-{eid:06d}",
        "line_id": line_id,
        "work_centre_id": wc,
        "shift_id": shift_id,
        "shift_date": day.isoformat(),
        "shift": shift,
        "sequence": seq,
        "start_utc": iso_utc(start),
        "end_utc": iso_utc(start + timedelta(minutes=minutes)),
        "duration_minutes": minutes,
        "event_type": etype,
        "reason_code": reason,
        "product_id": product_id,
        "ideal_cycle_time_seconds": ict,
        "good_count": good,
        "scrap_count": scrap,
    }


def _pick_reason(rng: random.Random) -> str:
    roll = rng.random()
    acc = 0.0
    for code, weight in STOP_REASONS:
        acc += weight
        if roll <= acc:
            return code
    return STOP_REASONS[-1][0]


def _build_shift(rng: random.Random, line_id: str, shift: str, pmap: dict[str, dict[str, Any]],
                 matrix: dict[str, dict[str, dict[str, Any]]], rotation: dict[str, list[str]],
                 cursor: dict[str, int], last_product: dict[str, str | None]
                 ) -> tuple[list[dict[str, Any]], str, list[str]]:
    """Build one shift as a contiguous segment list that tiles 480 minutes exactly."""
    order = rotation[line_id]
    # Planned downtime: two short breaks, a meal break, sometimes planned maintenance.
    planned = [("BREAK", 15), ("MEAL_BREAK", 30), ("BREAK", 15)]
    if rng.random() < 0.14:
        planned.append(("PLANNED_MAINTENANCE", rng.choice([30, 45, 60])))
    if rng.random() < 0.05:
        planned.append(("NO_DEMAND", rng.choice([45, 75])))
    planned_total = sum(d for _r, d in planned)
    ppt = SHIFT_MINUTES - planned_total

    intent = rng.choices(["CLEAN", "CHANGEOVER_HEAVY", "BOTTLENECK_STARVED"], weights=[58, 26, 16], k=1)[0]
    # Campaigns normally run across shift boundaries: most shifts continue the line's last product.
    previous = last_product[line_id]
    continuation = previous is not None and intent != "CHANGEOVER_HEAVY" and rng.random() < 0.72
    n_new = 3 if intent == "CHANGEOVER_HEAVY" else rng.choice(
        [0, 0, 1, 1, 2] if not continuation else [0, 0, 0, 1, 1])
    picked: list[str] = [previous] if continuation and previous else []
    if not picked and n_new == 0:
        n_new = 1
    special = {"SPEED", "MICRO", "QUALITY"}
    if picked and pmap[picked[0]]["synthetic_role"] in special:
        n_new = min(n_new, 1)
    for _ in range(n_new):
        pid = order[cursor[line_id] % len(order)]
        cursor[line_id] += 1
        picked.append(pid)
        # A product with a known chronic loss mode owns the shift, so the signature is readable.
        if pmap[pid]["synthetic_role"] in special:
            break
    roles = [pmap[p]["synthetic_role"] for p in picked]
    if "SPEED" in roles:
        scenario = "SPEED_LOSS"
    elif "MICRO" in roles:
        scenario = "MICRO_STOPS"
    elif "QUALITY" in roles:
        scenario = "QUALITY_SPIRAL"
    elif intent == "CHANGEOVER_HEAVY" and len(picked) >= 3:
        scenario = "CHANGEOVER_HEAVY"
    elif intent == "BOTTLENECK_STARVED":
        scenario = "BOTTLENECK_STARVED"
    else:
        scenario = "CLEAN"

    # Changeovers and start-ups straight out of the sequence-dependent matrix.
    prev = last_product[line_id]
    blocks: list[dict[str, Any]] = []
    for pid in picked:
        row = matrix[prev] if prev is not None else matrix["__START__"]
        co = row[pid]["minutes"] if prev != pid else 0
        blocks.append({"pid": pid, "co": min(co, 150), "startup": rng.randint(4, 10) if co else 0})
        prev = pid
    # Unplanned stops.  A clean shift keeps them small; a starved shift loses a long block.
    stops: list[tuple[int, str]] = []
    if scenario == "BOTTLENECK_STARVED":
        stops.append((rng.randint(85, 150), "MATERIAL_STARVATION"))
    if rng.random() < 0.40:
        stops.append((rng.randint(8, 26) if scenario == "CLEAN" else rng.randint(12, 55), _pick_reason(rng)))
    if scenario != "CLEAN" and rng.random() < 0.12:
        stops.append((rng.randint(20, 70), _pick_reason(rng)))
    while True:
        fixed = sum(b["co"] + b["startup"] for b in blocks) + sum(d for d, _r in stops)
        avail = ppt - fixed
        if avail >= 25 * len(blocks):
            break
        if len(stops) > 1:
            stops.pop()
            continue
        if len(blocks) > 1:
            blocks.pop()
            picked = picked[:len(blocks)]
            continue
        if stops:
            stops = [(max(10, ppt - blocks[0]["co"] - blocks[0]["startup"] - 60), stops[0][1])]
            continue
        blocks[0]["co"] = max(0, min(blocks[0]["co"], ppt - 60))
        fixed = blocks[0]["co"] + blocks[0]["startup"]
        avail = ppt - fixed
        break
    if len(blocks) < 3 and scenario == "CHANGEOVER_HEAVY":
        scenario = "CLEAN" if not stops else "BOTTLENECK_STARVED"

    shares = split_evenly(avail, len(blocks))
    target_role = {"SPEED_LOSS": "SPEED", "MICRO_STOPS": "MICRO", "QUALITY_SPIRAL": "QUALITY"}.get(scenario)
    if target_role and len(blocks) > 1:
        idx = next((i for i, b in enumerate(blocks) if pmap[b["pid"]]["synthetic_role"] == target_role), None)
        if idx is not None:
            others = split_evenly(int(avail * 0.20), len(blocks) - 1)
            shares = []
            k = 0
            for i in range(len(blocks)):
                if i == idx:
                    shares.append(avail - sum(others))
                else:
                    shares.append(others[k])
                    k += 1

    segments: list[dict[str, Any]] = []
    for bi, block in enumerate(blocks):
        prod = pmap[block["pid"]]
        ict = prod["ideal_cycle_time_seconds_by_line"][line_id]
        share = shares[bi]
        if block["co"]:
            segments.append({"type": "CHANGEOVER", "minutes": block["co"], "reason": "PRODUCT_CHANGEOVER",
                             "product_id": block["pid"]})
        if block["startup"]:
            su = block["startup"]
            units = int(su * 60.0 / ict * 0.85)
            scrap = int(round(units * prod["startup_scrap_rate"]))
            segments.append({"type": "STARTUP", "minutes": su, "reason": "STARTUP_RAMP",
                             "product_id": block["pid"], "ict": ict, "good": units - scrap, "scrap": scrap})
        if share <= 0:
            continue
        # Split the share into minor stops, reduced-speed running and nominal running.
        role = prod["synthetic_role"]
        n_minor = int(round(prod["minor_stops_per_run_hour"] * share / 60.0))
        n_minor = max(0, min(n_minor, 20 if role == "MICRO" else 4))
        minor_durs = [rng.randint(2, 5) if role == "MICRO" else rng.randint(1, 3) for _ in range(n_minor)]
        while sum(minor_durs) > int(share * 0.45) and minor_durs:
            minor_durs.pop()
        reduced = 0
        if role == "SPEED":
            reduced = int(share * rng.uniform(0.62, 0.80))
        elif rng.random() < 0.35:
            reduced = int(share * rng.uniform(0.04, 0.12))
        run_total = share - sum(minor_durs) - reduced
        if run_total < 5:
            reduced = max(0, reduced - (5 - run_total))
            run_total = share - sum(minor_durs) - reduced
        if run_total < 1:
            minor_durs = []
            reduced = 0
            run_total = share
        scrap_rate = prod["base_scrap_rate"] * (2.2 if role == "QUALITY" else 1.0)
        pieces = split_evenly(run_total, min(4, max(1, 1 + len(minor_durs) // 5)))
        inter: list[dict[str, Any]] = []
        for d in pieces:
            if d <= 0:
                continue
            units = int(d * 60.0 / ict * prod["nominal_speed_factor"])
            sc = int(round(units * scrap_rate))
            inter.append({"type": "RUN", "minutes": d, "reason": None, "product_id": block["pid"],
                          "ict": ict, "good": units - sc, "scrap": sc})
        if reduced > 0:
            factor = rng.uniform(0.52, 0.68)
            units = int(reduced * 60.0 / ict * factor)
            sc = int(round(units * scrap_rate))
            inter.append({"type": "REDUCED_SPEED", "minutes": reduced, "reason": "SPEED_DERATE",
                          "product_id": block["pid"], "ict": ict, "good": units - sc, "scrap": sc})
        for d in minor_durs:
            inter.append({"type": "MINOR_STOP", "minutes": d, "reason": rng.choice(MINOR_REASONS),
                          "product_id": block["pid"]})
        rng.shuffle(inter)
        segments.extend(inter)
    for dur, reason in stops:
        segments.insert(min(len(segments), rng.randint(1, max(1, len(segments)))),
                        {"type": "UNPLANNED_STOP", "minutes": dur, "reason": reason})
    # Interleave planned downtime so breaks fall through the shift.
    for i, (reason, dur) in enumerate(planned):
        pos = int(len(segments) * (i + 1) / (len(planned) + 1))
        segments.insert(pos, {"type": "PLANNED_STOP", "minutes": dur, "reason": reason})
    total = sum(s["minutes"] for s in segments)
    if total != SHIFT_MINUTES:
        # Absorb the integer remainder on the longest run segment and restate its counts.
        runs = [s for s in segments if s["type"] == "RUN"]
        delta = SHIFT_MINUTES - total
        target = max(runs, key=lambda s: s["minutes"]) if runs else segments[0]
        if target["minutes"] + delta < 1:
            segments[0]["minutes"] += delta
        else:
            target["minutes"] += delta
            if target.get("ict"):
                prod = pmap[target["product_id"]]
                units = int(target["minutes"] * 60.0 / target["ict"] * prod["nominal_speed_factor"])
                sc = int(round(units * prod["base_scrap_rate"]
                               * (2.2 if prod["synthetic_role"] == "QUALITY" else 1.0)))
                target["good"], target["scrap"] = units - sc, sc
    return [s for s in segments if s["minutes"] > 0], scenario, picked


# --------------------------------------------------------------------------- #
# Order book                                                                  #
# --------------------------------------------------------------------------- #
def build_orders(rng: random.Random, count: int, anchor: datetime, products: list[dict[str, Any]],
                 materials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pmap = {p["product_id"]: p for p in products}
    grade_available = {m["grade"]: datetime.fromisoformat(m["available_from_utc"].replace("Z", "+00:00"))
                       for m in materials}
    weights = []
    for p in products:
        w = 1.5 if p["family"] == "SAUCE" else 1.0
        if p["synthetic_role"] in ("NORMAL",):
            w *= 1.35
        weights.append(w)
    pids = [p["product_id"] for p in products]
    orders: list[dict[str, Any]] = []
    for i in range(count):
        pid = rng.choices(pids, weights=weights, k=1)[0]
        prod = pmap[pid]
        fastest = prod["eligible_lines"][0]
        ict = prod["ideal_cycle_time_seconds_by_line"][fastest]
        run_minutes = rng.uniform(35, 260) * (1.5 if rng.random() < 0.12 else 1.0)
        quantity = int(round(run_minutes * 60.0 / ict / 10) * 10)
        quantity = max(200, quantity)
        due_days = rng.uniform(1.2, 21.0)
        due = (anchor + timedelta(days=due_days)).replace(minute=0, second=0, microsecond=0)
        role = prod["synthetic_role"]
        scenario = ROLE_SCENARIO[role]
        if prod["material_grade"] in LATE_GRADES:
            scenario = "MATERIAL_SHORTAGE"
        earliest = anchor
        if scenario == "CLEAN" and rng.random() < 0.14:
            scenario = "LATE_RISK"
            quantity = int(round(rng.uniform(300, 460) * 60.0 / ict / 10) * 10)
            due = (anchor + timedelta(hours=rng.randint(8, 22))).replace(minute=0, second=0, microsecond=0)
        if scenario == "CLEAN":
            due = (anchor + timedelta(days=rng.uniform(4.0, 21.0))).replace(minute=0, second=0, microsecond=0)
        priority = rng.choices([1, 2, 3, 4, 5], weights=[6, 14, 40, 26, 14], k=1)[0]
        margin = Decimal(prod["contribution_margin_per_unit"])
        penalty = dec(float(margin) * quantity * rng.uniform(0.004, 0.02) * (6 - priority) / 3)
        orders.append({
            "order_id": f"ORD-{i + 1:05d}",
            "product_id": pid,
            "product_name": prod["name"],
            "customer": CUSTOMERS[rng.randrange(len(CUSTOMERS))],
            "quantity_units": quantity,
            "eligible_lines": list(prod["eligible_lines"]),
            "material_grade": prod["material_grade"],
            "material_available_from_utc": iso_utc(grade_available[prod["material_grade"]]),
            "earliest_start_utc": iso_utc(earliest),
            "due_utc": iso_utc(due),
            "priority": priority,
            "status": "RELEASED" if rng.random() < 0.92 else "FIRM_PLANNED",
            "penalty_per_day_late": str(penalty),
            "penalty_cap": str(dec(float(penalty) * rng.randint(3, 8))),
            "contribution_margin_per_unit": prod["contribution_margin_per_unit"],
            "synthetic_scenario": scenario,
        })
    # Theory-of-constraints loading: each order is loaded on its fastest eligible line.
    load: dict[str, float] = {lid: 0.0 for lid, _wc, _n, _np, _sh, _c in LINES}
    capacity: dict[str, float] = {}
    for lid, _wc, _n, _np, shifts, _c in LINES:
        capacity[lid] = len(shifts) * SHIFT_MINUTES * PLANNING_HORIZON_DAYS
    horizon_end = anchor + timedelta(days=PLANNING_HORIZON_DAYS)
    for o in orders:
        if datetime.fromisoformat(o["due_utc"].replace("Z", "+00:00")) > horizon_end:
            continue
        prod = pmap[o["product_id"]]
        fastest = prod["eligible_lines"][0]
        load[fastest] += o["quantity_units"] * prod["ideal_cycle_time_seconds_by_line"][fastest] / 60.0
    constraint = max(load, key=lambda k: load[k] / capacity[k])
    starved = 0
    for o in orders:
        if starved >= 22:
            break
        if o["synthetic_scenario"] != "CLEAN":
            continue
        prod = pmap[o["product_id"]]
        if prod["eligible_lines"][0] != constraint:
            continue
        due = datetime.fromisoformat(o["due_utc"].replace("Z", "+00:00"))
        if due > anchor + timedelta(days=PLANNING_HORIZON_DAYS * 2):
            continue
        o["synthetic_scenario"] = "BOTTLENECK_STARVED"
        o["earliest_start_utc"] = iso_utc(anchor + timedelta(hours=rng.randint(10, 40)))
        starved += 1
    return orders


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    anchor = anchor.replace(minute=0, second=0, microsecond=0)
    products = build_products(rng)
    matrix = build_matrix()
    tooling = build_tooling(rng, anchor)
    operators = build_operators(rng)
    materials = build_materials(rng, anchor)
    events, plans = build_history(rng, anchor, products, matrix, operators)
    orders = build_orders(rng, count, anchor, products, materials)
    plant = {
        "plant_id": "PLT-NORTHGATE",
        "name": "Northgate Foods Plant",
        "country": "XX",
        "currency": "USD",
        "shift_pattern": [{"shift": s, "start_hour_utc": h, "minutes": SHIFT_MINUTES} for s, h in SHIFTS],
        "calendar_minutes_per_day": 1440,
        "world_class_benchmarks": WORLD_CLASS,
        "planning_horizon_days": PLANNING_HORIZON_DAYS,
        "max_colour_resets_per_line": 2,
        "shift_excluded_weekdays": SHIFT_EXCLUDED_WEEKDAYS,
        "allergen_washdown_minutes": 90,
        "history_days": HISTORY_DAYS,
        "history_start_date": (anchor.date() - timedelta(days=HISTORY_DAYS)).isoformat(),
        "history_end_date": (anchor.date() - timedelta(days=1)).isoformat(),
    }
    lines = [{"line_id": lid, "work_centre_id": wc, "name": name, "nameplate_units_per_hour": np_,
              "shifts_operated": list(sh), "conversion_cost_per_minute": str(dec(cost)),
              "tooling_families": sorted({p["tooling_family"] for p in products if lid in p["eligible_lines"]})}
             for lid, wc, name, np_, sh, cost in LINES]
    work_centres = [{"work_centre_id": w, "name": n, "description": d} for w, n, d in WORK_CENTRES]
    return {"plant": plant, "work_centres": work_centres, "lines": lines, "products": products,
            "changeover_matrix": matrix, "tooling": tooling, "operators": operators,
            "materials": materials, "production_events": events, "shift_plans": plans,
            "production_orders": orders}


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, shift tiling, matrix completeness."""
    line_ids = {line["line_id"] for line in body["lines"]}
    product_ids = {p["product_id"] for p in body["products"]}
    grades = {m["grade"] for m in body["materials"]}
    if len(line_ids) != len(body["lines"]) or len(product_ids) != len(body["products"]):
        raise AssertionError("duplicate line or product id")
    for p in body["products"]:
        if set(p["ideal_cycle_time_seconds_by_line"]) != set(p["eligible_lines"]):
            raise AssertionError(f"{p['product_id']}: cycle times do not match eligible lines")
        if not set(p["eligible_lines"]) <= line_ids:
            raise AssertionError(f"{p['product_id']}: unknown line")
        if p["material_grade"] not in grades:
            raise AssertionError(f"{p['product_id']}: unknown material grade")
        if any(v <= 0 for v in p["ideal_cycle_time_seconds_by_line"].values()):
            raise AssertionError(f"{p['product_id']}: non-positive cycle time")
    matrix = body["changeover_matrix"]
    if set(matrix) != product_ids | {"__START__"}:
        raise AssertionError("changeover matrix rows incomplete")
    asymmetric = 0
    for a in product_ids:
        if set(matrix[a]) != product_ids:
            raise AssertionError(f"changeover row {a} incomplete")
        for b in product_ids:
            if matrix[a][b]["minutes"] < 0:
                raise AssertionError("negative changeover")
            if a != b and matrix[a][b]["minutes"] != matrix[b][a]["minutes"]:
                asymmetric += 1
    if asymmetric < 200:
        raise AssertionError("changeover matrix is not sequence dependent enough")
    families = {d["tooling_family"] for d in body["tooling"]}
    for p in body["products"]:
        if p["tooling_family"] not in families:
            raise AssertionError(f"{p['product_id']}: no die for {p['tooling_family']}")
    shifts: dict[str, list[dict[str, Any]]] = {}
    for e in body["production_events"]:
        if e["line_id"] not in line_ids:
            raise AssertionError("event on unknown line")
        if e["duration_minutes"] <= 0 or e["good_count"] < 0 or e["scrap_count"] < 0:
            raise AssertionError(f"{e['event_id']}: bad duration or counts")
        shifts.setdefault(e["shift_id"], []).append(e)
    for shift_id, evs in shifts.items():
        evs.sort(key=lambda e: e["sequence"])
        if sum(e["duration_minutes"] for e in evs) != SHIFT_MINUTES:
            raise AssertionError(f"{shift_id}: events do not tile the shift")
        for a, b in zip(evs, evs[1:]):
            if a["end_utc"] != b["start_utc"]:
                raise AssertionError(f"{shift_id}: events are not contiguous")
        run = sum(e["duration_minutes"] for e in evs
                  if e["event_type"] in ("RUN", "REDUCED_SPEED", "MINOR_STOP", "STARTUP"))
        net = sum((e["ideal_cycle_time_seconds"] or 0) * (e["good_count"] + e["scrap_count"]) / 60.0
                  for e in evs)
        if net > run + 1e-6:
            raise AssertionError(f"{shift_id}: net operating time exceeds run time")
    plan_ids = {p["shift_id"] for p in body["shift_plans"]}
    if plan_ids != set(shifts):
        raise AssertionError("shift plans and events disagree")
    seen = set()
    for o in body["production_orders"]:
        if o["order_id"] in seen:
            raise AssertionError("duplicate order id")
        seen.add(o["order_id"])
        if o["product_id"] not in product_ids or o["quantity_units"] <= 0:
            raise AssertionError(f"{o['order_id']}: bad product or quantity")
        if not set(o["eligible_lines"]) <= line_ids or not o["eligible_lines"]:
            raise AssertionError(f"{o['order_id']}: bad eligible lines")
        if Decimal(o["penalty_per_day_late"]) < 0:
            raise AssertionError(f"{o['order_id']}: negative penalty")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "production_orders", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["production_orders"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor.replace(minute=0, second=0, microsecond=0)),
                         "history_days": HISTORY_DAYS, "shift_minutes": SHIFT_MINUTES,
                         "currency": "USD",
                         "notes": "Synthetic plant. Minutes are integers, cycle times are seconds per unit, "
                                  "money is USD stored as decimal strings. Fictional customers and suppliers."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    oc: dict[str, int] = {}
    for o in payload["production_orders"]:
        oc[o["synthetic_scenario"]] = oc.get(o["synthetic_scenario"], 0) + 1
    sc: dict[str, int] = {}
    for p in payload["shift_plans"]:
        sc[p["synthetic_scenario"]] = sc.get(p["synthetic_scenario"], 0) + 1
    run = sum(e["duration_minutes"] for e in payload["production_events"]
              if e["event_type"] in ("RUN", "REDUCED_SPEED", "MINOR_STOP", "STARTUP"))
    good = sum(e["good_count"] for e in payload["production_events"])
    return [f"order scenarios: {dict(sorted(oc.items()))}",
            f"shift scenarios: {dict(sorted(sc.items()))}",
            f"events: {len(payload['production_events'])} run_min={run} good_units={good}"]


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
