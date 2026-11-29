#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``yard_inventory.json`` for the Container Terminal Yard Planning &
Crane Sequencing service.

Sections
--------
* ``terminal``: terminal identity, slot pitches (bay/row/tier) and the quay
  with its berths and their chainage along the quay wall.
* ``blocks``: yard blocks with their bay x row x tier geometry, stacking
  height limit, ground-bearing stack mass limit, service aisle, reefer plug
  positions, hazardous-goods permission and out-of-gauge permission, plus the
  metric origin of bay 1 / row 1 so every slot has real coordinates.
* ``quay_cranes``: ship-to-shore cranes with outreach in rows, twin-lift
  capability and twin capacity, rated cycles per hour and berth coverage.
* ``yard_machines``: yard cranes (RTG/RMG, one home block each) and straddle
  carriers (free roaming) with handling times, travel speeds and the highest
  stack each can work.
* ``vessels``: the vessel schedule -- berth, berth window, assigned quay
  cranes, port rotation and the stowage plan bay by bay with its port of
  discharge and slot capacity.
* ``gate``: truck appointment slots with capacity and the target turn time.
* ``ports``: the fictional UN/LOCODE-style port list used by the rotations.
* ``segregation``: the IMO IMDG Code 7.2.4 segregation matrix (illustrative
  subset) with the shore translation of codes 1-4 into minimum slot distances.
* ``rules``: stacking weight tolerance, long-dwell threshold, rehandle depth
  threshold, departure horizon and twin-lift weight ceiling.
* ``cost_model``: per-move costs used to price a plan.
* ``containers``: 500 containers -- the record set. ISO 6346 identification
  with a valid check digit, size/type, gross and tare weight, port of
  discharge, inbound vessel and voyage, current slot, arrival mode, dwell,
  customs hold, reefer set point and plug state, IMO class and UN number, the
  out-of-gauge envelope and the planned departure (vessel, rail or truck with
  its gate appointment).

Seeded scenarios (``synthetic_scenario``): CLEAN, DEEP_REHANDLE,
REEFER_UNPLUGGED, HAZMAT_SEGREGATION_BREACH, OVERWEIGHT_STACK, CUSTOMS_HOLD,
LONG_DWELL, GATE_APPOINTMENT_MISS, OUT_OF_GAUGE, TWIN_LIFT_CANDIDATE
(ground truth for tests). Labels are assigned by injection and then corrected
by a detector pass, so a CLEAN container never satisfies a finding condition.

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

DATASET_FILENAME = "yard_inventory.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 38_2026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Terminal geometry                                                           #
# --------------------------------------------------------------------------- #
BAY_PITCH_M = 6.50          # centre-to-centre along the block (one TEU cell)
ROW_PITCH_M = 2.90          # centre-to-centre across the block
TIER_HEIGHT_M = 2.59        # one 8'6" tier

# block_id, kind, origin_x_m, origin_y_m, bays, rows, max_tiers, aisle,
# max_stack_mass_kg, hazardous_allowed, out_of_gauge_allowed, all_positions_plugged
BLOCKS = [
    ("A1", "DRY", 40.0, 120.0, 6, 4, 4, "AISLE-A", 96_000, False, False, False),
    ("A2", "DRY", 40.0, 160.0, 6, 4, 4, "AISLE-A", 96_000, False, False, False),
    ("A3", "DRY", 120.0, 120.0, 6, 4, 4, "AISLE-B", 96_000, False, False, False),
    ("B1", "DRY", 120.0, 160.0, 6, 4, 5, "AISLE-B", 110_000, False, False, False),
    ("B2", "DRY", 200.0, 120.0, 6, 4, 5, "AISLE-C", 110_000, False, False, False),
    ("R1", "REEFER", 200.0, 165.0, 5, 3, 4, "AISLE-C", 96_000, False, False, True),
    ("R2", "REEFER", 268.0, 120.0, 4, 3, 3, "AISLE-D", 72_000, False, False, True),
    ("H1", "HAZARDOUS", 268.0, 168.0, 6, 3, 2, "AISLE-D", 64_000, True, False, False),
    ("O1", "OUT_OF_GAUGE", 336.0, 120.0, 5, 3, 1, "AISLE-E", 40_000, False, True, False),
]
# Overflow reefer plugs in the first corner of A1 (declared even though the
# generator does not seed reefers there -- the planner may use them).
A1_PLUG_POSITIONS = [[1, 1], [1, 2], [2, 1], [2, 2]]

BERTHS = [
    ("BTH-1", 60.0, 340.0, 16.0),
    ("BTH-2", 400.0, 340.0, 16.5),
    ("BTH-3", 740.0, 300.0, 14.5),
]

# crane_id, berth, outreach_rows, twin_lift, max_twin_weight_kg, rated_cycles_per_hour
QUAY_CRANES = [
    ("QC-01", "BTH-1", 22, True, 50_000, 30),
    ("QC-02", "BTH-1", 22, True, 50_000, 29),
    ("QC-03", "BTH-2", 24, True, 50_000, 32),
    ("QC-04", "BTH-2", 24, False, 0, 28),
    ("QC-05", "BTH-3", 18, True, 45_000, 26),
    ("QC-06", "BTH-3", 18, False, 0, 25),
]

# machine_id, kind, home_block, handling_seconds, travel_m_per_min, max_stack_tier
YARD_MACHINES = [
    ("YC-11", "RTG", "A1", 95, 45.0, 5),
    ("YC-12", "RTG", "A2", 95, 45.0, 5),
    ("YC-13", "RTG", "A3", 95, 45.0, 5),
    ("YC-21", "RMG", "B1", 82, 62.0, 5),
    ("YC-22", "RMG", "B2", 82, 62.0, 5),
    ("YC-31", "RTG", "R1", 98, 45.0, 5),
    ("YC-32", "RTG", "R2", 98, 45.0, 5),
    ("YC-41", "RTG", "H1", 110, 40.0, 5),
    ("YC-42", "RTG", "O1", 120, 40.0, 5),
    ("SC-01", "STRADDLE", None, 72, 215.0, 3),
    ("SC-02", "STRADDLE", None, 72, 215.0, 3),
    ("SC-03", "STRADDLE", None, 72, 215.0, 3),
    ("SC-04", "STRADDLE", None, 75, 200.0, 3),
    ("SC-05", "STRADDLE", None, 75, 200.0, 3),
    ("SC-06", "STRADDLE", None, 75, 200.0, 3),
]

PORTS = [
    ("ZZAUR", "Aurelia"), ("ZZBRM", "Bramlington"), ("ZZCDV", "Cordova Bay"),
    ("ZZDLM", "Delmare"), ("ZZEST", "Estuaria"), ("ZZFJN", "Fjordness"),
    ("ZZGLP", "Gulfport Vale"), ("ZZHVN", "Havenmoor"),
]

# vessel_id, name, voyage, berth, cranes, rotation, berth window offsets in hours
VESSELS = [
    ("VSL-101", "Aurora Meridian", "214E", "BTH-1", ["QC-01", "QC-02"],
     ["ZZAUR", "ZZBRM", "ZZCDV"], -6.0, 22.0),
    ("VSL-102", "Northway Trader", "078W", "BTH-2", ["QC-03", "QC-04"],
     ["ZZDLM", "ZZEST", "ZZFJN"], 9.0, 38.0),
    ("VSL-103", "Caledon Spirit", "331N", "BTH-3", ["QC-05", "QC-06"],
     ["ZZGLP", "ZZHVN", "ZZAUR"], 26.0, 54.0),
    ("VSL-104", "Isla Pacifica", "502S", "BTH-1", ["QC-01", "QC-02"],
     ["ZZBRM", "ZZDLM", "ZZGLP"], 44.0, 70.0),
    ("VSL-105", "Meridian Star", "119E", "BTH-2", ["QC-03", "QC-04"],
     ["ZZCDV", "ZZEST", "ZZHVN"], 60.0, 86.0),
]

OWNER_CODES = ["AQL", "BVT", "CND", "DMZ", "FQX", "GHT", "KLV", "MPR", "NRS", "TQB"]

# ISO 6346 letter values: A = 10, then consecutive, skipping every multiple of 11.
ISO6346_LETTER_VALUES = {
    "A": 10, "B": 12, "C": 13, "D": 14, "E": 15, "F": 16, "G": 17, "H": 18, "I": 19,
    "J": 20, "K": 21, "L": 23, "M": 24, "N": 25, "O": 26, "P": 27, "Q": 28, "R": 29,
    "S": 30, "T": 31, "U": 32, "V": 34, "W": 35, "X": 36, "Y": 37, "Z": 38,
}

# kind -> list of (iso_size_type, size_ft, height_class, tare_kg, max_gross_kg, min_w, max_w)
BOX_TYPES = {
    "DRY": [
        ("22G1", 20, "STANDARD", 2_200, 30_480, 6_000, 24_000),
        ("42G1", 40, "STANDARD", 3_700, 32_500, 8_000, 30_000),
        ("45G1", 40, "HIGH_CUBE", 3_900, 32_500, 8_000, 30_000),
        ("L5G1", 45, "HIGH_CUBE", 4_800, 34_000, 9_000, 30_000),
    ],
    "REEFER": [
        ("22R1", 20, "STANDARD", 3_000, 30_480, 9_000, 26_000),
        ("45R1", 40, "HIGH_CUBE", 4_600, 34_000, 11_000, 30_000),
    ],
    "TANK": [
        ("22T6", 20, "STANDARD", 3_900, 36_000, 12_000, 32_000),
    ],
    "FLAT_RACK": [
        ("22P1", 20, "STANDARD", 2_700, 30_480, 7_000, 28_000),
        ("42P3", 40, "STANDARD", 5_000, 34_000, 8_000, 30_000),
    ],
    "OPEN_TOP": [
        ("22U1", 20, "STANDARD", 2_400, 30_480, 7_000, 26_000),
        ("42U1", 40, "STANDARD", 3_900, 32_500, 8_000, 28_000),
    ],
}

# IMO IMDG Code 7.2.4 segregation table -- illustrative subset of the classes a
# container terminal routinely stacks. Codes: X none, 1 away from, 2 separated
# from, 3 separated by a complete compartment or hold from, 4 separated
# longitudinally by an intervening complete compartment or hold from.
SEG_CLASSES = ["2.1", "2.2", "2.3", "3", "4.1", "4.2", "4.3", "5.1", "5.2", "6.1", "7", "8", "9"]
SEG_UPPER = {
    "2.1": {"2.2": "X", "2.3": "X", "3": "2", "4.1": "2", "4.2": "2", "4.3": "2", "5.1": "2",
            "5.2": "2", "6.1": "X", "7": "2", "8": "1", "9": "X"},
    "2.2": {"2.3": "X", "3": "1", "4.1": "X", "4.2": "1", "4.3": "X", "5.1": "X", "5.2": "1",
            "6.1": "X", "7": "1", "8": "X", "9": "X"},
    "2.3": {"3": "2", "4.1": "2", "4.2": "2", "4.3": "2", "5.1": "2", "5.2": "2", "6.1": "X",
            "7": "2", "8": "X", "9": "X"},
    "3": {"4.1": "X", "4.2": "2", "4.3": "2", "5.1": "2", "5.2": "2", "6.1": "X", "7": "2",
          "8": "X", "9": "X"},
    "4.1": {"4.2": "1", "4.3": "X", "5.1": "1", "5.2": "2", "6.1": "X", "7": "2", "8": "1", "9": "X"},
    "4.2": {"4.3": "1", "5.1": "2", "5.2": "2", "6.1": "1", "7": "2", "8": "1", "9": "X"},
    "4.3": {"5.1": "2", "5.2": "2", "6.1": "X", "7": "2", "8": "1", "9": "X"},
    "5.1": {"5.2": "2", "6.1": "1", "7": "1", "8": "2", "9": "X"},
    "5.2": {"6.1": "1", "7": "2", "8": "2", "9": "X"},
    "6.1": {"7": "X", "8": "X", "9": "X"},
    "7": {"8": "2", "9": "X"},
    "8": {"9": "X"},
}
SEG_CODE_DISTANCE_M = {"X": 0.0, "1": 3.0, "2": 6.0, "3": 12.0, "4": 24.0}
SEG_CODE_MEANING = {
    "X": "No general segregation; check the individual entries in the DGL.",
    "1": "Away from: not in the same stack, at least 3 m clear horizontally.",
    "2": "Separated from: at least 6 m clear horizontally and a different stack.",
    "3": "Separated by a complete compartment or hold from: at least 12 m ashore.",
    "4": "Separated longitudinally by an intervening complete compartment or hold from: "
         "at least 24 m ashore and a different yard block.",
}
# Dangerous goods actually stacked in the DG block. The base set is pairwise
# compatible (code X); the breach scenario injects a conflicting class.
DG_BASE = [
    ("3", "UN1263", "PAINT", -8.0),
    ("6.1", "UN2810", "TOXIC LIQUID, ORGANIC, N.O.S.", None),
    ("8", "UN1830", "SULPHURIC ACID", None),
    ("9", "UN3077", "ENVIRONMENTALLY HAZARDOUS SUBSTANCE, SOLID, N.O.S.", None),
]
DG_CONFLICT = [
    ("5.1", "UN1942", "AMMONIUM NITRATE", None),
    ("4.2", "UN1381", "PHOSPHORUS, WHITE, UNDER WATER", None),
    ("2.1", "UN1950", "AEROSOLS, flammable", None),
]

RULES = {
    "stack_weight_tolerance_kg": 2_000,
    "long_dwell_days": 14.0,
    "deep_rehandle_tiers": 2,
    "departure_horizon_hours": 48.0,
    "reefer_default_max_unplugged_hours_frozen": 4.0,
    "reefer_default_max_unplugged_hours_chilled": 6.0,
    "segregation_same_stack_forbidden": True,
    "quay_transfer_target_minutes": 6.0,
}
COST_MODEL = {
    "currency": "USD",
    "yard_move_usd": "18.00",
    "rehandle_move_usd": "24.50",
    "transport_move_usd": "12.75",
    "quay_lift_usd": "41.00",
}

DWELL_BANDS = [("0-3", 0.0, 3.0), ("4-7", 3.0, 7.0), ("8-14", 7.0, 14.0), ("15+", 14.0, 10_000.0)]


# --------------------------------------------------------------------------- #
# ISO 6346                                                                    #
# --------------------------------------------------------------------------- #
def iso6346_check_digit(body: str) -> int:
    """ISO 6346 check digit: sum(value * 2**position) mod 11, with 10 mapped to 0."""
    if len(body) != 10:
        raise ValueError("ISO 6346 body must be 4 letters + 6 digits")
    total = 0
    for index, char in enumerate(body):
        if char.isdigit():
            value = int(char)
        else:
            value = ISO6346_LETTER_VALUES[char]
        total += value * (2 ** index)
    return (total % 11) % 10


def make_container_id(owner: str, serial: int) -> str:
    body = f"{owner}U{serial:06d}"
    return f"{body}{iso6346_check_digit(body)}"


# --------------------------------------------------------------------------- #
# Geometry helpers                                                            #
# --------------------------------------------------------------------------- #
def slot_xy(block: dict[str, Any], bay: int, row: int) -> tuple[float, float]:
    return (block["origin_x_m"] + (bay - 1) * BAY_PITCH_M,
            block["origin_y_m"] + (row - 1) * ROW_PITCH_M)


def slot_distance_m(blocks: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> float:
    ax, ay = slot_xy(blocks[a["block_id"]], a["bay"], a["row"])
    bx, by = slot_xy(blocks[b["block_id"]], b["bay"], b["row"])
    return math.hypot(ax - bx, ay - by)


def segregation_code(class_a: str | None, class_b: str | None) -> str:
    if not class_a or not class_b or class_a == class_b:
        return "X"
    row = SEG_UPPER.get(class_a, {})
    if class_b in row:
        return row[class_b]
    return SEG_UPPER.get(class_b, {}).get(class_a, "X")


def dwell_band(days: float) -> str:
    for name, low, high in DWELL_BANDS:
        if low <= days < high or (name == "15+" and days >= low):
            return name
    return "15+"


# --------------------------------------------------------------------------- #
# Lookup section builders                                                     #
# --------------------------------------------------------------------------- #
def build_blocks() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for (bid, kind, ox, oy, bays, rows, tiers, aisle, mass, haz, oog, plugged) in BLOCKS:
        if plugged:
            plugs = [[bay, row] for bay in range(1, bays + 1) for row in range(1, rows + 1)]
        elif bid == "A1":
            plugs = [list(p) for p in A1_PLUG_POSITIONS]
        else:
            plugs = []
        out.append({
            "block_id": bid, "block_type": kind, "origin_x_m": ox, "origin_y_m": oy,
            "bays": bays, "rows": rows, "max_tiers": tiers, "aisle_id": aisle,
            "max_stack_mass_kg": mass, "hazardous_allowed": haz, "out_of_gauge_allowed": oog,
            "reefer_plug_positions": plugs, "plugs_per_position": tiers if plugs else 0,
            "slot_count": bays * rows * tiers,
        })
    return out


def build_vessels(rng: random.Random, anchor: datetime) -> list[dict[str, Any]]:
    vessels = []
    for (vid, name, voyage, berth, cranes, rotation, eta_h, etd_h) in VESSELS:
        eta = anchor + timedelta(hours=eta_h)
        etd = anchor + timedelta(hours=etd_h)
        bays = [2 + 4 * i for i in range(6)]
        stowage = []
        for index, bay in enumerate(bays):
            pod = rotation[index % len(rotation)]
            stowage.append({
                "bay": bay,
                "port_of_discharge": pod,
                "slot_capacity": rng.choice([14, 16, 18]),
                "tiers_on_deck": rng.choice([3, 4]),
                "tiers_below_deck": rng.choice([6, 7, 8]),
            })
        vessels.append({
            "vessel_id": vid, "vessel_name": name, "voyage": voyage, "berth_id": berth,
            "quay_crane_ids": list(cranes), "port_rotation": list(rotation),
            "berth_window_start_utc": iso_utc(eta), "berth_window_end_utc": iso_utc(etd),
            "load_cutoff_utc": iso_utc(etd - timedelta(hours=2)),
            "loa_m": rng.choice([294, 334, 366, 399]),
            "stowage_plan": stowage,
        })
    return vessels


def build_gate(rng: random.Random, anchor: datetime) -> dict[str, Any]:
    base = (anchor - timedelta(hours=24)).replace(minute=0, second=0, microsecond=0)
    slots = []
    for index in range(72):
        start = base + timedelta(hours=index)
        slots.append({
            "slot_id": f"GS-{index:03d}",
            "window_start_utc": iso_utc(start),
            "window_end_utc": iso_utc(start + timedelta(hours=1)),
            "capacity_moves": rng.choice([18, 20, 22, 24]),
        })
    return {"gate_id": "GATE-MAIN", "lanes_in": 8, "lanes_out": 6,
            "target_turn_time_minutes": 38, "appointment_slots": slots}


def build_segregation() -> dict[str, Any]:
    matrix: dict[str, dict[str, str]] = {c: {} for c in SEG_CLASSES}
    for class_a in SEG_CLASSES:
        for class_b in SEG_CLASSES:
            matrix[class_a][class_b] = segregation_code(class_a, class_b)
    return {
        "standard": "IMO IMDG Code 7.2.4 segregation table (illustrative subset)",
        "classes": list(SEG_CLASSES),
        "matrix": matrix,
        "code_distances_m": dict(SEG_CODE_DISTANCE_M),
        "code_meanings": dict(SEG_CODE_MEANING),
        "same_stack_forbidden_codes": ["1", "2", "3", "4"],
        "different_block_required_codes": ["4"],
        "note": "Illustrative only. Replace with the terminal's approved IMDG implementation "
                "and the local competent authority's shore segregation distances.",
    }


# --------------------------------------------------------------------------- #
# Container minting                                                           #
# --------------------------------------------------------------------------- #
def pick_box(rng: random.Random, kind: str) -> dict[str, Any]:
    iso, size, height, tare, max_gross, low, high = rng.choice(BOX_TYPES[kind])
    return {"iso_size_type": iso, "size_ft": size, "height_class": height, "tare_weight_kg": tare,
            "max_gross_weight_kg": max_gross, "weight_low": low, "weight_high": high,
            "type_code": kind}


def truck_appointment(rng: random.Random, gate: dict[str, Any], anchor: datetime,
                      hours_ahead: float) -> dict[str, Any]:
    target = anchor + timedelta(hours=hours_ahead)
    best = min(gate["appointment_slots"],
               key=lambda s: abs((datetime.fromisoformat(s["window_start_utc"].replace("Z", "+00:00"))
                                  - target).total_seconds()))
    return {"appointment_id": f"APT-{rng.randint(100000, 999999)}", "slot_id": best["slot_id"],
            "window_start_utc": best["window_start_utc"], "window_end_utc": best["window_end_utc"]}


def mint(rng: random.Random, serials: set[int], kind: str, anchor: datetime, gate: dict[str, Any],
         vessels: list[dict[str, Any]], port_names: dict[str, str]) -> dict[str, Any]:
    """Mint one container with everything except weight and slot (assigned per stack)."""
    while True:
        serial = rng.randint(100000, 999999)
        if serial not in serials:
            serials.add(serial)
            break
    owner = rng.choice(OWNER_CODES)
    box = pick_box(rng, kind)
    arrival_mode = rng.choices(["VESSEL", "RAIL", "TRUCK"], weights=[62, 14, 24], k=1)[0]
    dwell_days = round(rng.uniform(0.3, 11.5), 2)
    arrival = anchor - timedelta(hours=dwell_days * 24)
    inbound = rng.choice(vessels) if arrival_mode == "VESSEL" else None
    mode = rng.choices(["VESSEL", "RAIL", "TRUCK"], weights=[56, 14, 30], k=1)[0]
    departure: dict[str, Any] = {"mode": mode, "vessel_id": None, "voyage": None,
                                 "rail_service_id": None, "truck_appointment": None,
                                 "planned_departure_utc": None}
    if mode == "VESSEL":
        vessel = rng.choice(vessels)
        pod = rng.choice(vessel["port_rotation"])
        departure["vessel_id"] = vessel["vessel_id"]
        departure["voyage"] = vessel["voyage"]
        departure["planned_departure_utc"] = vessel["berth_window_end_utc"]
    elif mode == "RAIL":
        pod = rng.choice(PORTS)[0]
        hours = rng.uniform(5.0, 96.0)
        departure["rail_service_id"] = f"RL-{rng.randint(200, 899)}"
        departure["planned_departure_utc"] = iso_utc(anchor + timedelta(hours=hours))
    else:
        pod = rng.choice(PORTS)[0]
        hours = rng.uniform(4.0, 96.0)
        appointment = truck_appointment(rng, gate, anchor, hours)
        departure["truck_appointment"] = appointment
        departure["planned_departure_utc"] = appointment["window_start_utc"]
    reefer = None
    if kind == "REEFER":
        frozen = rng.random() < 0.6
        set_point = round(rng.uniform(-25.0, -16.0), 1) if frozen else round(rng.uniform(0.0, 13.0), 1)
        reefer = {
            "set_point_c": set_point,
            "last_reading_c": round(set_point + rng.uniform(-0.6, 0.6), 1),
            "plugged_in": True,
            "unplugged_since_utc": None,
            "max_unplugged_hours": (RULES["reefer_default_max_unplugged_hours_frozen"] if frozen
                                    else RULES["reefer_default_max_unplugged_hours_chilled"]),
            "commodity": rng.choice(["FROZEN FISH", "FROZEN BERRIES", "CHILLED DAIRY", "TABLE GRAPES",
                                     "PHARMACEUTICALS", "CUT FLOWERS"]),
        }
    return {
        "container_id": make_container_id(owner, serial),
        "owner_code": owner,
        "iso_size_type": box["iso_size_type"],
        "size_ft": box["size_ft"],
        "height_class": box["height_class"],
        "type_code": box["type_code"],
        "gross_weight_kg": 0,
        "tare_weight_kg": box["tare_weight_kg"],
        "max_gross_weight_kg": box["max_gross_weight_kg"],
        "port_of_discharge": pod,
        "port_of_discharge_name": port_names[pod],
        "inbound_vessel_id": inbound["vessel_id"] if inbound else None,
        "inbound_voyage": inbound["voyage"] if inbound else None,
        "arrival_mode": arrival_mode,
        "arrival_utc": iso_utc(arrival),
        "dwell_days": dwell_days,
        "current_slot": None,
        "customs_hold": {"on_hold": False, "reason": None, "placed_utc": None, "expected_release_utc": None},
        "reefer": reefer,
        "dangerous_goods": None,
        "out_of_gauge": None,
        "departure": departure,
        "synthetic_scenario": "CLEAN",
        "_weight_low": box["weight_low"],
        "_weight_high": box["weight_high"],
    }


def allocate_stacks(rng: random.Random, blocks: list[dict[str, Any]], need: int) -> list[tuple[str, int, int, int]]:
    """Choose (block, bay, row, height) stacks totalling ``need`` slots."""
    positions: list[tuple[str, int, int, int]] = []
    for block in blocks:
        for bay in range(1, block["bays"] + 1):
            for row in range(1, block["rows"] + 1):
                positions.append((block["block_id"], bay, row, block["max_tiers"]))
    rng.shuffle(positions)
    chosen: list[tuple[str, int, int, int]] = []
    remaining = need
    for (bid, bay, row, cap) in positions:
        if remaining <= 0:
            break
        height = rng.choice([cap, cap, cap, max(1, cap - 1), max(1, cap - 2)])
        height = max(1, min(cap, height, remaining))
        chosen.append((bid, bay, row, height))
        remaining -= height
    # Top-up pass: raise partially filled stacks before declaring the yard full.
    for position, (bid, bay, row, height) in enumerate(chosen):
        if remaining <= 0:
            break
        cap = next(c for (b, y, r, c) in positions if (b, y, r) == (bid, bay, row))
        extra = min(cap - height, remaining)
        if extra > 0:
            chosen[position] = (bid, bay, row, height + extra)
            remaining -= extra
    if remaining > 0:
        raise ValueError(f"not enough slots: {remaining} containers unplaced")
    return chosen


def fill_stack(rng: random.Random, members: list[dict[str, Any]], block: dict[str, Any],
               bay: int, row: int) -> None:
    """Order a stack bottom-up (latest departure at the bottom) and set weights.

    Weights are drawn so that no box sits on one lighter than itself by more
    than the stacking tolerance -- the rule the planner later enforces.
    """
    tolerance = RULES["stack_weight_tolerance_kg"]
    members.sort(key=lambda c: c["departure"]["planned_departure_utc"], reverse=True)
    below = None
    for tier, container in enumerate(members, start=1):
        low, high = container["_weight_low"], container["_weight_high"]
        if below is None:
            weight = rng.uniform((low + high) / 2, high)
        else:
            weight = min(rng.uniform(low, high), below + tolerance)
        weight = max(4_000.0, min(weight, container["max_gross_weight_kg"] - 200))
        container["gross_weight_kg"] = int(round(weight / 20.0) * 20)
        below = container["gross_weight_kg"]
        container["current_slot"] = {"block_id": block["block_id"], "bay": bay, "row": row, "tier": tier}


# --------------------------------------------------------------------------- #
# Detector (ground truth)                                                     #
# --------------------------------------------------------------------------- #
def detect(containers: list[dict[str, Any]], blocks: dict[str, Any], anchor: datetime,
           twin_capacity: int) -> dict[str, set[str]]:
    """Recompute every finding condition exactly as the service does."""
    found: dict[str, set[str]] = {c["container_id"]: set() for c in containers}
    stacks: dict[tuple[str, int, int], dict[int, dict[str, Any]]] = {}
    for c in containers:
        slot = c["current_slot"]
        if slot:
            stacks.setdefault((slot["block_id"], slot["bay"], slot["row"]), {})[slot["tier"]] = c
    for c in containers:
        slot = c["current_slot"]
        cid = c["container_id"]
        if c["customs_hold"]["on_hold"]:
            found[cid].add("CUSTOMS_HOLD")
        if c["dwell_days"] > RULES["long_dwell_days"]:
            found[cid].add("LONG_DWELL")
        if c["out_of_gauge"]:
            found[cid].add("OUT_OF_GAUGE")
        reefer = c["reefer"]
        if reefer and not reefer["plugged_in"] and reefer["unplugged_since_utc"]:
            since = datetime.fromisoformat(reefer["unplugged_since_utc"].replace("Z", "+00:00"))
            if (anchor - since).total_seconds() / 3600.0 > reefer["max_unplugged_hours"]:
                found[cid].add("REEFER_UNPLUGGED")
        appointment = c["departure"]["truck_appointment"]
        if c["departure"]["mode"] == "TRUCK" and appointment and slot:
            end = datetime.fromisoformat(appointment["window_end_utc"].replace("Z", "+00:00"))
            if end < anchor:
                found[cid].add("GATE_APPOINTMENT_MISS")
        if slot:
            stack = stacks[(slot["block_id"], slot["bay"], slot["row"])]
            above = sum(1 for tier in stack if tier > slot["tier"])
            departure = datetime.fromisoformat(
                c["departure"]["planned_departure_utc"].replace("Z", "+00:00"))
            hours = (departure - anchor).total_seconds() / 3600.0
            if above >= RULES["deep_rehandle_tiers"] and hours <= RULES["departure_horizon_hours"]:
                found[cid].add("DEEP_REHANDLE")
            below = stack.get(slot["tier"] - 1)
            if below and c["gross_weight_kg"] > below["gross_weight_kg"] + RULES["stack_weight_tolerance_kg"]:
                found[cid].add("OVERWEIGHT_STACK")
            mass = sum(box["gross_weight_kg"] for box in stack.values())
            if mass > blocks[slot["block_id"]]["max_stack_mass_kg"]:
                found[cid].add("OVERWEIGHT_STACK")
    hazardous = [c for c in containers if c["dangerous_goods"] and c["current_slot"]]
    for index, first in enumerate(hazardous):
        for second in hazardous[index + 1:]:
            code = segregation_code(first["dangerous_goods"]["imo_class"],
                                    second["dangerous_goods"]["imo_class"])
            if code == "X":
                continue
            slot_a, slot_b = first["current_slot"], second["current_slot"]
            same_stack = (slot_a["block_id"], slot_a["bay"], slot_a["row"]) == \
                         (slot_b["block_id"], slot_b["bay"], slot_b["row"])
            distance = slot_distance_m(blocks, slot_a, slot_b)
            breach = same_stack or distance + 1e-9 < SEG_CODE_DISTANCE_M[code]
            if code == "4" and slot_a["block_id"] == slot_b["block_id"]:
                breach = True
            if breach:
                found[first["container_id"]].add("HAZMAT_SEGREGATION_BREACH")
                found[second["container_id"]].add("HAZMAT_SEGREGATION_BREACH")
    by_cell: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for c in containers:
        slot = c["current_slot"]
        if slot and c["size_ft"] == 20 and c["departure"]["mode"] == "VESSEL":
            by_cell.setdefault((slot["block_id"], slot["bay"], slot["tier"]), []).append(c)
    for group in by_cell.values():
        for index, first in enumerate(group):
            for second in group[index + 1:]:
                if first["departure"]["vessel_id"] != second["departure"]["vessel_id"]:
                    continue
                if first["port_of_discharge"] != second["port_of_discharge"]:
                    continue
                if abs(first["current_slot"]["row"] - second["current_slot"]["row"]) != 1:
                    continue
                if first["gross_weight_kg"] + second["gross_weight_kg"] > twin_capacity:
                    continue
                found[first["container_id"]].add("TWIN_LIFT_CANDIDATE")
                found[second["container_id"]].add("TWIN_LIFT_CANDIDATE")
    return found


LABEL_PRIORITY = ["HAZMAT_SEGREGATION_BREACH", "OVERWEIGHT_STACK", "REEFER_UNPLUGGED",
                  "CUSTOMS_HOLD", "DEEP_REHANDLE", "GATE_APPOINTMENT_MISS", "OUT_OF_GAUGE",
                  "LONG_DWELL", "TWIN_LIFT_CANDIDATE"]


# --------------------------------------------------------------------------- #
# Generation                                                                  #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    port_names = dict(PORTS)
    blocks = build_blocks()
    by_id = {b["block_id"]: b for b in blocks}
    vessels = build_vessels(rng, anchor)
    gate = build_gate(rng, anchor)
    quay_cranes = [{"crane_id": cid, "berth_id": berth, "outreach_rows": rows, "twin_lift": twin,
                    "max_twin_weight_kg": twin_kg, "rated_cycles_per_hour": rate,
                    "hoist_speed_m_per_min": 90 if twin else 80}
                   for (cid, berth, rows, twin, twin_kg, rate) in QUAY_CRANES]
    machines = [{"machine_id": mid, "kind": kind, "home_block_id": home,
                 "handling_seconds": handling, "travel_m_per_min": speed, "max_stack_tier": tier,
                 "shift_start_offset_minutes": 0}
                for (mid, kind, home, handling, speed, tier) in YARD_MACHINES]
    twin_capacity = max(c["max_twin_weight_kg"] for c in quay_cranes)
    serials: set[int] = set()

    # Group sizes: reefers, dangerous goods, out-of-gauge, and the dry balance.
    n_reefer, n_haz, n_oog = 68, 30, 12
    n_dry = count - n_reefer - n_haz - n_oog
    if n_dry <= 0:
        raise ValueError("count too small for the seeded yard mix")

    groups = [
        ("DRY", n_dry, [by_id[b] for b in ("A1", "A2", "A3", "B1", "B2")]),
        ("REEFER", n_reefer, [by_id["R1"], by_id["R2"]]),
        ("HAZ", n_haz, [by_id["H1"]]),
        ("OOG", n_oog, [by_id["O1"]]),
    ]
    containers: list[dict[str, Any]] = []
    for group, need, group_blocks in groups:
        stacks = allocate_stacks(rng, group_blocks, need)
        for (bid, bay, row, height) in stacks:
            block = by_id[bid]
            members = []
            for _ in range(height):
                if group == "DRY":
                    kind = rng.choices(["DRY", "FLAT_RACK", "OPEN_TOP", "TANK"],
                                       weights=[88, 4, 4, 4], k=1)[0]
                elif group == "REEFER":
                    kind = "REEFER"
                elif group == "HAZ":
                    kind = rng.choices(["DRY", "TANK"], weights=[75, 25], k=1)[0]
                else:
                    kind = rng.choice(["FLAT_RACK", "OPEN_TOP"])
                members.append(mint(rng, serials, kind, anchor, gate, vessels, port_names))
            if group == "HAZ":
                for container in members:
                    imo_class, un, name, flash = rng.choice(DG_BASE)
                    container["dangerous_goods"] = {
                        "imo_class": imo_class, "un_number": un, "proper_shipping_name": name,
                        "packing_group": rng.choice(["I", "II", "III"]),
                        "flashpoint_c": flash, "marine_pollutant": rng.random() < 0.3,
                        "net_explosive_quantity_kg": None,
                    }
            if group == "OOG":
                for container in members:
                    container["out_of_gauge"] = {
                        "over_height_cm": rng.choice([0, 0, 35, 60, 90]),
                        "over_width_cm": rng.choice([0, 25, 40, 55]),
                        "over_length_cm": rng.choice([0, 0, 30, 45]),
                    }
                    if not any(container["out_of_gauge"].values()):
                        container["out_of_gauge"]["over_width_cm"] = 30
            fill_stack(rng, members, block, bay, row)
            containers.extend(members)

    stacks_by_cell: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for c in containers:
        slot = c["current_slot"]
        stacks_by_cell.setdefault((slot["block_id"], slot["bay"], slot["row"]), []).append(c)
    for members in stacks_by_cell.values():
        members.sort(key=lambda c: c["current_slot"]["tier"])

    def label(container: dict[str, Any], scenario: str) -> None:
        if container["synthetic_scenario"] == "CLEAN":
            container["synthetic_scenario"] = scenario

    clean_pool = [c for c in containers if c["synthetic_scenario"] == "CLEAN"]
    rng.shuffle(clean_pool)

    # 1. OUT_OF_GAUGE -- every box on the out-of-gauge pad is ground truth.
    for container in containers:
        if container["out_of_gauge"]:
            label(container, "OUT_OF_GAUGE")

    # 2. DEEP_REHANDLE -- bury an imminent departure under three or more boxes.
    deep = [m for m in stacks_by_cell.values() if len(m) >= 4]
    rng.shuffle(deep)
    for members in deep[:20]:
        bottom = members[0]
        if bottom["customs_hold"]["on_hold"]:
            continue
        hours = rng.uniform(5.0, 20.0)
        when = iso_utc(anchor + timedelta(hours=hours))
        bottom["departure"]["planned_departure_utc"] = when
        if bottom["departure"]["mode"] == "TRUCK":
            bottom["departure"]["truck_appointment"] = truck_appointment(rng, gate, anchor, hours)
            bottom["departure"]["planned_departure_utc"] = \
                bottom["departure"]["truck_appointment"]["window_start_utc"]
        label(bottom, "DEEP_REHANDLE")

    # 3. REEFER_UNPLUGGED -- plug pulled for longer than the commodity allows.
    reefers = [c for c in containers if c["reefer"] and c["synthetic_scenario"] == "CLEAN"]
    rng.shuffle(reefers)
    for container in reefers[:14]:
        limit = container["reefer"]["max_unplugged_hours"]
        hours = limit + rng.uniform(0.6, 7.0)
        container["reefer"]["plugged_in"] = False
        container["reefer"]["unplugged_since_utc"] = iso_utc(anchor - timedelta(hours=hours))
        container["reefer"]["last_reading_c"] = round(
            container["reefer"]["set_point_c"] + rng.uniform(1.5, 7.0), 1)
        label(container, "REEFER_UNPLUGGED")

    # 4. HAZMAT_SEGREGATION_BREACH -- an incompatible class parked next door.
    haz = [c for c in containers if c["dangerous_goods"]]
    anchors = [c for c in haz if c["dangerous_goods"]["imo_class"] == "3"]
    rng.shuffle(anchors)
    seeded = 0
    for base in anchors:
        if seeded >= 6:
            break
        neighbours = [c for c in haz
                      if c is not base
                      and c["dangerous_goods"]["imo_class"] in ("3", "6.1", "8", "9")
                      and slot_distance_m(by_id, base["current_slot"], c["current_slot"]) < 6.0]
        if not neighbours:
            continue
        victim = rng.choice(neighbours)
        imo_class, un, name, flash = rng.choice(DG_CONFLICT)
        victim["dangerous_goods"].update({"imo_class": imo_class, "un_number": un,
                                          "proper_shipping_name": name, "flashpoint_c": flash})
        seeded += 1

    # 5. OVERWEIGHT_STACK -- a heavy box landed on a light one.
    tall = [m for m in stacks_by_cell.values() if len(m) >= 3]
    rng.shuffle(tall)
    for members in tall[:12]:
        tier_index = rng.randint(1, len(members) - 1)
        upper = members[tier_index]
        lower = members[tier_index - 1]
        target = lower["gross_weight_kg"] + RULES["stack_weight_tolerance_kg"] + rng.randint(1_500, 6_000)
        upper["gross_weight_kg"] = int(min(target, upper["max_gross_weight_kg"] - 200))

    # 6. CUSTOMS_HOLD.
    for container in [c for c in clean_pool if c["synthetic_scenario"] == "CLEAN"][:18]:
        placed = anchor - timedelta(hours=rng.uniform(6, 96))
        container["customs_hold"] = {
            "on_hold": True,
            "reason": rng.choice(["DOCUMENTARY_CHECK", "SCAN_REQUIRED", "PHYSICAL_EXAMINATION",
                                  "VALUATION_QUERY"]),
            "placed_utc": iso_utc(placed),
            "expected_release_utc": iso_utc(placed + timedelta(hours=rng.uniform(24, 144))),
        }
        label(container, "CUSTOMS_HOLD")

    # 7. LONG_DWELL.
    pool = [c for c in containers if c["synthetic_scenario"] == "CLEAN"]
    rng.shuffle(pool)
    for container in pool[:20]:
        days = round(rng.uniform(15.0, 41.0), 2)
        container["dwell_days"] = days
        container["arrival_utc"] = iso_utc(anchor - timedelta(hours=days * 24))
        label(container, "LONG_DWELL")

    # 8. GATE_APPOINTMENT_MISS -- the booked window closed with the box still here.
    truckers = [c for c in containers
                if c["departure"]["mode"] == "TRUCK" and c["synthetic_scenario"] == "CLEAN"]
    rng.shuffle(truckers)
    for container in truckers[:14]:
        appointment = truck_appointment(rng, gate, anchor, -rng.uniform(2.0, 20.0))
        container["departure"]["truck_appointment"] = appointment
        container["departure"]["planned_departure_utc"] = appointment["window_start_utc"]
        label(container, "GATE_APPOINTMENT_MISS")

    # 9. TWIN_LIFT_CANDIDATE -- adjacent 20 ft boxes for the same vessel and port.
    pairs = 0
    cells = sorted(stacks_by_cell)
    for (bid, bay, row) in cells:
        if pairs >= 12:
            break
        neighbour = (bid, bay, row + 1)
        if neighbour not in stacks_by_cell:
            continue
        left, right = stacks_by_cell[(bid, bay, row)], stacks_by_cell[neighbour]
        if by_id[bid]["block_type"] != "DRY" or len(left) != len(right):
            continue
        first, second = left[-1], right[-1]
        if first["dangerous_goods"] or second["dangerous_goods"]:
            continue
        vessel = rng.choice(vessels)
        pod = rng.choice(vessel["port_rotation"])
        for container in (first, second):
            container["iso_size_type"] = "22G1"
            container["size_ft"] = 20
            container["height_class"] = "STANDARD"
            container["type_code"] = "DRY"
            container["tare_weight_kg"] = 2_200
            container["max_gross_weight_kg"] = 30_480
            container["reefer"] = None
            container["gross_weight_kg"] = min(container["gross_weight_kg"], 23_000)
            container["port_of_discharge"] = pod
            container["port_of_discharge_name"] = port_names[pod]
            container["departure"] = {"mode": "VESSEL", "vessel_id": vessel["vessel_id"],
                                      "voyage": vessel["voyage"], "rail_service_id": None,
                                      "truck_appointment": None,
                                      "planned_departure_utc": vessel["berth_window_end_utc"]}
        pairs += 1

    # The detector pass is the ground truth: anything a CLEAN container actually
    # triggers (including side effects of the injections above) is relabelled.
    findings = detect(containers, by_id, anchor, twin_capacity)
    for container in containers:
        hits = findings[container["container_id"]]
        if container["synthetic_scenario"] == "CLEAN" and hits:
            for candidate in LABEL_PRIORITY:
                if candidate in hits:
                    container["synthetic_scenario"] = candidate
                    break
        elif container["synthetic_scenario"] != "CLEAN" and container["synthetic_scenario"] not in hits:
            # An injection that the detector does not confirm is not ground truth.
            container["synthetic_scenario"] = next(
                (c for c in LABEL_PRIORITY if c in hits), "CLEAN")
    for container in containers:
        container.pop("_weight_low", None)
        container.pop("_weight_high", None)
    containers.sort(key=lambda c: c["container_id"])

    terminal = {
        "terminal_id": "TRM-ZZHVN-1",
        "name": "Havenmoor Deepwater Container Terminal",
        "locode": "ZZHVN",
        "bay_pitch_m": BAY_PITCH_M,
        "row_pitch_m": ROW_PITCH_M,
        "tier_height_m": TIER_HEIGHT_M,
        "quay": {
            "quay_length_m": 1_100.0,
            "quay_y_m": 0.0,
            "berths": [{"berth_id": bid, "chainage_start_m": start, "chainage_end_m": start + length,
                        "depth_alongside_m": depth, "x_centre_m": start + length / 2.0, "y_m": 0.0}
                       for (bid, start, length, depth) in BERTHS],
        },
    }
    return {
        "terminal": terminal,
        "blocks": blocks,
        "quay_cranes": quay_cranes,
        "yard_machines": machines,
        "vessels": vessels,
        "gate": gate,
        "ports": [{"locode": code, "name": name} for code, name in PORTS],
        "segregation": build_segregation(),
        "rules": dict(RULES),
        "cost_model": dict(COST_MODEL),
        "containers": containers,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: ids, check digits, slot integrity, FK integrity."""
    blocks = {b["block_id"]: b for b in body["blocks"]}
    vessels = {v["vessel_id"]: v for v in body["vessels"]}
    gate_slots = {s["slot_id"] for s in body["gate"]["appointment_slots"]}
    seen_ids: set[str] = set()
    occupied: set[tuple[str, int, int, int]] = set()
    for container in body["containers"]:
        cid = container["container_id"]
        if cid in seen_ids:
            raise AssertionError(f"duplicate container {cid}")
        seen_ids.add(cid)
        if len(cid) != 11 or not cid[:4].isalpha() or not cid[4:].isdigit():
            raise AssertionError(f"{cid}: not an ISO 6346 identifier")
        if int(cid[10]) != iso6346_check_digit(cid[:10]):
            raise AssertionError(f"{cid}: bad ISO 6346 check digit")
        if container["gross_weight_kg"] <= 0 or container["gross_weight_kg"] > container["max_gross_weight_kg"]:
            raise AssertionError(f"{cid}: gross weight out of range")
        if container["gross_weight_kg"] <= container["tare_weight_kg"]:
            raise AssertionError(f"{cid}: gross weight below tare")
        slot = container["current_slot"]
        if slot is None:
            raise AssertionError(f"{cid}: every container must occupy a slot")
        block = blocks.get(slot["block_id"])
        if block is None:
            raise AssertionError(f"{cid}: unknown block {slot['block_id']}")
        if not (1 <= slot["bay"] <= block["bays"] and 1 <= slot["row"] <= block["rows"]
                and 1 <= slot["tier"] <= block["max_tiers"]):
            raise AssertionError(f"{cid}: slot outside block geometry")
        key = (slot["block_id"], slot["bay"], slot["row"], slot["tier"])
        if key in occupied:
            raise AssertionError(f"{cid}: slot {key} double occupied")
        occupied.add(key)
        if container["dangerous_goods"] and not block["hazardous_allowed"]:
            raise AssertionError(f"{cid}: dangerous goods outside the DG block")
        if container["out_of_gauge"] and not block["out_of_gauge_allowed"]:
            raise AssertionError(f"{cid}: out-of-gauge box outside the OOG pad")
        if container["reefer"] and [slot["bay"], slot["row"]] not in block["reefer_plug_positions"]:
            raise AssertionError(f"{cid}: reefer in a position without a plug")
        departure = container["departure"]
        if departure["mode"] == "VESSEL":
            vessel = vessels.get(departure["vessel_id"])
            if vessel is None:
                raise AssertionError(f"{cid}: unknown departure vessel")
            if container["port_of_discharge"] not in vessel["port_rotation"]:
                raise AssertionError(f"{cid}: POD not on the vessel rotation")
        if departure["mode"] == "TRUCK":
            if departure["truck_appointment"]["slot_id"] not in gate_slots:
                raise AssertionError(f"{cid}: unknown gate appointment slot")
    # No stack may float: tiers must be contiguous from 1.
    stacks: dict[tuple[str, int, int], list[int]] = {}
    for container in body["containers"]:
        slot = container["current_slot"]
        stacks.setdefault((slot["block_id"], slot["bay"], slot["row"]), []).append(slot["tier"])
    for cell, tiers in stacks.items():
        if sorted(tiers) != list(range(1, len(tiers) + 1)):
            raise AssertionError(f"{cell}: non-contiguous stack {sorted(tiers)}")
    # Ground truth: a CLEAN container must not satisfy any finding condition.
    anchor = datetime.fromisoformat(body["_anchor"].replace("Z", "+00:00"))
    twin = max(c["max_twin_weight_kg"] for c in body["quay_cranes"])
    findings = detect(body["containers"], blocks, anchor, twin)
    for container in body["containers"]:
        hits = findings[container["container_id"]]
        if container["synthetic_scenario"] == "CLEAN" and hits:
            raise AssertionError(f"{container['container_id']}: CLEAN but triggers {sorted(hits)}")
        if container["synthetic_scenario"] != "CLEAN" and container["synthetic_scenario"] not in hits:
            raise AssertionError(f"{container['container_id']}: label not reproduced by the detector")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    body["_anchor"] = iso_utc(anchor)
    validate(body)
    body.pop("_anchor")
    return {"metadata": {"dataset": "yard_inventory", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["containers"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "units": "mass in kg, distance in m, time in UTC, money in USD",
                         "notes": "Synthetic terminal. Fictional vessels, ports (ZZ user-assigned "
                                  "LOCODEs) and container owner codes. The IMDG segregation matrix "
                                  "and the stacking limits are illustrative."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    scenarios: dict[str, int] = {}
    for container in payload["containers"]:
        scenarios[container["synthetic_scenario"]] = scenarios.get(container["synthetic_scenario"], 0) + 1
    slots = sum(b["slot_count"] for b in payload["blocks"])
    by_mode: dict[str, int] = {}
    for container in payload["containers"]:
        mode = container["departure"]["mode"]
        by_mode[mode] = by_mode.get(mode, 0) + 1
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"yard: {len(payload['containers'])}/{slots} slots "
            f"({100.0 * len(payload['containers']) / slots:.1f}% utilisation), "
            f"{len(payload['blocks'])} blocks, {len(payload['yard_machines'])} machines",
            f"departures by mode: {dict(sorted(by_mode.items()))}, {len(payload['vessels'])} vessel calls"]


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
