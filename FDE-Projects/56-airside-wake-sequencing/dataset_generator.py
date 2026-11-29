#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``airside_operations.json`` for the Airside Capacity service.

Sections
--------
* ``policy``: the separation and sequencing framework -- the minimum radar
  separation and the reduced minimum on final, the RECAT-EU category bounds,
  the distance matrix for arrivals and the time matrix for departures, runway
  occupancy times and approach speeds by category, the divergent-departure
  credit, the slot tolerance window the network manager allows around a
  calculated take-off time, the taxi-time tolerance, the capacity bin, and the
  thresholds for a wasted gap and for towing an aircraft off a stand.
* ``wake_categories``: the six RECAT-EU categories with the mass and wingspan
  bounds that decide which one an aircraft is in.
* ``aircraft_types``: 34 real ICAO type designators with maximum take-off
  mass, wingspan, seats, the category the operator declared, runway occupancy
  time, approach speed and minimum ground time.
* ``airports``: 6 real airports with their runways -- designator, length,
  whether the runway takes arrivals, departures or both, and its declared
  hourly capacity.
* ``stands``: 726 stands with the largest code letter and wingspan each takes,
  whether it is a contact or a remote stand, which border regime it serves,
  and the stands next to it that a large aircraft blocks.
* ``movements``: the 6,500 movements of one operational day at each airport
  (the record set), each with its runway, aircraft, stand, rotation partner,
  the airport collaborative decision making timestamps, and any calculated
  take-off time the network manager has issued.

Seeded scenarios (``synthetic_scenario``): CLEAN, MISDECLARED_CATEGORY,
TIGHT_WAKE, TIGHT_RADAR, TIGHT_DEPARTURE, OCCUPANCY_CLASH, WASTED_GAP,
CTOT_MISSED, REGULATED_NO_CTOT, TSAT_BEFORE_TOBT, EARLY_TOBT, ODD_TAXI_TIME,
STAND_TOO_SMALL, STAND_WINGSPAN, ADJACENT_BLOCKED, BORDER_MISMATCH,
STAND_CLASH, REMOTE_WIDEBODY, SHORT_GROUND_TIME, TOW_NEEDED, RUNWAY_MODE,
BIN_OVERLOAD.

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived by running the same separation, sequencing and stand rules over
the record's own numbers and over the day's traffic as a whole.

Airports, runways and aircraft types are real, publicly documented
infrastructure and equipment. The separation matrices are the RECAT-EU scheme's
own, carried in the dataset so they can be audited and replaced. The carriers,
flight numbers, stands, movements and timestamps are invented.

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

from collections import defaultdict

import argparse
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "airside_operations.json"
DEFAULT_COUNT = 6500
DEFAULT_SEED = 562026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
MINIMUM_RADAR_SEPARATION_NM = 3.0
REDUCED_MINIMUM_ON_FINAL_NM = 2.5
DIVERGENT_DEPARTURE_CREDIT_SECONDS = 60
DIVERGENT_TRACK_DEGREES = 45.0
CTOT_WINDOW_EARLY_MINUTES = 5
CTOT_WINDOW_LATE_MINUTES = 10
TAXI_TIME_TOLERANCE_MINUTES = 7
CAPACITY_BIN_MINUTES = 15
WASTED_GAP_SECONDS = 120
TOWING_THRESHOLD_MINUTES = 240
REMOTE_WIDEBODY_SEATS = 250
TSAT_WINDOW_MINUTES = 5
# A declared hourly capacity is a headway. Planning a stream to a little
# under its declaration is what leaves room for the pairs that cost more
# than the average, and what makes an overload a finding rather than the
# normal state of the file.
CAPACITY_HEADROOM = 1.18
LATEST_MOVEMENT_SECOND = 23 * 3600 + 55 * 60

# Every finding the rules can reach. The validator insists that each one actually
# fires somewhere in the file, because a flag that never fires is a rule nobody has
# tested and a service endpoint nobody can exercise.
EXPECTED_FLAG_CODES = (
    "WAKE_CATEGORY_MISDECLARED", "WAKE_SEPARATION_INFRINGED",
    "DEPARTURE_SEPARATION_INFRINGED", "RADAR_SEPARATION_INFRINGED",
    "RUNWAY_OCCUPANCY_CONFLICT", "CAPACITY_WASTED_BY_SEQUENCE",
    "DIVERGENT_DEPARTURE_CREDIT_APPLIED", "CTOT_ABSENT_WHILE_REGULATED",
    "CTOT_WINDOW_MISSED", "TSAT_BEFORE_TOBT", "TOBT_BEFORE_ESTIMATED_OFF_BLOCK",
    "TAXI_TIME_IMPLAUSIBLE", "STAND_CODE_INCOMPATIBLE", "STAND_WINGSPAN_EXCEEDED",
    "ADJACENT_STAND_BLOCKED", "STAND_BORDER_MISMATCH", "STAND_DOUBLE_BOOKED",
    "REMOTE_STAND_FOR_WIDEBODY", "GROUND_TIME_BELOW_MINIMUM",
    "TOWING_REQUIRED_NOT_PLANNED", "RUNWAY_MODE_MISMATCH",
    "DECLARED_CAPACITY_EXCEEDED",
)

# --------------------------------------------------------------------------- #
# Reference data: the RECAT-EU scheme                                         #
# --------------------------------------------------------------------------- #
# category, name, lower mass bound in tonnes, upper mass bound, lower wingspan
# bound in metres, upper wingspan bound, the types named in the scheme itself
WAKE_CATEGORY_TABLE = [
    ("A", "Super Heavy", 100.0, None, 72.0, None, ["A388", "A124"]),
    ("B", "Upper Heavy", 100.0, None, 52.0, 72.0, []),
    ("C", "Lower Heavy", 100.0, None, None, 52.0, []),
    ("D", "Upper Medium", 15.0, 100.0, 32.0, None, []),
    ("E", "Lower Medium", 15.0, 100.0, None, 32.0, []),
    ("F", "Light", None, 15.0, None, None, []),
]

# Arrival separation in nautical miles, leader category to follower category.
# A null is no wake constraint at all, where only the radar minimum applies.
ARRIVAL_SEPARATION_NM = {
    "A": {"A": 3.0, "B": 4.0, "C": 5.0, "D": 5.0, "E": 6.0, "F": 8.0},
    "B": {"A": None, "B": 3.0, "C": 4.0, "D": 4.0, "E": 5.0, "F": 7.0},
    "C": {"A": None, "B": None, "C": 3.0, "D": 3.0, "E": 4.0, "F": 6.0},
    "D": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": 5.0},
    "E": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": 4.0},
    "F": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": None},
}

# Departure separation in seconds, leader category to follower category.
DEPARTURE_SEPARATION_SECONDS = {
    "A": {"A": 100, "B": 120, "C": 140, "D": 160, "E": 180, "F": 180},
    "B": {"A": None, "B": 80, "C": 100, "D": 120, "E": 140, "F": 160},
    "C": {"A": None, "B": None, "C": 80, "D": 80, "E": 100, "F": 120},
    "D": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": 120},
    "E": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": 100},
    "F": {"A": None, "B": None, "C": None, "D": None, "E": None, "F": None},
}

# category, landing runway occupancy seconds, departure runway occupancy
# seconds, approach speed in knots
CATEGORY_PERFORMANCE = {
    "A": (62, 55, 150.0),
    "B": (58, 52, 145.0),
    "C": (54, 48, 140.0),
    "D": (48, 42, 135.0),
    "E": (42, 36, 125.0),
    "F": (36, 30, 100.0),
}

# icao type, name, maximum take-off mass in tonnes, wingspan in metres, seats,
# the category the operator declares, minimum ground minutes
AIRCRAFT_TABLE = [
    ("A388", "Airbus A380-800", 575.0, 79.75, 517, "A", 100),
    ("B744", "Boeing 747-400", 396.9, 64.44, 416, "B", 95),
    ("B748", "Boeing 747-8", 447.7, 68.45, 467, "B", 95),
    ("B77W", "Boeing 777-300ER", 351.5, 64.80, 396, "B", 90),
    ("B77L", "Boeing 777-200LR", 347.8, 64.80, 301, "B", 90),
    ("B772", "Boeing 777-200", 247.2, 60.93, 314, "B", 85),
    ("B789", "Boeing 787-9", 254.0, 60.12, 296, "B", 75),
    ("B788", "Boeing 787-8", 227.9, 60.12, 248, "B", 70),
    ("B78X", "Boeing 787-10", 254.0, 60.12, 336, "B", 80),
    ("A359", "Airbus A350-900", 283.0, 64.75, 325, "B", 80),
    ("A35K", "Airbus A350-1000", 319.0, 64.75, 366, "B", 85),
    ("A332", "Airbus A330-200", 242.0, 60.30, 247, "B", 70),
    ("A333", "Airbus A330-300", 242.0, 60.30, 277, "B", 75),
    ("A339", "Airbus A330-900neo", 251.0, 64.00, 287, "B", 75),
    ("A343", "Airbus A340-300", 276.5, 60.30, 295, "B", 80),
    ("A346", "Airbus A340-600", 380.0, 63.45, 380, "B", 85),
    ("B763", "Boeing 767-300ER", 186.9, 47.57, 269, "C", 60),
    ("B764", "Boeing 767-400ER", 204.1, 51.92, 304, "C", 65),
    ("B752", "Boeing 757-200", 115.7, 38.05, 200, "C", 45),
    ("B753", "Boeing 757-300", 123.6, 38.05, 243, "C", 50),
    ("A310", "Airbus A310-300", 164.0, 43.90, 220, "C", 60),
    ("A321", "Airbus A321-200", 93.5, 35.80, 220, "D", 45),
    ("A21N", "Airbus A321neo", 97.0, 35.80, 232, "D", 45),
    ("A320", "Airbus A320-200", 78.0, 35.80, 180, "D", 40),
    ("A20N", "Airbus A320neo", 79.0, 35.80, 186, "D", 40),
    ("A319", "Airbus A319-100", 75.5, 35.80, 144, "D", 35),
    ("B738", "Boeing 737-800", 79.0, 35.79, 189, "D", 40),
    ("B38M", "Boeing 737 MAX 8", 82.2, 35.92, 189, "D", 40),
    ("B739", "Boeing 737-900ER", 85.1, 35.79, 215, "D", 45),
    ("A220", "Airbus A220-300", 70.9, 35.10, 145, "D", 35),
    ("E195", "Embraer 195-E2", 61.5, 35.10, 132, "D", 35),
    ("E190", "Embraer 190", 51.8, 28.72, 100, "E", 30),
    ("E170", "Embraer 170", 37.2, 26.00, 76, "E", 30),
    ("CRJ9", "Bombardier CRJ900", 38.3, 24.85, 90, "E", 30),
    ("AT76", "ATR 72-600", 23.0, 27.05, 72, "E", 25),
    ("DH8D", "De Havilland Dash 8-400", 29.3, 28.42, 78, "E", 25),
    ("PC12", "Pilatus PC-12", 4.74, 16.28, 9, "F", 20),
    ("B350", "Beechcraft King Air 350", 6.8, 17.65, 11, "F", 20),
]


# icao, iata, name, city, runways as (designator, length in metres, mode,
# declared movements an hour), stands, wide-body stands, remote stands,
# non-Schengen share of stands
AIRPORT_TABLE = [
    ("EGLL", "LHR", "Heathrow", "London",
     [("27L", 3660, "ARRIVAL", 46), ("27R", 3902, "DEPARTURE", 46),
      ("09L", 3902, "MIXED", 44), ("09R", 3660, "MIXED", 44)], 148, 86, 24, 0.55),
    ("EHAM", "AMS", "Schiphol", "Amsterdam",
     [("18R", 3800, "ARRIVAL", 38), ("36L", 3800, "DEPARTURE", 38),
      ("06", 3500, "MIXED", 36), ("24", 3500, "MIXED", 36),
      ("18C", 3300, "MIXED", 34), ("09", 3453, "MIXED", 32)], 146, 76, 30, 0.42),
    ("LFPG", "CDG", "Charles de Gaulle", "Paris",
     [("26L", 2700, "ARRIVAL", 40), ("26R", 4215, "DEPARTURE", 40),
      ("27L", 4200, "ARRIVAL", 40), ("27R", 2700, "DEPARTURE", 40)], 158, 92, 34,
     0.46),
    ("EDDF", "FRA", "Frankfurt", "Frankfurt",
     [("25C", 4000, "MIXED", 38), ("25L", 4000, "ARRIVAL", 36),
      ("25R", 2800, "ARRIVAL", 32), ("18", 4000, "DEPARTURE", 34)], 142, 80, 28,
     0.40),
    ("LEMD", "MAD", "Barajas", "Madrid",
     [("32L", 3500, "ARRIVAL", 34), ("32R", 4100, "DEPARTURE", 34),
      ("36L", 3500, "ARRIVAL", 34), ("36R", 4350, "DEPARTURE", 34)], 136, 66, 32,
     0.38),
    ("EGKK", "LGW", "Gatwick", "London",
     [("26L", 3316, "MIXED", 55)], 96, 40, 20, 0.52),
]

AIRLINE_FIRST = ["Northvale", "Calder", "Brightwater", "Suncross", "Marisol",
                 "Harrowfield", "Lindmere", "Greyvale", "Aquilon", "Pellar",
                 "Trevanna", "Oakmoor", "Sablewing", "Verdanta", "Kestrel",
                 "Halcyon", "Meridia", "Fennwick", "Ostara", "Caldaris"]
AIRLINE_KIND = [("Airways", "FULL_SERVICE"), ("Air", "FULL_SERVICE"),
                ("Express", "LOW_COST"), ("Connect", "REGIONAL"),
                ("Cargo", "CARGO")]

# scenario, weight, the streams it can be dealt to. A take-off time cannot be
# missed by an arrival and a stand cannot be double booked by a departure, so a
# scenario that only means something in one stream says so here.
SCENARIO_WEIGHTS = [
    ("CLEAN", 1700, ("ARR", "DEP")),
    ("MISDECLARED_CATEGORY", 210, ("ARR", "DEP")),
    ("TIGHT_WAKE", 340, ("ARR",)),
    ("TIGHT_RADAR", 260, ("ARR",)),
    ("TIGHT_DEPARTURE", 340, ("DEP",)),
    ("OCCUPANCY_CLASH", 260, ("DEP",)),
    ("WASTED_GAP", 420, ("ARR", "DEP")),
    ("CTOT_MISSED", 300, ("DEP",)),
    ("REGULATED_NO_CTOT", 210, ("DEP",)),
    ("TSAT_BEFORE_TOBT", 210, ("DEP",)),
    ("EARLY_TOBT", 230, ("DEP",)),
    ("ODD_TAXI_TIME", 240, ("DEP",)),
    ("STAND_TOO_SMALL", 230, ("ARR", "DEP")),
    ("STAND_WINGSPAN", 210, ("ARR", "DEP")),
    ("ADJACENT_BLOCKED", 250, ("ARR",)),
    ("BORDER_MISMATCH", 230, ("ARR", "DEP")),
    ("STAND_CLASH", 260, ("ARR",)),
    ("REMOTE_WIDEBODY", 230, ("ARR",)),
    ("SHORT_GROUND_TIME", 250, ("ARR",)),
    ("TOW_NEEDED", 230, ("ARR",)),
    ("RUNWAY_MODE", 200, ("ARR", "DEP")),
    ("BIN_OVERLOAD", 300, ("ARR", "DEP")),
]


# --------------------------------------------------------------------------- #
# The separation and sequencing rules (identical to the service's)            #
# --------------------------------------------------------------------------- #
def wake_category_for(mtow_tonnes: float, wingspan_m: float,
                      aircraft_type: str) -> str:
    """The RECAT-EU category an aircraft is in, from its mass and its wingspan.

    The scheme is not a lookup table of type designators: it is two bounds. Above a
    hundred tonnes the wingspan decides whether an aircraft is upper or lower heavy;
    below it, whether it is upper or lower medium. Two named types are super heavy
    whatever the bounds would otherwise say.
    """
    for category, _, low_mass, high_mass, low_span, high_span, named \
            in WAKE_CATEGORY_TABLE:
        if aircraft_type in named:
            return category
    if mtow_tonnes < 15.0:
        return "F"
    if mtow_tonnes >= 100.0:
        return "B" if wingspan_m > 52.0 else "C"
    return "D" if wingspan_m > 32.0 else "E"


def arrival_separation_nm(leader: str, follower: str) -> float | None:
    """The wake distance a follower must keep, or nothing where none applies."""
    return ARRIVAL_SEPARATION_NM[leader][follower]


def departure_separation_seconds(leader: str, follower: str) -> int | None:
    return DEPARTURE_SEPARATION_SECONDS[leader][follower]


def distance_to_seconds(distance_nm: float, approach_speed_knots: float) -> float:
    """A distance minimum is flown, so what a controller works to is a time.

    The follower's approach speed is what turns one into the other, which is why the
    same pair of categories costs more runway time behind a slow aeroplane than
    behind a fast one.
    """
    return distance_nm / approach_speed_knots * 3600.0


def track_divergence(first: int, second: int) -> float:
    """The angle between two departure tracks, which is never more than 180."""
    difference = abs(first - second) % 360
    return float(difference if difference <= 180 else 360 - difference)


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
CODE_LETTER_SPAN = {"A": 15.0, "B": 24.0, "C": 36.0, "D": 52.0, "E": 65.0,
                    "F": 80.0}
CODE_LETTER_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}


def code_letter_for(wingspan_m: float) -> str:
    for letter in ("A", "B", "C", "D", "E", "F"):
        if wingspan_m <= CODE_LETTER_SPAN[letter]:
            return letter
    return "F"


def build_wake_categories() -> list[dict[str, Any]]:
    out = []
    for (category, name, low_mass, high_mass, low_span, high_span, named) \
            in WAKE_CATEGORY_TABLE:
        landing, departing, speed = CATEGORY_PERFORMANCE[category]
        out.append({
            "category": category, "name": name,
            "mtow_from_tonnes": low_mass, "mtow_to_tonnes": high_mass,
            "wingspan_from_m": low_span, "wingspan_to_m": high_span,
            "named_types": list(named),
            "landing_occupancy_seconds": landing,
            "departure_occupancy_seconds": departing,
            "approach_speed_knots": speed,
            "note": f"{name}: "
                    + (f"named types {', '.join(named)}" if named else
                       (f"from {low_mass} tonnes" if low_mass else "under "
                        f"{high_mass} tonnes")
                       + (f", wingspan over {low_span} m" if low_span else "")
                       + (f", wingspan up to {high_span} m" if high_span else ""))
                    + f"; {landing} seconds on the runway landing, approach speed "
                      f"{speed} knots.",
        })
    return out


def build_aircraft_types() -> list[dict[str, Any]]:
    out = []
    for (code, name, mtow, span, seats, declared, ground) in AIRCRAFT_TABLE:
        derived = wake_category_for(mtow, span, code)
        landing, departing, speed = CATEGORY_PERFORMANCE[derived]
        out.append({
            "aircraft_type": code, "name": name, "mtow_tonnes": mtow,
            "wingspan_m": span, "seats": seats,
            "declared_wake_category": declared,
            "code_letter": code_letter_for(span),
            "landing_occupancy_seconds": landing,
            "departure_occupancy_seconds": departing,
            "approach_speed_knots": speed,
            "minimum_ground_minutes": ground,
            "note": f"{name}: {mtow} tonnes, {span} m wingspan, aerodrome code "
                    f"letter {code_letter_for(span)}.",
        })
    return out


def build_airports() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    airports = []
    runways = []
    for (icao, iata, name, city, runway_rows, stands, wide, remote,
         external_share) in AIRPORT_TABLE:
        airports.append({
            "icao": icao, "iata": iata, "name": name, "city": city,
            "runway_count": len(runway_rows),
            "stand_count": stands, "wide_body_stands": wide,
            "remote_stands": remote,
            "external_border_share": external_share,
            "note": f"{name} ({iata}): {len(runway_rows)} runway(s), {stands} "
                    f"stands of which {wide} take a wide body and {remote} are "
                    "remote.",
        })
        for designator, length, mode, capacity in runway_rows:
            heading = int(designator[:2]) * 10
            runways.append({
                "runway_id": f"{icao}-{designator}",
                "airport_icao": icao, "designator": designator,
                "length_m": length, "mode": mode,
                "declared_movements_per_hour": capacity,
                "initial_track_degrees": heading,
                "note": f"{designator} at {icao}: {length} m, {mode.lower()} "
                        f"only, {capacity} movements an hour declared."
                        if mode != "MIXED" else
                        f"{designator} at {icao}: {length} m, mixed mode, "
                        f"{capacity} movements an hour declared.",
            })
    return airports, runways


def build_stands(rng: random.Random,
                 airports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for airport in airports:
        total = airport["stand_count"]
        wide = airport["wide_body_stands"]
        remote = airport["remote_stands"]
        for index in range(total):
            is_remote = index >= total - remote
            # A remote hardstand is often the only place a wide body can go when
            # the piers are full, so roughly half of them are built to take one.
            # Letting the remote stands all be narrow-body stands would make a
            # wide body on a remote stand impossible rather than a finding.
            is_wide = index < wide or (is_remote and rng.random() < 0.45)
            if is_wide:
                letter = rng.choices(["E", "F", "D"], weights=[66, 20, 14], k=1)[0]
            else:
                letter = rng.choices(["C", "D"], weights=[78, 22], k=1)[0]
            nominal_span = CODE_LETTER_SPAN[letter]
            # Stands carry their own wingspan limit as well as a code letter,
            # because a stand can be short of clearance on one side even where the
            # code letter says the aircraft fits.
            span_limit = round(nominal_span * rng.choices(
                [1.0, 0.95, 0.88], weights=[80, 12, 8], k=1)[0], 2)
            # Most stands at a European hub are swing stands, usable for either
            # border regime, because the alternative is an apron that is half
            # empty whenever the traffic mix moves.
            roll = rng.random()
            if roll < 0.46:
                border = "BOTH"
            elif roll < 0.46 + airport["external_border_share"] * 0.54:
                border = "EXTERNAL"
            else:
                border = "INTERNAL"
            mars = letter in ("E", "F") and rng.random() < 0.34
            out.append({
                "stand_id": f"{airport['icao']}-S{index + 1:03d}",
                "airport_icao": airport["icao"],
                "code_letter": letter,
                "max_wingspan_m": span_limit,
                "contact": not is_remote,
                "border_regime": border,
                "multi_aircraft_ramp": mars,
                "adjacent_stand_ids": [],
                "nominal_taxi_minutes": rng.randint(6, 24),
                "note": f"Stand {index + 1} at {airport['icao']}: code {letter}, "
                        f"wingspan limit {span_limit} m, "
                        + ("contact" if not is_remote else "remote")
                        + f", {border.lower()} border.",
            })
        # A multi-aircraft ramp stand shares its pavement with the stands beside
        # it, so one large aircraft on it takes them out of use.
        owned = [s for s in out if s["airport_icao"] == airport["icao"]]
        for position, stand in enumerate(owned):
            if not stand["multi_aircraft_ramp"]:
                continue
            neighbours = []
            for offset in (-1, 1):
                other = position + offset
                if 0 <= other < len(owned) \
                        and not owned[other]["multi_aircraft_ramp"]:
                    neighbours.append(owned[other]["stand_id"])
            stand["adjacent_stand_ids"] = neighbours
    return out


def build_airlines(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    used: set[str] = set()
    for index in range(60):
        first = AIRLINE_FIRST[index % len(AIRLINE_FIRST)]
        suffix, kind = AIRLINE_KIND[(index // len(AIRLINE_FIRST))
                                    % len(AIRLINE_KIND)]
        designator = f"{first[:2].upper()}{suffix[0].upper()}"
        while designator in used:
            designator = f"{first[:2].upper()}{rng.choice('XYZQJ')}"
        used.add(designator)
        out.append({
            "airline_id": f"AL-{index + 6001}", "name": f"{first} {suffix}",
            "designator": designator, "business_model": kind,
            "note": f"{first} {suffix}: invented carrier.",
        })
    return out


# --------------------------------------------------------------------------- #
# The record set: one operational day at each airport                        #
# --------------------------------------------------------------------------- #
AIRPORT_MOVEMENT_SHARE = {"EGLL": 1300, "EHAM": 1250, "LFPG": 1300,
                          "EDDF": 1150, "LEMD": 1050, "EGKK": 450}
DAY_START_MINUTE = 5 * 60
DAY_END_MINUTE = 23 * 60 + 30
TYPE_WEIGHTS = {"A": 2, "B": 16, "C": 8, "D": 54, "E": 18, "F": 2}


def draw_type(rng: random.Random, aircraft: list[dict[str, Any]],
              category: str | None = None) -> dict[str, Any]:
    if category is not None:
        pool = [t for t in aircraft if t["declared_wake_category"] == category]
        return rng.choice(pool or aircraft)
    wanted = rng.choices(list(TYPE_WEIGHTS), weights=list(TYPE_WEIGHTS.values()),
                         k=1)[0]
    pool = [t for t in aircraft if t["declared_wake_category"] == wanted]
    return rng.choice(pool or aircraft)


def wake_gap_seconds(leader_category: str, follower_category: str, stream: str,
                     follower_speed_knots: float, divergent: bool) -> float:
    """What the wake minimum alone costs in seconds, or zero where none applies.

    Most pairs of medium aircraft have no wake minimum between them at all, and the
    matrices say so with a null rather than with a small number. Reading a null as a
    zero distance would be the same arithmetic and a different claim: that the
    constraint exists and happens to be free.
    """
    if stream == "ARR":
        wake_nm = arrival_separation_nm(leader_category, follower_category)
        return (distance_to_seconds(wake_nm, follower_speed_knots)
                if wake_nm is not None else 0.0)
    seconds = departure_separation_seconds(leader_category, follower_category)
    if seconds is None:
        return 0.0
    value = float(seconds)
    if divergent:
        value = max(0.0, value - DIVERGENT_DEPARTURE_CREDIT_SECONDS)
    return value


def weighted_category(rng: random.Random, options: list[str]) -> str | None:
    """Choose among candidate categories in proportion to how common they are.

    Choosing uniformly would fill the tight-separation scenarios with wide bodies,
    because half the categories are heavy. The fleet mix is not uniform and the
    stands are not built for one that is.
    """
    if not options:
        return None
    return rng.choices(options, weights=[TYPE_WEIGHTS[c] for c in options],
                       k=1)[0]


def required_gap_seconds(leader_category: str, follower_category: str,
                         stream: str, leader_occupancy_seconds: float,
                         follower_speed_knots: float,
                         divergent: bool) -> tuple[float, str]:
    """What the sequence owes between two movements, and which rule sets it.

    Three constraints run in parallel and the largest wins. The wake minimum is read
    off the declared categories, because a declaration is what a controller works
    to; the radar minimum and the runway occupancy are read off the aircraft
    themselves, because no amount of paperwork changes how fast one flies or how
    long it takes to vacate.
    """
    wake = wake_gap_seconds(leader_category, follower_category, stream,
                            follower_speed_knots, divergent)
    occupancy = float(leader_occupancy_seconds)
    radar = (distance_to_seconds(MINIMUM_RADAR_SEPARATION_NM,
                                 follower_speed_knots)
             if stream == "ARR" else 0.0)
    best = max(wake, occupancy, radar)
    if wake > 0.0 and wake >= best:
        return best, "WAKE"
    if radar > 0.0 and radar >= best:
        return best, "RADAR"
    return best, "OCCUPANCY"


def wake_biting_followers(leader_category: str, stream: str,
                          divergent: bool) -> list[str]:
    """The follower categories behind which the wake minimum is what binds.

    A scenario that wants to infringe a wake minimum has to put an aircraft behind a
    leader that actually generates one. Behind a lower medium there is nothing to
    infringe, so asking for a tight wake pair there would quietly produce a clean
    record with a misleading label on it.
    """
    landing, departing, _ = CATEGORY_PERFORMANCE[leader_category]
    occupancy = float(landing if stream == "ARR" else departing)
    out = []
    for follower in "ABCDEF":
        _, _, follower_speed = CATEGORY_PERFORMANCE[follower]
        _, binding = required_gap_seconds(leader_category, follower, stream,
                                          occupancy, follower_speed, divergent)
        if binding == "WAKE":
            out.append(follower)
    return out


def wake_free_followers(leader_category: str, stream: str) -> list[str]:
    """Follower categories with no wake minimum behind this leader at all."""
    return [follower for follower in "ABCDEF"
            if wake_gap_seconds(leader_category, follower, stream, 135.0, False)
            == 0.0]


# --------------------------------------------------------------------------- #
# Scenario dealing                                                            #
# --------------------------------------------------------------------------- #
def scenario_queues(count: int, arrivals: int, departures: int,
                    rng: random.Random) -> dict[str, list[str]]:
    """Deal the scenarios into one queue per stream.

    A departure-only defect dealt onto an arrival is not a defect: there is no
    take-off time to miss and no start-up approval to issue early. Dealing the two
    streams separately is what keeps every scenario in the file consequential.
    """
    total_weight = sum(weight for _, weight, _ in SCENARIO_WEIGHTS)
    queues = {"ARR": [], "DEP": []}
    for name, weight, streams in SCENARIO_WEIGHTS:
        if name == "CLEAN":
            continue
        wanted = int(round(count * weight / total_weight))
        if streams == ("ARR",):
            queues["ARR"].extend([name] * wanted)
        elif streams == ("DEP",):
            queues["DEP"].extend([name] * wanted)
        else:
            share = int(round(wanted * arrivals / max(1, arrivals + departures)))
            queues["ARR"].extend([name] * share)
            queues["DEP"].extend([name] * (wanted - share))
    for stream, total in (("ARR", arrivals), ("DEP", departures)):
        queue = queues[stream]
        rng.shuffle(queue)
        while len(queue) > total:
            queue.pop()
        queue.extend(["CLEAN"] * (total - len(queue)))
        rng.shuffle(queue)
        queues[stream] = cluster_scenario(queue, "BIN_OVERLOAD", 16, rng)
    return queues


def cluster_scenario(queue: list[str], name: str, size: int,
                     rng: random.Random) -> list[str]:
    """Place a scenario that only bites in company in company.

    One movement at the minimum spacing does not overload a quarter hour. Sixteen in
    a row do, which is why the overload scenario is dealt out in blocks instead of
    being shuffled one at a time through an eighteen-hour day.
    """
    rest = [item for item in queue if item != name]
    held = [item for item in queue if item == name]
    blocks = [held[start:start + size] for start in range(0, len(held), size)]
    for block in reversed(blocks):
        position = rng.randrange(len(rest) + 1)
        rest[position:position] = block
    return rest


def airport_shares(count: int,
                   airports: list[dict[str, Any]]) -> dict[str, int]:
    """Split the record count across the airports, to the record."""
    total = sum(AIRPORT_MOVEMENT_SHARE[a["icao"]] for a in airports)
    shares: dict[str, int] = {}
    assigned = 0
    for position, airport in enumerate(airports):
        icao = airport["icao"]
        if position == len(airports) - 1:
            shares[icao] = max(2, count - assigned)
        else:
            shares[icao] = max(
                2, int(round(count * AIRPORT_MOVEMENT_SHARE[icao] / total)))
            assigned += shares[icao]
    return shares


def stream_targets(wanted: int, arrival_runways: list[dict[str, Any]],
                   departure_runways: list[dict[str, Any]]
                   ) -> list[tuple[str, dict[str, Any], int]]:
    """How many movements each runway carries in each stream, exactly."""
    out = []
    totals = {"ARR": wanted - wanted // 2, "DEP": wanted // 2}
    for stream, pool in (("ARR", arrival_runways), ("DEP", departure_runways)):
        if not pool:
            continue
        base, extra = divmod(totals[stream], len(pool))
        for position, runway in enumerate(pool):
            out.append((stream, runway, base + (1 if position < extra else 0)))
    return out


def declared_headway_seconds(runway: dict[str, Any],
                             stream: str) -> float | None:
    """The headway one stream of this runway is declared to deliver.

    A declared hourly capacity is a statement about headway: forty-six movements
    an hour is a movement every seventy-eight seconds, which at a hundred and
    thirty-five knots is very nearly the three-mile radar minimum. On a mixed-mode
    runway the declaration covers arrivals and departures together, so one
    stream's share of it is half.

    A runway not declared for the stream at all has no headway for it. That is why
    a wrong-mode movement is reported as a mode error and not also as capacity
    lost in a stream the runway was never going to serve.
    """
    if (stream == "ARR" and runway["mode"] == "DEPARTURE") \
            or (stream == "DEP" and runway["mode"] == "ARRIVAL"):
        return None
    share = 2.0 if runway["mode"] == "MIXED" else 1.0
    return 3600.0 / runway["declared_movements_per_hour"] * share


def stream_spacing(runway: dict[str, Any], stream: str, movements: int) -> float:
    """The mean headway a runway stream is planned to, from its own declaration.

    Planning a little under the declaration is what leaves the file with a
    schedule that is busy rather than one that is impossible, and it is why a
    runway here is in use for a block of the day rather than all of it: real
    runway configurations change through the day.
    """
    target = declared_headway_seconds(runway, stream) * CAPACITY_HEADROOM
    available = float((DAY_END_MINUTE - DAY_START_MINUTE) * 60)
    return max(40.0, min(target, available / max(1, movements)))


# --------------------------------------------------------------------------- #
# The record set: one operational day at each airport                        #
# --------------------------------------------------------------------------- #
def plan_stream(rng: random.Random, runway: dict[str, Any], stream: str,
                movements: int, aircraft: list[dict[str, Any]],
                by_type: dict[str, dict[str, Any]],
                queue: list[str], cursor: int) -> tuple[list[dict[str, Any]], int]:
    """One runway, one stream, one block of the day, movement by movement."""
    headway = declared_headway_seconds(runway, stream)
    spacing = stream_spacing(runway, stream, movements)
    available = float((DAY_END_MINUTE - DAY_START_MINUTE) * 60)
    room = max(0.0, available - spacing * movements)
    clock = DAY_START_MINUTE * 60 + rng.uniform(0.0, room)
    entries: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None

    for _ in range(movements):
        scenario = queue[cursor % len(queue)]
        cursor += 1
        leader_declared = previous["declared_category"] if previous else None
        track = (runway["initial_track_degrees"]
                 + rng.choice([0, 0, 0, 15, 30, 50, 70, 90, 120]))
        divergent = (previous is not None and stream == "DEP"
                     and track_divergence(previous["departure_track_degrees"],
                                          track) >= DIVERGENT_TRACK_DEGREES)

        wanted_category = None
        if scenario in ("TIGHT_WAKE", "TIGHT_DEPARTURE") \
                and leader_declared is not None:
            wanted_category = weighted_category(
                rng, wake_biting_followers(leader_declared, stream, divergent))
        elif scenario in ("TIGHT_RADAR", "OCCUPANCY_CLASH") \
                and leader_declared is not None:
            wanted_category = weighted_category(
                rng, wake_free_followers(leader_declared, stream))
        elif scenario == "REMOTE_WIDEBODY":
            wanted_category = "B"
        elif scenario == "ADJACENT_BLOCKED":
            wanted_category = weighted_category(rng, ["A", "B"])
        elif scenario == "STAND_TOO_SMALL":
            # The stands at these airports start at code C, so an aircraft that
            # is itself code C cannot be put on a stand too small for it, and a
            # lower medium is a code C aircraft about half the time.
            wanted_category = weighted_category(rng, ["B", "C"])
        kind = draw_type(rng, aircraft, wanted_category)

        declared = kind["declared_wake_category"]
        if scenario == "MISDECLARED_CATEGORY":
            order = "ABCDEF"
            position = order.index(declared)
            options = [order[other] for other in (position - 1, position + 1)
                       if 0 <= other < len(order)]
            declared = rng.choice(options)

        if previous is None:
            required, binding = 0.0, "NONE"
            wake = 0.0
            occupancy = 0.0
            radar = 0.0
            gap = 0.0
        else:
            leader_kind = by_type[previous["aircraft_type"]]
            occupancy = float(leader_kind["landing_occupancy_seconds"]
                              if stream == "ARR"
                              else leader_kind["departure_occupancy_seconds"])
            radar = (distance_to_seconds(MINIMUM_RADAR_SEPARATION_NM,
                                         kind["approach_speed_knots"])
                     if stream == "ARR" else 0.0)
            wake = wake_gap_seconds(leader_declared, declared, stream,
                                    kind["approach_speed_knots"], divergent)
            required, binding = required_gap_seconds(
                leader_declared, declared, stream, occupancy,
                kind["approach_speed_knots"], divergent)
            gap = plan_gap(rng, scenario, stream, spacing, headway, required,
                           wake, radar, occupancy)
        if clock + gap > LATEST_MOVEMENT_SECOND:
            gap = required + rng.uniform(4.0, 16.0)
        clock += gap

        entry = {
            "scenario": scenario, "stream": stream, "runway": runway,
            "aircraft_type": kind["aircraft_type"], "seconds": clock,
            "declared_category": declared,
            "departure_track_degrees": track,
        }
        entries.append(entry)
        previous = entry
    return entries, cursor


def plan_gap(rng: random.Random, scenario: str, stream: str, spacing: float,
             headway: float, required: float, wake: float, radar: float,
             occupancy: float) -> float:
    """The gap a scenario asks for, and nothing wider than it asks for.

    Every tightened gap here is tightened against exactly one constraint and left
    clear of the other two, so that the record carries the finding it was dealt and
    not a pile of collateral ones. Where the constraint the scenario wants to
    infringe does not exist for this pair, the gap falls back to the clean rule
    rather than being forced: a mislabelled clean record is worse than one fewer
    infringement.
    """
    clean = max(spacing * rng.uniform(0.86, 1.14), required + rng.uniform(4.0, 20.0))
    if scenario == "TIGHT_WAKE" and stream == "ARR" and wake > 0.0:
        floor = max(radar, occupancy) + 3.0
        gap = max(floor, wake - rng.uniform(10.0, 40.0))
        return gap if gap < wake - 1.0 else clean
    if scenario == "TIGHT_DEPARTURE" and stream == "DEP" and wake > 0.0:
        gap = max(occupancy + 3.0, wake - rng.uniform(12.0, 45.0))
        return gap if gap < wake - 1.0 else clean
    if scenario == "TIGHT_RADAR" and stream == "ARR" and wake == 0.0:
        gap = max(occupancy + 2.0, radar - rng.uniform(8.0, 28.0))
        return gap if gap < radar - 1.0 else clean
    if scenario == "OCCUPANCY_CLASH" and stream == "DEP" and wake == 0.0:
        gap = max(wake, occupancy - rng.uniform(5.0, 20.0))
        return gap if gap < occupancy - 1.0 else clean
    if scenario == "WASTED_GAP":
        return max(required, headway) + rng.uniform(WASTED_GAP_SECONDS + 40.0,
                                                    480.0)
    if scenario == "BIN_OVERLOAD":
        return max(required + 2.0, 18.0)
    return clean


def stand_overlaps(busy: dict[str, list[tuple[datetime, datetime]]],
                   stand_id: str, start: datetime, end: datetime) -> bool:
    for other_start, other_end in busy[stand_id]:
        if start < other_end and other_start < end:
            return True
    return False


def stand_fits(stand: dict[str, Any], kind: dict[str, Any]) -> bool:
    return (CODE_LETTER_ORDER[stand["code_letter"]]
            >= CODE_LETTER_ORDER[kind["code_letter"]]
            and stand["max_wingspan_m"] >= kind["wingspan_m"])


def pick_stand(rng: random.Random, scenario: str, stream: str,
               kind: dict[str, Any], border: str, stands: list[dict[str, Any]],
               busy: dict[str, list[tuple[datetime, datetime]]],
               start: datetime, end: datetime) -> dict[str, Any]:
    """Put the aircraft on a stand that is wrong in exactly the intended way.

    The clean path is the fussy one: it wants a stand that fits the code letter and
    the wingspan, matches the border regime, is free for the whole of the ground
    time, is a contact stand if the aircraft is big enough that a remote one would
    be a finding, and is not a shared ramp whose neighbour is occupied. Anything
    less careful and a clean record arrives carrying three stand findings nobody
    asked for.
    """
    def free(stand: dict[str, Any]) -> bool:
        return stream != "ARR" or not stand_overlaps(busy, stand["stand_id"],
                                                     start, end)

    def neighbour_clear(stand: dict[str, Any]) -> bool:
        if CODE_LETTER_ORDER[kind["code_letter"]] < 5 \
                or not stand["multi_aircraft_ramp"]:
            return True
        return not any(stand_overlaps(busy, neighbour, start, end)
                       for neighbour in stand["adjacent_stand_ids"])

    fitting = [s for s in stands if stand_fits(s, kind)]
    if scenario == "STAND_TOO_SMALL":
        wrong = [s for s in stands
                 if CODE_LETTER_ORDER[s["code_letter"]]
                 < CODE_LETTER_ORDER[kind["code_letter"]] and free(s)]
        matched = [s for s in wrong if s["border_regime"] in (border, "BOTH")]
        if matched or wrong:
            return rng.choice(matched or wrong)
    elif scenario == "STAND_WINGSPAN":
        wrong = [s for s in stands
                 if CODE_LETTER_ORDER[s["code_letter"]]
                 >= CODE_LETTER_ORDER[kind["code_letter"]]
                 and s["max_wingspan_m"] < kind["wingspan_m"] and free(s)]
        matched = [s for s in wrong if s["border_regime"] in (border, "BOTH")]
        if matched or wrong:
            return rng.choice(matched or wrong)
    elif scenario == "BORDER_MISMATCH":
        wrong = [s for s in fitting
                 if s["border_regime"] not in (border, "BOTH") and free(s)]
        if wrong:
            return rng.choice(wrong)
    elif scenario == "ADJACENT_BLOCKED" and stream == "ARR":
        wrong = [s for s in fitting
                 if s["multi_aircraft_ramp"] and s["adjacent_stand_ids"]
                 and free(s) and not neighbour_clear(s)]
        matched = [s for s in wrong if s["border_regime"] in (border, "BOTH")]
        if matched or wrong:
            return rng.choice(matched or wrong)
    elif scenario == "STAND_CLASH" and stream == "ARR":
        wrong = [s for s in fitting
                 if not free(s) and neighbour_clear(s)
                 and not (kind["seats"] >= REMOTE_WIDEBODY_SEATS
                          and not s["contact"])]
        matched = [s for s in wrong if s["border_regime"] in (border, "BOTH")]
        if matched or wrong:
            return rng.choice(matched or wrong)
    elif scenario == "REMOTE_WIDEBODY" and stream == "ARR" \
            and kind["seats"] >= REMOTE_WIDEBODY_SEATS:
        wrong = [s for s in fitting
                 if not s["contact"] and free(s) and neighbour_clear(s)]
        matched = [s for s in wrong if s["border_regime"] in (border, "BOTH")]
        if matched or wrong:
            return rng.choice(matched or wrong)

    wants_contact = kind["seats"] >= REMOTE_WIDEBODY_SEATS and stream == "ARR"
    ladders = [
        [s for s in fitting if s["border_regime"] in (border, "BOTH") and free(s)
         and neighbour_clear(s) and (s["contact"] or not wants_contact)],
        [s for s in fitting if s["border_regime"] in (border, "BOTH") and free(s)
         and (s["contact"] or not wants_contact)],
        [s for s in fitting if s["border_regime"] in (border, "BOTH") and free(s)],
        [s for s in fitting if free(s) and (s["contact"] or not wants_contact)],
        [s for s in fitting if free(s)],
        fitting,
        stands,
    ]
    for ladder in ladders:
        if ladder:
            return rng.choice(ladder)
    return stands[0]


def build_movements(rng: random.Random, airports: list[dict[str, Any]],
                    runways: list[dict[str, Any]], stands: list[dict[str, Any]],
                    aircraft: list[dict[str, Any]], airlines: list[dict[str, Any]],
                    count: int, anchor: datetime) -> list[dict[str, Any]]:
    by_type = {t["aircraft_type"]: t for t in aircraft}
    stands_by_airport: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stand in stands:
        stands_by_airport[stand["airport_icao"]].append(stand)
    runways_by_airport: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for runway in runways:
        runways_by_airport[runway["airport_icao"]].append(runway)

    shares = airport_shares(count, airports)
    targets: dict[str, list[tuple[str, dict[str, Any], int]]] = {}
    arrivals = 0
    departures = 0
    for airport in airports:
        icao = airport["icao"]
        own = runways_by_airport[icao]
        arrival_runways = [r for r in own if r["mode"] in ("ARRIVAL", "MIXED")]
        departure_runways = [r for r in own if r["mode"] in ("DEPARTURE", "MIXED")]
        targets[icao] = stream_targets(shares[icao], arrival_runways,
                                       departure_runways)
        for stream, _, movements in targets[icao]:
            if stream == "ARR":
                arrivals += movements
            else:
                departures += movements

    queues = scenario_queues(count, arrivals, departures, rng)
    cursors = {"ARR": 0, "DEP": 0}
    movements: list[dict[str, Any]] = []
    index = 0
    day = anchor.date()
    midnight = datetime.combine(day, time(0, 0), tzinfo=timezone.utc)

    for airport in airports:
        icao = airport["icao"]
        own_runways = runways_by_airport[icao]
        own_stands = stands_by_airport[icao]
        entries: list[dict[str, Any]] = []
        for stream, runway, wanted in targets[icao]:
            planned, cursors[stream] = plan_stream(
                rng, runway, stream, wanted, aircraft, by_type,
                queues[stream], cursors[stream])
            entries.extend(planned)

        # A wrong-mode movement is a planning error rather than a spacing one, so
        # it is realised by moving the movement onto a runway that does not take
        # it and leaving everything else about it alone.
        for entry in entries:
            if entry["scenario"] != "RUNWAY_MODE":
                continue
            wrong = [r for r in own_runways
                     if r["mode"] == ("DEPARTURE" if entry["stream"] == "ARR"
                                      else "ARRIVAL")]
            if wrong:
                entry["runway"] = rng.choice(wrong)

        entries.sort(key=lambda e: (e["seconds"], e["stream"],
                                    e["aircraft_type"]))
        busy: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)

        for entry in entries:
            kind = by_type[entry["aircraft_type"]]
            scenario = entry["scenario"]
            airline = rng.choice(airlines)
            moment = midnight + timedelta(seconds=entry["seconds"])

            if scenario == "SHORT_GROUND_TIME" and entry["stream"] == "ARR":
                ground = max(5, kind["minimum_ground_minutes"]
                             - rng.randint(6, 25))
            elif scenario == "TOW_NEEDED" and entry["stream"] == "ARR":
                ground = TOWING_THRESHOLD_MINUTES + rng.randint(20, 170)
            else:
                ground = kind["minimum_ground_minutes"] + rng.randint(5, 95)
            end = moment + timedelta(minutes=ground)

            border = ("EXTERNAL"
                      if scenario == "BORDER_MISMATCH"
                      or rng.random() < airport["external_border_share"]
                      else "INTERNAL")
            stand = pick_stand(rng, scenario, entry["stream"], kind, border,
                               own_stands, busy, moment, end)
            if entry["stream"] == "ARR":
                busy[stand["stand_id"]].append((moment, end))

            regulated = False
            eobt = tobt = tsat = ttot = ctot = None
            exot = None
            if entry["stream"] == "DEP":
                regulated = (scenario in ("CTOT_MISSED", "REGULATED_NO_CTOT")
                             or rng.random() < 0.22)
                eobt = moment - timedelta(minutes=stand["nominal_taxi_minutes"])
                if scenario == "ODD_TAXI_TIME":
                    exot = max(1, stand["nominal_taxi_minutes"]
                               + rng.choice([-1, 1])
                               * rng.randint(TAXI_TIME_TOLERANCE_MINUTES + 2, 26))
                else:
                    exot = max(1, stand["nominal_taxi_minutes"]
                               + rng.randint(-3, 4))
                if scenario == "EARLY_TOBT":
                    tobt = eobt - timedelta(minutes=rng.randint(5, 25))
                else:
                    tobt = eobt + timedelta(minutes=rng.randint(0, 9))
                if scenario == "TSAT_BEFORE_TOBT":
                    tsat = tobt - timedelta(minutes=rng.randint(3, 14))
                else:
                    tsat = tobt + timedelta(minutes=rng.randint(0, 12))
                ttot = tsat + timedelta(minutes=exot)
                if regulated and scenario != "REGULATED_NO_CTOT":
                    if scenario == "CTOT_MISSED":
                        offset = rng.choice([-1, 1]) * rng.randint(
                            CTOT_WINDOW_LATE_MINUTES + 3, 45)
                    else:
                        offset = rng.randint(-CTOT_WINDOW_EARLY_MINUTES + 1,
                                             CTOT_WINDOW_LATE_MINUTES - 1)
                    ctot = ttot - timedelta(minutes=offset)

            movements.append({
                "movement_id": f"MV-{index + 800001}",
                "airport_icao": icao,
                "airline_id": airline["airline_id"],
                "flight_number": f"{airline['designator']}{rng.randint(100, 9899)}",
                "movement": entry["stream"],
                "aircraft_type": entry["aircraft_type"],
                "declared_wake_category": entry["declared_category"],
                "runway_id": entry["runway"]["runway_id"],
                "scheduled_utc": iso_utc(moment),
                "departure_track_degrees": entry["departure_track_degrees"],
                "stand_id": stand["stand_id"],
                "border_regime": border,
                "seats": kind["seats"],
                "planned_ground_minutes": ground,
                "towing_planned": scenario != "TOW_NEEDED"
                and ground > TOWING_THRESHOLD_MINUTES,
                "regulated": regulated,
                "estimated_off_block_utc": iso_utc(eobt) if eobt else None,
                "target_off_block_utc": iso_utc(tobt) if tobt else None,
                "target_start_up_utc": iso_utc(tsat) if tsat else None,
                "target_take_off_utc": iso_utc(ttot) if ttot else None,
                "calculated_take_off_utc": iso_utc(ctot) if ctot else None,
                "taxi_out_minutes": exot,
                "synthetic_scenario": scenario,
                "synthetic_expected_flags": [],
            })
            index += 1
    return movements


# --------------------------------------------------------------------------- #
# Derived truth: the same rules the service applies                           #
# --------------------------------------------------------------------------- #
def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def build_context(movements: list[dict[str, Any]], aircraft: dict[str, Any],
                  stands: dict[str, Any],
                  runways: dict[str, Any]) -> dict[str, Any]:
    """Everything a movement has to be judged against: its neighbours in the
    sequence, the stand it shares, and the quarter hour it lands in."""
    by_stream: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for movement in movements:
        by_stream[(movement["runway_id"], movement["movement"])].append(movement)
    for owned in by_stream.values():
        owned.sort(key=lambda mv: (parse_time(mv["scheduled_utc"]),
                                   mv["movement_id"]))
    predecessor: dict[str, dict[str, Any] | None] = {}
    for owned in by_stream.values():
        previous = None
        for movement in owned:
            predecessor[movement["movement_id"]] = previous
            previous = movement

    occupancy: dict[str, list[tuple[datetime, datetime, str, str]]] = defaultdict(list)
    for movement in movements:
        if movement["movement"] != "ARR":
            continue
        start = parse_time(movement["scheduled_utc"])
        end = start + timedelta(minutes=movement["planned_ground_minutes"])
        occupancy[movement["stand_id"]].append(
            (start, end, movement["movement_id"], movement["aircraft_type"]))
    for entries in occupancy.values():
        entries.sort()

    bins: dict[tuple[str, int], int] = defaultdict(int)
    for movement in movements:
        moment = parse_time(movement["scheduled_utc"])
        bucket = (moment.hour * 60 + moment.minute) // CAPACITY_BIN_MINUTES
        bins[(movement["runway_id"], bucket)] += 1
    return {"predecessor": predecessor, "occupancy": occupancy, "bins": bins,
            "by_stream": by_stream}


def evaluate_movement(movement: dict[str, Any], aircraft: dict[str, Any],
                      stands: dict[str, Any], runways: dict[str, Any],
                      context: dict[str, Any]) -> dict[str, Any]:
    kind = aircraft[movement["aircraft_type"]]
    stand = stands[movement["stand_id"]]
    runway = runways[movement["runway_id"]]
    derived = wake_category_for(kind["mtow_tonnes"], kind["wingspan_m"],
                               kind["aircraft_type"])
    moment = parse_time(movement["scheduled_utc"])

    leader = context["predecessor"][movement["movement_id"]]
    declared = movement["declared_wake_category"]
    radar_seconds = distance_to_seconds(MINIMUM_RADAR_SEPARATION_NM,
                                        kind["approach_speed_knots"])
    gap = None
    required = None
    binding = None
    divergent = False
    wake_nm = None
    wake_required = 0.0
    leader_occupancy = None
    if leader is not None:
        leader_kind = aircraft[leader["aircraft_type"]]
        leader_declared = leader["declared_wake_category"]
        gap = (moment - parse_time(leader["scheduled_utc"])).total_seconds()
        if movement["movement"] == "DEP":
            divergent = track_divergence(
                leader["departure_track_degrees"],
                movement["departure_track_degrees"]) >= DIVERGENT_TRACK_DEGREES
            leader_occupancy = float(leader_kind["departure_occupancy_seconds"])
        else:
            leader_occupancy = float(leader_kind["landing_occupancy_seconds"])
            wake_nm = arrival_separation_nm(leader_declared, declared)
        wake_required = wake_gap_seconds(leader_declared, declared,
                                         movement["movement"],
                                         kind["approach_speed_knots"], divergent)
        required, binding = required_gap_seconds(
            leader_declared, declared, movement["movement"], leader_occupancy,
            kind["approach_speed_knots"], divergent)

    # ---- stand sharing -----------------------------------------------------
    stand_clash = None
    adjacent_clash = None
    if movement["movement"] == "ARR":
        start = moment
        end = start + timedelta(minutes=movement["planned_ground_minutes"])
        for other_start, other_end, other_id, _ in context["occupancy"][
                movement["stand_id"]]:
            if other_id == movement["movement_id"]:
                continue
            if start < other_end and other_start < end:
                stand_clash = other_id
                break
        if CODE_LETTER_ORDER[kind["code_letter"]] >= 5 \
                and stand["multi_aircraft_ramp"]:
            for neighbour in stand["adjacent_stand_ids"]:
                for other_start, other_end, other_id, _ in context["occupancy"][
                        neighbour]:
                    if start < other_end and other_start < end:
                        adjacent_clash = other_id
                        break
                if adjacent_clash:
                    break

    bucket = (moment.hour * 60 + moment.minute) // CAPACITY_BIN_MINUTES
    bin_demand = context["bins"][(movement["runway_id"], bucket)]
    bin_limit = (runway["declared_movements_per_hour"] * CAPACITY_BIN_MINUTES
                 / 60.0)

    ctot_deviation = None
    if movement["calculated_take_off_utc"] and movement["target_take_off_utc"]:
        ctot_deviation = (parse_time(movement["target_take_off_utc"])
                          - parse_time(movement["calculated_take_off_utc"])
                          ).total_seconds() / 60.0

    return {
        "derived_category": derived,
        "declared_category": movement["declared_wake_category"],
        "leader_movement_id": leader["movement_id"] if leader else None,
        "leader_category": leader["declared_wake_category"] if leader else None,
        "gap_seconds": gap,
        "required_seconds": required,
        "binding_constraint": binding,
        "wake_required_seconds": wake_required,
        "radar_required_seconds": radar_seconds,
        "wake_distance_nm": wake_nm,
        "leader_occupancy_seconds": leader_occupancy,
        "divergent_credit_applied": divergent and wake_required > 0,
        "stand_code_letter": stand["code_letter"],
        "aircraft_code_letter": kind["code_letter"],
        "stand_max_wingspan_m": stand["max_wingspan_m"],
        "aircraft_wingspan_m": kind["wingspan_m"],
        "stand_border_regime": stand["border_regime"],
        "stand_contact": stand["contact"],
        "stand_clash_with": stand_clash,
        "adjacent_clash_with": adjacent_clash,
        "declared_headway_seconds": declared_headway_seconds(
            runway, movement["movement"]),
        "bin_demand": bin_demand,
        "bin_limit": bin_limit,
        "runway_mode": runway["mode"],
        "nominal_taxi_minutes": stand["nominal_taxi_minutes"],
        "ctot_deviation_minutes": ctot_deviation,
        "minimum_ground_minutes": kind["minimum_ground_minutes"],
    }


def derive_flags(movement: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if view["declared_category"] != view["derived_category"]:
        flags.append("WAKE_CATEGORY_MISDECLARED")
    if view["gap_seconds"] is not None:
        if view["wake_required_seconds"] > 0 \
                and view["gap_seconds"] < view["wake_required_seconds"] - 1e-9:
            flags.append("WAKE_SEPARATION_INFRINGED" if movement["movement"] == "ARR"
                         else "DEPARTURE_SEPARATION_INFRINGED")
        if movement["movement"] == "ARR" \
                and view["gap_seconds"] < view["radar_required_seconds"] - 1e-9:
            flags.append("RADAR_SEPARATION_INFRINGED")
        if view["leader_occupancy_seconds"] is not None \
                and view["gap_seconds"] < view["leader_occupancy_seconds"] - 1e-9:
            flags.append("RUNWAY_OCCUPANCY_CONFLICT")
        if view["required_seconds"] is not None \
                and view["declared_headway_seconds"] is not None \
                and view["gap_seconds"] > max(view["required_seconds"],
                                              view["declared_headway_seconds"]) \
                + WASTED_GAP_SECONDS:
            flags.append("CAPACITY_WASTED_BY_SEQUENCE")
    if view["divergent_credit_applied"]:
        flags.append("DIVERGENT_DEPARTURE_CREDIT_APPLIED")
    if movement["regulated"] and movement["calculated_take_off_utc"] is None:
        flags.append("CTOT_ABSENT_WHILE_REGULATED")
    if view["ctot_deviation_minutes"] is not None \
            and not (-CTOT_WINDOW_EARLY_MINUTES
                     <= view["ctot_deviation_minutes"]
                     <= CTOT_WINDOW_LATE_MINUTES):
        flags.append("CTOT_WINDOW_MISSED")
    if movement["target_start_up_utc"] and movement["target_off_block_utc"] \
            and parse_time(movement["target_start_up_utc"]) \
            < parse_time(movement["target_off_block_utc"]):
        flags.append("TSAT_BEFORE_TOBT")
    if movement["target_off_block_utc"] and movement["estimated_off_block_utc"] \
            and parse_time(movement["target_off_block_utc"]) \
            < parse_time(movement["estimated_off_block_utc"]):
        flags.append("TOBT_BEFORE_ESTIMATED_OFF_BLOCK")
    if movement["taxi_out_minutes"] is not None \
            and abs(movement["taxi_out_minutes"] - view["nominal_taxi_minutes"]) \
            > TAXI_TIME_TOLERANCE_MINUTES:
        flags.append("TAXI_TIME_IMPLAUSIBLE")
    if CODE_LETTER_ORDER[view["aircraft_code_letter"]] \
            > CODE_LETTER_ORDER[view["stand_code_letter"]]:
        flags.append("STAND_CODE_INCOMPATIBLE")
    if view["aircraft_wingspan_m"] > view["stand_max_wingspan_m"]:
        flags.append("STAND_WINGSPAN_EXCEEDED")
    if view["adjacent_clash_with"] is not None:
        flags.append("ADJACENT_STAND_BLOCKED")
    if view["stand_border_regime"] not in (movement["border_regime"], "BOTH"):
        flags.append("STAND_BORDER_MISMATCH")
    if view["stand_clash_with"] is not None:
        flags.append("STAND_DOUBLE_BOOKED")
    if movement["movement"] == "ARR" and not view["stand_contact"] \
            and movement["seats"] >= REMOTE_WIDEBODY_SEATS:
        flags.append("REMOTE_STAND_FOR_WIDEBODY")
    if movement["movement"] == "ARR" \
            and movement["planned_ground_minutes"] \
            < view["minimum_ground_minutes"]:
        flags.append("GROUND_TIME_BELOW_MINIMUM")
    if movement["movement"] == "ARR" \
            and movement["planned_ground_minutes"] > TOWING_THRESHOLD_MINUTES \
            and not movement["towing_planned"]:
        flags.append("TOWING_REQUIRED_NOT_PLANNED")
    if (movement["movement"] == "ARR" and view["runway_mode"] == "DEPARTURE") \
            or (movement["movement"] == "DEP" and view["runway_mode"] == "ARRIVAL"):
        flags.append("RUNWAY_MODE_MISMATCH")
    if view["bin_demand"] > view["bin_limit"]:
        flags.append("DECLARED_CAPACITY_EXCEEDED")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    category_rows = build_wake_categories()
    aircraft_rows = build_aircraft_types()
    airport_rows, runway_rows = build_airports()
    stand_rows = build_stands(rng, airport_rows)
    airline_rows = build_airlines(rng)
    movement_rows = build_movements(rng, airport_rows, runway_rows, stand_rows,
                                    aircraft_rows, airline_rows, count, anchor)

    aircraft = {t["aircraft_type"]: t for t in aircraft_rows}
    stands = {s["stand_id"]: s for s in stand_rows}
    runways = {r["runway_id"]: r for r in runway_rows}
    context = build_context(movement_rows, aircraft, stands, runways)
    for movement in movement_rows:
        view = evaluate_movement(movement, aircraft, stands, runways, context)
        movement["synthetic_expected_flags"] = derive_flags(movement, view)

    policy = {
        "name": "Airside capacity, separation and stand allocation",
        "standard": "EUROCONTROL RECAT-EU wake turbulence re-categorisation, ICAO "
                    "Doc 4444 radar separation minima, the EUROCONTROL Airport "
                    "Collaborative Decision Making manual for the off-block and "
                    "take-off milestones and the network manager's slot tolerance "
                    "window, and ICAO Annex 14 aerodrome reference codes for stand "
                    "compatibility.",
        "as_of_utc": iso_utc(anchor),
        "operational_day": anchor.date().isoformat(),
        "minimum_radar_separation_nm": MINIMUM_RADAR_SEPARATION_NM,
        "reduced_minimum_on_final_nm": REDUCED_MINIMUM_ON_FINAL_NM,
        "divergent_departure_credit_seconds": DIVERGENT_DEPARTURE_CREDIT_SECONDS,
        "divergent_track_degrees": DIVERGENT_TRACK_DEGREES,
        "ctot_window_early_minutes": CTOT_WINDOW_EARLY_MINUTES,
        "ctot_window_late_minutes": CTOT_WINDOW_LATE_MINUTES,
        "taxi_time_tolerance_minutes": TAXI_TIME_TOLERANCE_MINUTES,
        "capacity_bin_minutes": CAPACITY_BIN_MINUTES,
        "wasted_gap_seconds": WASTED_GAP_SECONDS,
        "towing_threshold_minutes": TOWING_THRESHOLD_MINUTES,
        "remote_widebody_seats": REMOTE_WIDEBODY_SEATS,
        "tsat_window_minutes": TSAT_WINDOW_MINUTES,
        "arrival_separation_nm": {leader: dict(followers)
                                  for leader, followers
                                  in ARRIVAL_SEPARATION_NM.items()},
        "departure_separation_seconds": {leader: dict(followers)
                                         for leader, followers
                                         in DEPARTURE_SEPARATION_SECONDS.items()},
        "code_letter_wingspan_m": dict(CODE_LETTER_SPAN),
        "notes": "Airports, runways and aircraft types are real, publicly "
                 "documented infrastructure and equipment, and the separation "
                 "matrices are the RECAT-EU scheme's own, carried here so they can "
                 "be audited and replaced. The carriers, flight numbers, stands, "
                 "movements and timestamps are invented.",
    }

    return {
        "policy": policy,
        "wake_categories": category_rows,
        "aircraft_types": aircraft_rows,
        "airports": airport_rows,
        "runways": runway_rows,
        "stands": stand_rows,
        "airlines": airline_rows,
        "movements": movement_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, usable sequences."""
    aircraft = {t["aircraft_type"]: t for t in body["aircraft_types"]}
    airports = {a["icao"]: a for a in body["airports"]}
    runways = {r["runway_id"]: r for r in body["runways"]}
    stands = {s["stand_id"]: s for s in body["stands"]}
    airlines = {a["airline_id"]: a for a in body["airlines"]}
    categories = {c["category"] for c in body["wake_categories"]}
    if len(aircraft) != len(body["aircraft_types"]):
        raise AssertionError("duplicate aircraft type")
    if len(runways) != len(body["runways"]):
        raise AssertionError("duplicate runway")
    if len(stands) != len(body["stands"]):
        raise AssertionError("duplicate stand")
    if categories != set("ABCDEF"):
        raise AssertionError("the six categories are not all present")
    for leader in "ABCDEF":
        if set(body["policy"]["arrival_separation_nm"][leader]) != set("ABCDEF"):
            raise AssertionError(f"the arrival matrix is incomplete for {leader}")
        if set(body["policy"]["departure_separation_seconds"][leader]) \
                != set("ABCDEF"):
            raise AssertionError(f"the departure matrix is incomplete for {leader}")
    for kind in body["aircraft_types"]:
        if kind["mtow_tonnes"] <= 0 or kind["wingspan_m"] <= 0:
            raise AssertionError(f"{kind['aircraft_type']}: an impossible aircraft")
        if kind["declared_wake_category"] not in categories:
            raise AssertionError(f"{kind['aircraft_type']}: unknown category")
        if kind["code_letter"] not in CODE_LETTER_ORDER:
            raise AssertionError(f"{kind['aircraft_type']}: unknown code letter")
        if kind["approach_speed_knots"] <= 0:
            raise AssertionError(f"{kind['aircraft_type']}: no approach speed")
        if kind["minimum_ground_minutes"] <= 0:
            raise AssertionError(f"{kind['aircraft_type']}: no ground time")
    for runway in body["runways"]:
        if runway["airport_icao"] not in airports:
            raise AssertionError(f"{runway['runway_id']}: unknown airport")
        if runway["mode"] not in ("ARRIVAL", "DEPARTURE", "MIXED"):
            raise AssertionError(f"{runway['runway_id']}: unknown mode")
        if runway["length_m"] <= 0 or runway["declared_movements_per_hour"] <= 0:
            raise AssertionError(f"{runway['runway_id']}: an unusable runway")
    for stand in body["stands"]:
        if stand["airport_icao"] not in airports:
            raise AssertionError(f"{stand['stand_id']}: unknown airport")
        if stand["code_letter"] not in CODE_LETTER_ORDER:
            raise AssertionError(f"{stand['stand_id']}: unknown code letter")
        if stand["max_wingspan_m"] <= 0:
            raise AssertionError(f"{stand['stand_id']}: no wingspan limit")
        if stand["border_regime"] not in ("INTERNAL", "EXTERNAL", "BOTH"):
            raise AssertionError(f"{stand['stand_id']}: unknown border regime")
        for neighbour in stand["adjacent_stand_ids"]:
            if neighbour not in stands:
                raise AssertionError(f"{stand['stand_id']}: unknown neighbour")
            if neighbour == stand["stand_id"]:
                raise AssertionError(f"{stand['stand_id']}: adjacent to itself")
        if stand["nominal_taxi_minutes"] <= 0:
            raise AssertionError(f"{stand['stand_id']}: no taxi time")
    seen = set()
    for movement in body["movements"]:
        mid = movement["movement_id"]
        if mid in seen:
            raise AssertionError(f"duplicate movement_id {mid}")
        seen.add(mid)
        if movement["airport_icao"] not in airports:
            raise AssertionError(f"{mid}: unknown airport")
        if movement["airline_id"] not in airlines:
            raise AssertionError(f"{mid}: unknown airline")
        if movement["aircraft_type"] not in aircraft:
            raise AssertionError(f"{mid}: unknown aircraft type")
        if movement["runway_id"] not in runways:
            raise AssertionError(f"{mid}: unknown runway")
        if runways[movement["runway_id"]]["airport_icao"] \
                != movement["airport_icao"]:
            raise AssertionError(f"{mid}: a runway at another airport")
        if movement["stand_id"] not in stands:
            raise AssertionError(f"{mid}: unknown stand")
        if stands[movement["stand_id"]]["airport_icao"] != movement["airport_icao"]:
            raise AssertionError(f"{mid}: a stand at another airport")
        if movement["movement"] not in ("ARR", "DEP"):
            raise AssertionError(f"{mid}: unknown movement")
        if movement["planned_ground_minutes"] <= 0:
            raise AssertionError(f"{mid}: no ground time")
        if not 0 <= movement["departure_track_degrees"] <= 480:
            raise AssertionError(f"{mid}: an impossible track")
        if movement["border_regime"] not in ("INTERNAL", "EXTERNAL"):
            raise AssertionError(f"{mid}: unknown border regime")
        if movement["movement"] == "DEP":
            for field in ("estimated_off_block_utc", "target_off_block_utc",
                          "target_start_up_utc", "target_take_off_utc"):
                if movement[field] is None:
                    raise AssertionError(f"{mid}: a departure with no {field}")
            if movement["taxi_out_minutes"] is None \
                    or movement["taxi_out_minutes"] <= 0:
                raise AssertionError(f"{mid}: a departure with no taxi time")
        else:
            if movement["calculated_take_off_utc"] is not None:
                raise AssertionError(f"{mid}: an arrival with a take-off time")
        if movement["seats"] <= 0:
            raise AssertionError(f"{mid}: no seats")
        for flag in movement["synthetic_expected_flags"]:
            if flag not in EXPECTED_FLAG_CODES:
                raise AssertionError(f"{mid}: {flag} is not a declared finding")
    fired = {flag for movement in body["movements"]
             for flag in movement["synthetic_expected_flags"]}
    unreachable = sorted(set(EXPECTED_FLAG_CODES) - fired)
    if unreachable:
        raise AssertionError(f"findings that never fire: {unreachable}")
    for category in "ABCDEF":
        if ARRIVAL_SEPARATION_NM[category][category] is not None \
                and ARRIVAL_SEPARATION_NM[category][category] \
                < MINIMUM_RADAR_SEPARATION_NM:
            raise AssertionError(f"{category} behind {category}: a wake minimum "
                                 "below the radar minimum")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "airside_operations",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["movements"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Times are UTC. Separations are in nautical "
                                  "miles for arrivals and seconds for departures. "
                                  "Real airports, runways and aircraft types; "
                                  "invented carriers, stands and movements."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    movements = payload["movements"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for movement in movements:
        scenarios[movement["synthetic_scenario"]] = \
            scenarios.get(movement["synthetic_scenario"], 0) + 1
        for flag in movement["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    arrivals = sum(1 for mv in movements if mv["movement"] == "ARR")
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(movements):,} movements ({arrivals:,} arrivals) on "
        f"{len(payload['runways'])} runways at {len(payload['airports'])} "
        f"airports, {len(payload['stands'])} stands",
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
