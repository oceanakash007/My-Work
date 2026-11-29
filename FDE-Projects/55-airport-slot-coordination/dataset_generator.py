#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``slot_coordination.json`` for the Airport Slot Coordination service.

Sections
--------
* ``policy``: the coordination framework for the season -- the season's dates,
  the minimum length of a series, the eighty per cent utilisation threshold,
  the new entrant definition and the half of the pool reserved for them, the
  coordination grid, the slot performance tolerances, and how far a coordinator
  may retime an offer.
* ``airports``: 24 real coordinated airports with their ICAO and IATA
  designators, position, runway count, aerodrome reference code and the
  coordination parameters that make up a declared capacity -- limits per ten
  minutes, per hour and per day, separately for arrivals, departures and total
  movements, plus terminal, stand, operating-hour, curfew and night quota
  limits.
* ``aircraft_types``: 32 real ICAO type designators with seats, maximum
  take-off mass, wake category, aerodrome code letter, noise quota count and
  minimum ground time.
* ``airlines``: 90 invented carriers with invented designators.
* ``historic_series``: the equivalent season's series, with the slots allocated
  and the slots actually operated, which is what the eighty per cent test is
  run on.
* ``slot_requests``: the season's 7,000 requests (the record set), each with
  its airport, movement, requested time, days of the week, period, aircraft
  type, any historic series it claims, any new entrant claim, the flight it
  turns round with, and last season's slot performance.

Seeded scenarios (``synthetic_scenario``): CLEAN, NOT_A_SERIES,
HISTORIC_LOST, PHANTOM_HISTORIC, CHANGED_HISTORIC, NEW_ENTRANT,
FALSE_NEW_ENTRANT, PEAK_PRESSURE, CURFEW, NIGHT_QUOTA, CODE_TOO_LARGE,
OUTSIDE_HOURS, OFF_GRID, POOR_PERFORMANCE, INTENTIONAL_OFF_SLOT,
BROKEN_SERIES, TIGHT_TURNAROUND, DUPLICATE, TERMINAL_PRESSURE,
STAND_PRESSURE (ground truth for tests; the service never reads these fields).

``synthetic_expected_flags`` is not a label copied from the scenario. Every
flag is derived by running the same rules over the record's own numbers and
over the submitted schedule as a whole.

Airports and aircraft types are real, publicly documented infrastructure and
equipment. The declared capacities are representative of published
coordination parameters rather than any one season's official figures, and the
carriers, flight numbers, requests and performance records are invented.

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
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "slot_coordination.json"
DEFAULT_COUNT = 7000
DEFAULT_SEED = 552027
SCHEMA_VERSION = "1.0.0"

AIRLINE_COUNT = 90

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
SEASON_CODE = "S27"
SEASON_START = date(2027, 3, 28)
SEASON_END = date(2027, 10, 30)
EQUIVALENT_SEASON_CODE = "S26"

SERIES_MINIMUM_SLOTS = 5
HISTORIC_UTILISATION_THRESHOLD = 0.80
NEW_ENTRANT_SLOT_LIMIT = 5
NEW_ENTRANT_POOL_SHARE = 0.50
COORDINATION_GRID_MINUTES = 5
RETIMING_TOLERANCE_MINUTES = 90
OFF_SLOT_TOLERANCE_MINUTES = 15
OFF_SLOT_RATE_LIMIT = 0.20
INTENTIONAL_OFF_SLOT_BIAS_MINUTES = 10.0
INTENTIONAL_OFF_SLOT_SHARE = 0.60
ROLLING_WINDOWS_MINUTES = [10, 60]
PASSENGERS_PER_SEAT = 0.82
STAND_OCCUPANCY_HOURS = 1.0

# --------------------------------------------------------------------------- #
# Reference data: real airports and real aircraft                             #
# --------------------------------------------------------------------------- #
# icao, iata, name, city, country, runways, aerodrome reference code,
# movements an hour, arrivals an hour, departures an hour, movements a day,
# terminal passengers an hour, stands, wide-body stands, first and last hour of
# operation (0 and 24 for round the clock), the night period's start and end
# (equal when the airport has none), and the season's night quota count and
# night movement limit (zero where the night period is a ban rather than a
# quota). The ten-minute limits are derived from the hourly ones.
AIRPORT_TABLE = [
    ("EGLL", "LHR", "Heathrow", "London", "GB", 2, "F", 88, 45, 45, 1320, 11800,
     195, 72, 6.0, 23.5, 23.5, 6.0, 2735, 5800),
    ("EGKK", "LGW", "Gatwick", "London", "GB", 1, "F", 55, 28, 28, 900, 7200,
     115, 32, 0.0, 24.0, 23.0, 7.0, 1680, 11200),
    ("EGSS", "STN", "Stansted", "London", "GB", 1, "E", 50, 26, 26, 760, 5400,
     74, 12, 0.0, 24.0, 23.5, 6.0, 1500, 9000),
    ("EHAM", "AMS", "Schiphol", "Amsterdam", "NL", 6, "F", 112, 58, 58, 1500,
     12500, 223, 84, 0.0, 24.0, 23.0, 6.0, 2100, 9200),
    ("LFPG", "CDG", "Charles de Gaulle", "Paris", "FR", 4, "F", 120, 62, 62,
     1620, 13000, 265, 96, 0.0, 24.0, 0.0, 5.0, 2400, 10400),
    ("LFPO", "ORY", "Orly", "Paris", "FR", 3, "E", 78, 40, 40, 780, 6800, 108,
     26, 6.0, 23.5, 23.5, 6.0, 0, 0),
    ("EDDF", "FRA", "Frankfurt", "Frankfurt", "DE", 4, "F", 106, 54, 54, 1420,
     12800, 212, 78, 5.0, 23.0, 23.0, 5.0, 0, 0),
    ("EDDM", "MUC", "Munich", "Munich", "DE", 2, "F", 90, 46, 46, 1180, 9600,
     165, 52, 0.0, 24.0, 0.0, 5.0, 950, 5100),
    ("EDDL", "DUS", "Dusseldorf", "Dusseldorf", "DE", 2, "E", 47, 24, 24, 580,
     5200, 78, 18, 0.0, 24.0, 22.0, 6.0, 420, 2800),
    ("LSZH", "ZRH", "Zurich", "Zurich", "CH", 3, "E", 66, 34, 34, 760, 6600, 98,
     26, 6.0, 23.5, 23.5, 6.0, 0, 0),
    ("EBBR", "BRU", "Brussels", "Brussels", "BE", 3, "E", 74, 38, 38, 780, 6800,
     101, 26, 0.0, 24.0, 23.0, 6.0, 0, 0),
    ("LEMD", "MAD", "Barajas", "Madrid", "ES", 4, "F", 100, 52, 52, 1340, 11200,
     196, 66, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("LEBL", "BCN", "El Prat", "Barcelona", "ES", 3, "E", 90, 46, 46, 1120,
     10400, 158, 44, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("LIRF", "FCO", "Fiumicino", "Rome", "IT", 4, "F", 90, 46, 46, 1140, 10200,
     172, 56, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("LIMC", "MXP", "Malpensa", "Milan", "IT", 2, "F", 70, 36, 36, 820, 7400,
     122, 40, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("LOWW", "VIE", "Schwechat", "Vienna", "AT", 2, "E", 74, 38, 38, 820, 7000,
     104, 24, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("EKCH", "CPH", "Kastrup", "Copenhagen", "DK", 3, "E", 83, 42, 42, 880,
     7600, 112, 28, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("ESSA", "ARN", "Arlanda", "Stockholm", "SE", 3, "E", 84, 43, 43, 820, 7200,
     108, 24, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("EIDW", "DUB", "Dublin", "Dublin", "IE", 2, "E", 55, 28, 28, 700, 6400, 94,
     20, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("LPPT", "LIS", "Humberto Delgado", "Lisbon", "PT", 1, "E", 40, 21, 21, 560,
     5600, 72, 20, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("EGCC", "MAN", "Manchester", "Manchester", "GB", 2, "F", 61, 31, 31, 680,
     6200, 88, 22, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("OMDB", "DXB", "Dubai International", "Dubai", "AE", 2, "F", 85, 44, 44,
     1180, 12200, 184, 98, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("VHHH", "HKG", "Chek Lap Kok", "Hong Kong", "HK", 3, "F", 102, 52, 52,
     1300, 11600, 198, 94, 0.0, 24.0, 0.0, 0.0, 0, 0),
    ("WSSS", "SIN", "Changi", "Singapore", "SG", 2, "F", 64, 33, 33, 980, 9800,
     152, 76, 0.0, 24.0, 0.0, 0.0, 0, 0),
]

# icao type, name, seats, maximum take-off mass in tonnes, ICAO wake category,
# aerodrome code letter, noise quota count by day, by night, minimum ground
# minutes
AIRCRAFT_TABLE = [
    ("AT72", "ATR 72-500", 70, 22.8, "M", "C", 0.25, 0.5, 25),
    ("AT76", "ATR 72-600", 72, 23.0, "M", "C", 0.25, 0.5, 25),
    ("DH8D", "De Havilland Dash 8-400", 78, 29.3, "M", "C", 0.25, 0.5, 25),
    ("CRJ9", "Bombardier CRJ900", 90, 38.3, "M", "C", 0.5, 1.0, 30),
    ("E170", "Embraer 170", 76, 37.2, "M", "C", 0.5, 1.0, 30),
    ("E190", "Embraer 190", 100, 51.8, "M", "C", 0.5, 1.0, 30),
    ("E195", "Embraer 195-E2", 132, 61.5, "M", "C", 0.5, 1.0, 35),
    ("A220", "Airbus A220-300", 145, 70.9, "M", "C", 0.5, 0.5, 35),
    ("A319", "Airbus A319-100", 144, 75.5, "M", "C", 0.5, 1.0, 35),
    ("A320", "Airbus A320-200", 180, 78.0, "M", "C", 1.0, 1.0, 40),
    ("A20N", "Airbus A320neo", 186, 79.0, "M", "C", 0.5, 0.5, 40),
    ("A321", "Airbus A321-200", 220, 93.5, "M", "C", 1.0, 2.0, 45),
    ("A21N", "Airbus A321neo", 232, 97.0, "M", "C", 0.5, 1.0, 45),
    ("B733", "Boeing 737-300", 140, 62.8, "M", "C", 2.0, 4.0, 40),
    ("B738", "Boeing 737-800", 189, 79.0, "M", "C", 1.0, 2.0, 40),
    ("B38M", "Boeing 737 MAX 8", 189, 82.2, "M", "C", 0.5, 1.0, 40),
    ("B739", "Boeing 737-900ER", 215, 85.1, "M", "C", 1.0, 2.0, 45),
    ("B752", "Boeing 757-200", 200, 115.7, "M", "D", 2.0, 4.0, 45),
    ("B763", "Boeing 767-300ER", 269, 186.9, "H", "D", 2.0, 4.0, 60),
    ("A332", "Airbus A330-200", 247, 242.0, "H", "E", 1.0, 2.0, 70),
    ("A333", "Airbus A330-300", 277, 242.0, "H", "E", 1.0, 2.0, 75),
    ("A339", "Airbus A330-900neo", 287, 251.0, "H", "E", 0.5, 1.0, 75),
    ("A343", "Airbus A340-300", 295, 276.5, "H", "E", 2.0, 4.0, 80),
    ("A359", "Airbus A350-900", 325, 283.0, "H", "E", 0.5, 1.0, 80),
    ("A35K", "Airbus A350-1000", 366, 319.0, "H", "E", 1.0, 2.0, 85),
    ("B772", "Boeing 777-200", 314, 247.2, "H", "E", 2.0, 4.0, 80),
    ("B77W", "Boeing 777-300ER", 396, 351.5, "H", "E", 2.0, 4.0, 90),
    ("B788", "Boeing 787-8", 248, 227.9, "H", "E", 0.5, 1.0, 70),
    ("B789", "Boeing 787-9", 296, 254.0, "H", "E", 0.5, 1.0, 75),
    ("B78X", "Boeing 787-10", 336, 254.0, "H", "E", 1.0, 2.0, 80),
    ("B744", "Boeing 747-400", 416, 396.9, "H", "E", 4.0, 8.0, 95),
    ("A388", "Airbus A380-800", 517, 575.0, "J", "F", 2.0, 4.0, 100),
]

AIRLINE_FIRST = ["Northvale", "Calder", "Brightwater", "Suncross", "Marisol",
                 "Harrowfield", "Lindmere", "Greyvale", "Aquilon", "Pellar",
                 "Trevanna", "Oakmoor", "Sablewing", "Verdanta", "Kestrel",
                 "Halcyon", "Meridia", "Fennwick", "Ostara", "Caldaris",
                 "Brindle", "Ashgrove", "Thornmere", "Ravensholm", "Elderfield",
                 "Vellamere", "Solbreeze", "Draymoor", "Larkfell", "Quillon"]
AIRLINE_KIND = [("Airways", "FULL_SERVICE"), ("Air", "FULL_SERVICE"),
                ("Express", "LOW_COST"), ("Connect", "REGIONAL"),
                ("Cargo", "CARGO"), ("Charter", "CHARTER")]

SERVICE_TYPES = ["SCHEDULED_PASSENGER", "SCHEDULED_PASSENGER",
                 "SCHEDULED_PASSENGER", "SCHEDULED_PASSENGER", "SCHEDULED_CARGO",
                 "CHARTER_PASSENGER"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 1850), ("NOT_A_SERIES", 260), ("HISTORIC_LOST", 340),
    ("PHANTOM_HISTORIC", 230), ("CHANGED_HISTORIC", 330), ("NEW_ENTRANT", 340),
    ("FALSE_NEW_ENTRANT", 250), ("PEAK_PRESSURE", 820), ("CURFEW", 280),
    ("NIGHT_QUOTA", 230), ("CODE_TOO_LARGE", 230), ("OUTSIDE_HOURS", 230),
    ("OFF_GRID", 200), ("POOR_PERFORMANCE", 300),
    ("INTENTIONAL_OFF_SLOT", 250), ("BROKEN_SERIES", 240),
    ("TIGHT_TURNAROUND", 280), ("DUPLICATE", 220), ("TERMINAL_PRESSURE", 300),
    ("STAND_PRESSURE", 300),
]


# --------------------------------------------------------------------------- #
# The coordination rules (identical to the service's)                         #
# --------------------------------------------------------------------------- #
CODE_LETTER_ORDER = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
SEASON_DAYS = (SEASON_END - SEASON_START).days + 1


def minutes_of_day(text: str) -> int:
    hour, minute = text.split(":")
    return int(hour) * 60 + int(minute)


def clock(minutes: int) -> str:
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def on_coordination_grid(minutes: int) -> bool:
    return minutes % COORDINATION_GRID_MINUTES == 0


def series_occurrences(period_start: date, period_end: date,
                       days_of_week: list[int]) -> int:
    """How many dated slots a request actually asks for.

    A series is the unit the whole system is built on: historic precedence, the
    eighty per cent test and the pool all attach to a series and not to a single
    movement. Counting the dates is therefore the first thing that has to be right.
    """
    wanted = set(days_of_week)
    total = 0
    current = period_start
    while current <= period_end:
        if current.isoweekday() in wanted:
            total += 1
        current += timedelta(days=1)
    return total


def series_is_contiguous(period_start: date, period_end: date,
                         days_of_week: list[int], gaps: list[list[str]]) -> bool:
    """Whether the series runs through its period without a hole in it.

    A request with a gap in the middle is not one series regularly distributed
    through the season; it is two, and only the parts that are themselves series
    can carry historic precedence.
    """
    if not gaps:
        return True
    wanted = set(days_of_week)
    for first, last in gaps:
        start = date.fromisoformat(first)
        end = date.fromisoformat(last)
        current = start
        while current <= end:
            if period_start <= current <= period_end \
                    and current.isoweekday() in wanted:
                return False
            current += timedelta(days=1)
    return True


def historic_entitled(allocated: int, operated: int) -> bool:
    """The use-it-or-lose-it test: a series operated below the threshold is lost."""
    if allocated < SERIES_MINIMUM_SLOTS:
        return False
    return operated / allocated >= HISTORIC_UTILISATION_THRESHOLD - 1e-12


def in_window(minutes: int, start_hour: float, end_hour: float) -> bool:
    """Whether a time of day falls in a window that may wrap past midnight."""
    if start_hour == end_hour:
        return False
    start = int(round(start_hour * 60))
    end = int(round(end_hour * 60))
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def outside_operating_hours(minutes: int, open_hour: float,
                            close_hour: float) -> bool:
    if open_hour <= 0.0 and close_hour >= 24.0:
        return False
    return not (int(round(open_hour * 60)) <= minutes
                <= int(round(close_hour * 60)))


def rolling_limit(hourly: int, window_minutes: int) -> int:
    """The limit for a window, derived from the hourly figure.

    Coordination parameters are published for several window lengths at once
    precisely so that an hour's worth of movements cannot all be asked for in ten
    minutes. The shorter limit is the hourly one shared out, rounded up.
    """
    if window_minutes >= 60:
        return hourly
    return math.ceil(hourly * window_minutes / 60.0)


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_airports() -> list[dict[str, Any]]:
    out = []
    for (icao, iata, name, city, country, runways, code, movements, arrivals,
         departures, daily, passengers, stands, wide_stands, open_hour,
         close_hour, curfew_start, curfew_end, quota, night_movements) \
            in AIRPORT_TABLE:
        out.append({
            "icao": icao, "iata": iata, "name": name, "city": city,
            "country": country, "runways": runways, "reference_code": code,
            "coordination_level": 3,
            "movements_per_hour": movements,
            "arrivals_per_hour": arrivals,
            "departures_per_hour": departures,
            "movements_per_day": daily,
            "terminal_passengers_per_hour": passengers,
            "stands": stands, "wide_body_stands": wide_stands,
            # A stand is occupied for about as long as it takes to turn an
            # aircraft round, so the stands a coordinator can count on for
            # scheduled traffic are roughly one hour of the declared arrival
            # rate. The published totals above include maintenance, cargo and
            # general aviation stands that a schedule cannot be planned onto.
            "coordinated_stands": math.ceil(arrivals * STAND_OCCUPANCY_HOURS),
            "coordinated_wide_body_stands": max(1, math.ceil(
                math.ceil(arrivals * STAND_OCCUPANCY_HOURS)
                * wide_stands / stands)),
            "open_hour": open_hour, "close_hour": close_hour,
            "night_period_start": curfew_start, "night_period_end": curfew_end,
            "night_quota_count_season": quota,
            "night_movements_season": night_movements,
            "night_quota_count_per_night": round(quota / SEASON_DAYS, 4),
            "night_movements_per_night": round(night_movements / SEASON_DAYS, 4),
            "note": f"{name} ({iata}): {runways} runway(s), aerodrome reference "
                    f"code {code}, {movements} movements an hour declared"
                    + (", night movements against a quota count"
                       if quota > 0 else
                       ", no movements in the night period" if curfew_start != curfew_end
                       else ", no night restriction") + ".",
        })
    return out


def build_aircraft_types() -> list[dict[str, Any]]:
    out = []
    for (code, name, seats, mtow, wake, letter, quota_day, quota_night,
         ground) in AIRCRAFT_TABLE:
        out.append({
            "aircraft_type": code, "name": name, "seats": seats,
            "mtow_tonnes": mtow, "wake_category": wake, "code_letter": letter,
            "quota_count_day": quota_day, "quota_count_night": quota_night,
            "minimum_ground_minutes": ground,
            "note": f"{name}: {seats} seats, {mtow} tonnes, wake category {wake}, "
                    f"aerodrome code letter {letter}, quota count {quota_night} by "
                    f"night, {ground} minutes minimum on stand.",
        })
    return out


def build_airlines(rng: random.Random) -> list[dict[str, Any]]:
    out = []
    used: set[str] = set()
    for index in range(AIRLINE_COUNT):
        first = AIRLINE_FIRST[index % len(AIRLINE_FIRST)]
        suffix, kind = AIRLINE_KIND[(index // len(AIRLINE_FIRST))
                                    % len(AIRLINE_KIND)]
        designator = f"{first[:2].upper()}{suffix[0].upper()}"
        while designator in used:
            designator = f"{first[:2].upper()}{rng.choice('XYZQJ')}"
        used.add(designator)
        out.append({
            "airline_id": f"AL-{index + 4001}",
            "name": f"{first} {suffix}",
            "designator": designator,
            "business_model": kind,
            "home_country": rng.choice(["GB", "NL", "FR", "DE", "ES", "IT", "CH",
                                        "AT", "DK", "SE", "IE", "PT", "BE", "AE",
                                        "HK", "SG"]),
            "note": f"{first} {suffix}: invented carrier, {kind.lower().replace('_', ' ')}.",
        })
    return out


def scenario_list(count: int) -> list[str]:
    total = sum(w for _, w in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop(out.index("CLEAN"))
    while len(out) < count:
        out.append("CLEAN")
    return out


DIURNAL_WEIGHTS = [
    (6, 5), (7, 9), (8, 10), (9, 9), (10, 8), (11, 8), (12, 8), (13, 8),
    (14, 8), (15, 8), (16, 8), (17, 9), (18, 9), (19, 8), (20, 6), (21, 4),
    (22, 2),
]


def draw_time(rng: random.Random) -> int:
    hours = [h for h, _ in DIURNAL_WEIGHTS]
    weights = [w for _, w in DIURNAL_WEIGHTS]
    hour = rng.choices(hours, weights=weights, k=1)[0]
    return hour * 60 + rng.randrange(0, 60, COORDINATION_GRID_MINUTES)


DAY_PATTERNS = [
    ([1, 2, 3, 4, 5, 6, 7], 34), ([1, 2, 3, 4, 5], 22), ([1, 3, 5], 10),
    ([2, 4, 6], 8), ([6, 7], 8), ([1, 2, 3, 4, 5, 7], 8), ([5, 7], 5),
    ([3], 3), ([6], 2),
]


# --------------------------------------------------------------------------- #
# The record set: a season's slot requests                                    #
# --------------------------------------------------------------------------- #
AIRPORT_DEMAND_WEIGHTS = {
    "EGLL": 10, "EGKK": 6, "EGSS": 5, "EHAM": 11, "LFPG": 12, "LFPO": 6,
    "EDDF": 10, "EDDM": 9, "EDDL": 5, "LSZH": 6, "EBBR": 6, "LEMD": 10,
    "LEBL": 9, "LIRF": 9, "LIMC": 6, "LOWW": 7, "EKCH": 7, "ESSA": 7,
    "EIDW": 6, "LPPT": 5, "EGCC": 6, "OMDB": 9, "VHHH": 9, "WSSS": 7,
}


def build_requests(rng: random.Random, airports: list[dict[str, Any]],
                   aircraft: list[dict[str, Any]], airlines: list[dict[str, Any]],
                   count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_icao = {a["icao"]: a for a in airports}
    wide_body = [t for t in aircraft if CODE_LETTER_ORDER[t["code_letter"]] >= 5]
    narrow_body = [t for t in aircraft
                   if CODE_LETTER_ORDER[t["code_letter"]] <= 4]
    loud = sorted(aircraft, key=lambda t: -t["quota_count_night"])[:6]

    # Each airport gets the hour and the day of the week its coordinator dreads,
    # so the pressure scenarios land where pressure actually shows.
    peak = {}
    for airport in airports:
        peak[airport["icao"]] = (rng.choice([7, 8, 9, 17, 18, 19]),
                                 rng.choice([1, 4, 5, 7]))

    icaos = list(AIRPORT_DEMAND_WEIGHTS)
    weights = [AIRPORT_DEMAND_WEIGHTS[i] for i in icaos]
    scenarios = scenario_list(count)
    rng.shuffle(scenarios)

    requests: list[dict[str, Any]] = []
    historic: list[dict[str, Any]] = []
    index = 0
    rotation = 0
    while len(requests) < count:
        scenario = scenarios[len(requests)]
        if scenario in ("PEAK_PRESSURE", "TERMINAL_PRESSURE", "STAND_PRESSURE",
                        "CURFEW", "NIGHT_QUOTA", "OUTSIDE_HOURS"):
            if scenario == "CURFEW":
                pool = [a for a in airports
                        if a["night_period_start"] != a["night_period_end"]
                        and a["night_quota_count_season"] == 0]
            elif scenario == "NIGHT_QUOTA":
                pool = [a for a in airports if a["night_quota_count_season"] > 0]
            elif scenario == "OUTSIDE_HOURS":
                pool = [a for a in airports
                        if a["open_hour"] > 0.0 or a["close_hour"] < 24.0]
            else:
                pool = airports
            airport = rng.choice(pool)
        else:
            airport = by_icao[rng.choices(icaos, weights=weights, k=1)[0]]
        airline = rng.choice(airlines)
        peak_hour, peak_day = peak[airport["icao"]]

        if scenario in ("PEAK_PRESSURE", "TERMINAL_PRESSURE", "STAND_PRESSURE"):
            # Pressure is put on one grid time on one day of the week, because a
            # rolling ten-minute limit is breached by a cluster and not by a busy
            # afternoon.
            days = [peak_day]
            arrival_minutes = peak_hour * 60
        elif scenario == "CURFEW":
            start = int(round(airport["night_period_start"] * 60))
            arrival_minutes = (start + rng.randrange(
                10, 180, COORDINATION_GRID_MINUTES)) % 1440
            days = rng.choices([p for p, _ in DAY_PATTERNS],
                               weights=[w for _, w in DAY_PATTERNS], k=1)[0]
        elif scenario == "NIGHT_QUOTA":
            start = int(round(airport["night_period_start"] * 60))
            arrival_minutes = (start + rng.randrange(
                5, 150, COORDINATION_GRID_MINUTES)) % 1440
            days = [peak_day]
        elif scenario == "OUTSIDE_HOURS":
            before = rng.random() < 0.5
            if before and airport["open_hour"] > 0.0:
                arrival_minutes = max(0, int(round(airport["open_hour"] * 60))
                                      - rng.randrange(
                                          COORDINATION_GRID_MINUTES, 90,
                                          COORDINATION_GRID_MINUTES))
            else:
                arrival_minutes = min(1435, int(round(airport["close_hour"] * 60))
                                      + rng.randrange(
                                          COORDINATION_GRID_MINUTES, 90,
                                          COORDINATION_GRID_MINUTES))
            days = rng.choices([p for p, _ in DAY_PATTERNS],
                               weights=[w for _, w in DAY_PATTERNS], k=1)[0]
        else:
            arrival_minutes = draw_time(rng)
            days = rng.choices([p for p, _ in DAY_PATTERNS],
                               weights=[w for _, w in DAY_PATTERNS], k=1)[0]
        if scenario == "OFF_GRID":
            arrival_minutes += rng.choice([1, 2, 3, 4])

        if scenario == "TERMINAL_PRESSURE":
            kind = rng.choice([t for t in aircraft if t["seats"] >= 300])
        elif scenario == "STAND_PRESSURE":
            kind = rng.choice(wide_body)
        elif scenario == "NIGHT_QUOTA":
            kind = rng.choice(loud)
        elif scenario == "CODE_TOO_LARGE":
            kind = rng.choice([t for t in aircraft if t["code_letter"] == "F"])
            airport = rng.choice([a for a in airports
                                  if a["reference_code"] == "E"])
        elif airline["business_model"] == "REGIONAL":
            kind = rng.choice(narrow_body[:7])
        elif airline["business_model"] == "LOW_COST":
            kind = rng.choice([t for t in aircraft
                               if t["code_letter"] == "C" and t["seats"] >= 140])
        else:
            kind = rng.choice(aircraft)

        period_start = SEASON_START
        period_end = SEASON_END
        gaps: list[list[str]] = []
        if scenario == "NOT_A_SERIES":
            days = [rng.choice(days)]
            weeks = rng.randint(1, 4)
            period_start = SEASON_START + timedelta(days=rng.randint(0, 120))
            period_end = period_start + timedelta(days=7 * weeks - 1)
        elif scenario == "BROKEN_SERIES":
            gap_start = SEASON_START + timedelta(days=rng.randint(40, 110))
            gaps = [[gap_start.isoformat(),
                     (gap_start + timedelta(days=rng.randint(21, 49))).isoformat()]]

        rotation += 1
        service = rng.choice(SERVICE_TYPES)
        if airline["business_model"] == "CARGO":
            service = "SCHEDULED_CARGO"
        elif airline["business_model"] == "CHARTER":
            service = "CHARTER_PASSENGER"
        terminal = f"T{rng.randint(1, max(1, airport['runways']))}"
        seats = max(1, int(round(kind["seats"] * rng.uniform(0.86, 1.0))))
        ground = kind["minimum_ground_minutes"]
        buffer_minutes = (rng.randrange(-20, -4, 5)
                          if scenario == "TIGHT_TURNAROUND"
                          else rng.randrange(5, 90, 5))
        departure_minutes = (arrival_minutes + ground + buffer_minutes) % 1440

        if scenario == "PEAK_PRESSURE" and rng.random() < 0.5:
            # Half the pressure is put on the departure runway, because an
            # arrival limit and a departure limit are different numbers and a
            # schedule can breach either one on its own.
            legs = [("DEP", arrival_minutes)]
        else:
            legs = [("ARR", arrival_minutes)]
            if rng.random() < 0.82 or scenario == "TIGHT_TURNAROUND":
                legs.append(("DEP", departure_minutes))

        rotation_ids = []
        for position, (movement, minutes) in enumerate(legs):
            if len(requests) >= count and position > 0:
                break
            flight = f"{airline['designator']}{rng.randint(100, 9899)}"
            request_id = f"SR-{index + 500001}"
            rotation_ids.append(request_id)

            claims_historic = False
            historic_id = None
            if scenario == "PHANTOM_HISTORIC":
                claims_historic = True
            elif scenario in ("HISTORIC_LOST", "CHANGED_HISTORIC") \
                    or (scenario in ("CLEAN", "PEAK_PRESSURE", "TIGHT_TURNAROUND",
                                     "POOR_PERFORMANCE", "INTENTIONAL_OFF_SLOT",
                                     "TERMINAL_PRESSURE", "STAND_PRESSURE",
                                     "BROKEN_SERIES", "DUPLICATE")
                        and rng.random() < 0.62):
                claims_historic = True
                allocated = series_occurrences(SEASON_START, SEASON_END, days)
                if scenario == "HISTORIC_LOST":
                    operated = int(allocated * rng.uniform(0.42, 0.79))
                else:
                    operated = int(allocated * rng.uniform(0.84, 1.0))
                historic_minutes = minutes
                if scenario == "CHANGED_HISTORIC":
                    historic_minutes = (minutes + rng.choice([-60, -45, -30, 30,
                                                              45, 60])) % 1440
                historic_id = f"HS-{len(historic) + 300001}"
                historic.append({
                    "historic_series_id": historic_id,
                    "season": EQUIVALENT_SEASON_CODE,
                    "airport_icao": airport["icao"],
                    "airline_id": airline["airline_id"],
                    "movement": movement,
                    "slot_time": clock(historic_minutes),
                    "days_of_week": sorted(days),
                    "slots_allocated": allocated,
                    "slots_operated": max(0, min(allocated, operated)),
                })

            claims_new_entrant = scenario in ("NEW_ENTRANT", "FALSE_NEW_ENTRANT")
            off_slot = 0
            deviation = round(rng.gauss(0.0, 3.0), 2)
            prior = historic[-1]["slots_operated"] if historic_id else 0
            if scenario == "POOR_PERFORMANCE" and prior > 0:
                off_slot = int(prior * rng.uniform(0.24, 0.52))
            elif prior > 0:
                off_slot = int(prior * rng.uniform(0.0, 0.14))
            if scenario == "INTENTIONAL_OFF_SLOT":
                deviation = round(rng.choice([-1.0, 1.0])
                                  * rng.uniform(INTENTIONAL_OFF_SLOT_BIAS_MINUTES
                                                + 2.0, 34.0), 2)
                off_slot = max(off_slot,
                               math.ceil(prior * INTENTIONAL_OFF_SLOT_SHARE)
                               if prior else 0)

            requests.append({
                "request_id": request_id,
                "rotation_id": f"RT-{rotation + 200001}",
                "airport_icao": airport["icao"],
                "airline_id": airline["airline_id"],
                "flight_number": flight,
                "movement": movement,
                "requested_time": clock(minutes),
                "days_of_week": sorted(days),
                "period_start": period_start.isoformat(),
                "period_end": period_end.isoformat(),
                "excluded_periods": [list(g) for g in gaps],
                "aircraft_type": kind["aircraft_type"],
                "seats": seats,
                "service_type": service,
                "terminal": terminal,
                "claims_historic_precedence": claims_historic,
                "historic_series_id": historic_id,
                "claims_new_entrant": claims_new_entrant,
                "prior_season_slots_operated": prior,
                "prior_season_off_slot_count": off_slot,
                "prior_season_mean_deviation_minutes": deviation,
                "synthetic_scenario": scenario,
                "synthetic_expected_flags": [],
            })
            index += 1
        for other in requests[-len(rotation_ids):]:
            other["rotation_request_ids"] = list(rotation_ids)

    # The duplicate scenario is made true of the data by copying a request that is
    # already in the file, because a duplicate that differs in any field is not one.
    duplicates = [r for r in requests if r["synthetic_scenario"] == "DUPLICATE"]
    for first, second in zip(duplicates[0::2], duplicates[1::2]):
        for field in ("airport_icao", "airline_id", "movement", "requested_time",
                      "days_of_week", "period_start", "period_end",
                      "aircraft_type", "seats", "terminal", "excluded_periods"):
            second[field] = (list(first[field])
                             if isinstance(first[field], list) else first[field])
    return requests, historic


# --------------------------------------------------------------------------- #
# The submitted schedule's demand against the declared capacity               #
# --------------------------------------------------------------------------- #
GRID_POINTS = 1440 // COORDINATION_GRID_MINUTES


def empty_profile() -> dict[str, list[float]]:
    return {"arrivals": [0.0] * GRID_POINTS, "departures": [0.0] * GRID_POINTS,
            "movements": [0.0] * GRID_POINTS, "passengers": [0.0] * GRID_POINTS,
            "stand_occupancy": [0.0] * GRID_POINTS,
            "wide_body_occupancy": [0.0] * GRID_POINTS}


def build_demand(requests: list[dict[str, Any]], airports: dict[str, Any],
                 aircraft: dict[str, Any]) -> dict[str, Any]:
    """The schedule as submitted, bucketed onto the coordination grid.

    A slot is a permission for a time on a day of the week, so the demand that has
    to fit inside a declared capacity is the demand on each day of the week -- not
    the average over the season, and not the busiest single date.
    """
    profiles: dict[tuple[str, int], dict[str, list[float]]] = {}
    daily: dict[tuple[str, int], float] = defaultdict(float)
    night_quota: dict[tuple[str, int], float] = defaultdict(float)
    night_movements: dict[tuple[str, int], float] = defaultdict(float)
    by_airline_day: dict[tuple[str, str, int], int] = defaultdict(int)
    signatures: dict[tuple, int] = defaultdict(int)

    for request in requests:
        airport = airports[request["airport_icao"]]
        kind = aircraft[request["aircraft_type"]]
        minutes = minutes_of_day(request["requested_time"])
        slot = minutes // COORDINATION_GRID_MINUTES
        occurrences = series_occurrences(
            date.fromisoformat(request["period_start"]),
            date.fromisoformat(request["period_end"]), request["days_of_week"])
        for weekday in request["days_of_week"]:
            key = (request["airport_icao"], weekday)
            profile = profiles.setdefault(key, empty_profile())
            profile["movements"][slot] += 1.0
            daily[key] += 1.0
            by_airline_day[(request["airport_icao"], request["airline_id"],
                            weekday)] += 1
            if request["movement"] == "ARR":
                profile["arrivals"][slot] += 1.0
                profile["passengers"][slot] += request["seats"] * PASSENGERS_PER_SEAT
                # A stand is occupied from the moment the aircraft arrives until it
                # has had the minimum ground time its type needs.
                span = max(1, math.ceil(kind["minimum_ground_minutes"]
                                        / COORDINATION_GRID_MINUTES))
                for step in range(span):
                    position = (slot + step) % GRID_POINTS
                    profile["stand_occupancy"][position] += 1.0
                    if CODE_LETTER_ORDER[kind["code_letter"]] >= 5:
                        profile["wide_body_occupancy"][position] += 1.0
            else:
                profile["departures"][slot] += 1.0
                profile["passengers"][slot] += request["seats"] * PASSENGERS_PER_SEAT
            if in_window(minutes, airport["night_period_start"],
                         airport["night_period_end"]):
                night_quota[key] += kind["quota_count_night"]
                night_movements[key] += 1.0
        signatures[(request["airport_icao"], request["airline_id"],
                    request["movement"], request["requested_time"],
                    tuple(request["days_of_week"]), request["period_start"],
                    request["period_end"])] += 1
        request["_occurrences"] = occurrences
    return {"profiles": profiles, "daily": daily, "night_quota": night_quota,
            "night_movements": night_movements, "by_airline_day": by_airline_day,
            "signatures": signatures}


def window_peak(series: list[float], slot: int, window_minutes: int) -> float:
    """The largest total over any window of that length that contains this slot.

    Rolling windows, not clock hours: a limit that only bites on the hour is a
    limit an airline schedules around.
    """
    span = max(1, window_minutes // COORDINATION_GRID_MINUTES)
    best = 0.0
    for offset in range(span):
        start = slot - offset
        total = sum(series[(start + step) % GRID_POINTS] for step in range(span))
        if total > best:
            best = total
    return best


# --------------------------------------------------------------------------- #
# Derived truth: the same rules the service applies                           #
# --------------------------------------------------------------------------- #
def evaluate_request(request: dict[str, Any], airport: dict[str, Any],
                     kind: dict[str, Any], historic: dict[str, Any] | None,
                     demand: dict[str, Any],
                     rotation: list[dict[str, Any]]) -> dict[str, Any]:
    minutes = minutes_of_day(request["requested_time"])
    slot = minutes // COORDINATION_GRID_MINUTES
    occurrences = series_occurrences(
        date.fromisoformat(request["period_start"]),
        date.fromisoformat(request["period_end"]), request["days_of_week"])
    contiguous = series_is_contiguous(
        date.fromisoformat(request["period_start"]),
        date.fromisoformat(request["period_end"]), request["days_of_week"],
        request["excluded_periods"])
    is_series = occurrences >= SERIES_MINIMUM_SLOTS

    entitled = False
    matches_historic = False
    utilisation = None
    if historic is not None:
        utilisation = (historic["slots_operated"] / historic["slots_allocated"]
                       if historic["slots_allocated"] > 0 else 0.0)
        entitled = historic_entitled(historic["slots_allocated"],
                                     historic["slots_operated"])
        matches_historic = (historic["slot_time"] == request["requested_time"]
                            and historic["days_of_week"]
                            == request["days_of_week"]
                            and historic["movement"] == request["movement"])

    # The new entrant test is taken on the day of the week, because that is how the
    # regulation words it: fewer than five slots at that airport on that day.
    day_holdings = {weekday: demand["by_airline_day"][
        (request["airport_icao"], request["airline_id"], weekday)]
        for weekday in request["days_of_week"]}
    largest_holding = max(day_holdings.values()) if day_holdings else 0
    new_entrant = largest_holding < NEW_ENTRANT_SLOT_LIMIT

    if entitled and matches_historic and is_series:
        priority = "HISTORIC"
    elif entitled and is_series:
        priority = "CHANGE_TO_HISTORIC"
    elif new_entrant and request["claims_new_entrant"]:
        priority = "NEW_ENTRANT"
    else:
        priority = "OTHER"

    windows = []
    exceeded = set()
    for weekday in request["days_of_week"]:
        profile = demand["profiles"].get((request["airport_icao"], weekday))
        if profile is None:
            continue
        for window in ROLLING_WINDOWS_MINUTES:
            for stream, hourly, code in (
                    ("arrivals", airport["arrivals_per_hour"], "ARRIVAL"),
                    ("departures", airport["departures_per_hour"], "DEPARTURE"),
                    ("movements", airport["movements_per_hour"], "TOTAL")):
                if stream == "arrivals" and request["movement"] != "ARR":
                    continue
                if stream == "departures" and request["movement"] != "DEP":
                    continue
                limit = rolling_limit(hourly, window)
                peak = window_peak(profile[stream], slot, window)
                windows.append({"weekday": weekday, "stream": code,
                                "window_minutes": window, "demand": peak,
                                "limit": limit, "within": peak <= limit})
                if peak > limit:
                    exceeded.add(code)
            passengers = window_peak(profile["passengers"], slot, window)
            passenger_limit = rolling_limit(
                airport["terminal_passengers_per_hour"], window)
            windows.append({"weekday": weekday, "stream": "PASSENGERS",
                            "window_minutes": window, "demand": passengers,
                            "limit": passenger_limit,
                            "within": passengers <= passenger_limit})
            if passengers > passenger_limit:
                exceeded.add("PASSENGERS")
        if request["movement"] == "ARR":
            # The aircraft is on stand for the whole of its ground time, so the
            # constraint has to be read over that span and not only at the moment
            # it lands.
            span = max(1, math.ceil(kind["minimum_ground_minutes"]
                                    / COORDINATION_GRID_MINUTES))
            stands = max(profile["stand_occupancy"][(slot + step) % GRID_POINTS]
                         for step in range(span))
            wide = max(profile["wide_body_occupancy"][(slot + step) % GRID_POINTS]
                       for step in range(span))
            windows.append({"weekday": weekday, "stream": "STANDS",
                            "window_minutes": 0, "demand": stands,
                            "limit": airport["coordinated_stands"],
                            "within": stands <= airport["coordinated_stands"]})
            windows.append({"weekday": weekday, "stream": "WIDE_BODY_STANDS",
                            "window_minutes": 0, "demand": wide,
                            "limit": airport["coordinated_wide_body_stands"],
                            "within": wide
                            <= airport["coordinated_wide_body_stands"]})
            if stands > airport["coordinated_stands"]:
                exceeded.add("STANDS")
            if wide > airport["coordinated_wide_body_stands"]:
                exceeded.add("WIDE_BODY_STANDS")

    in_night = in_window(minutes, airport["night_period_start"],
                         airport["night_period_end"])
    night_quota_used = 0.0
    night_movements_used = 0.0
    for weekday in request["days_of_week"]:
        key = (request["airport_icao"], weekday)
        night_quota_used = max(night_quota_used, demand["night_quota"][key])
        night_movements_used = max(night_movements_used,
                                   demand["night_movements"][key])

    off_slot_rate = (request["prior_season_off_slot_count"]
                     / request["prior_season_slots_operated"]
                     if request["prior_season_slots_operated"] > 0 else 0.0)

    partner = None
    ground_gap = None
    if request["movement"] == "ARR":
        partner = next((r for r in rotation if r["movement"] == "DEP"), None)
    else:
        partner = next((r for r in rotation if r["movement"] == "ARR"), None)
    if partner is not None:
        arrival = request if request["movement"] == "ARR" else partner
        departure = partner if request["movement"] == "ARR" else request
        gap = (minutes_of_day(departure["requested_time"])
               - minutes_of_day(arrival["requested_time"]))
        if gap < 0:
            gap += 1440
        ground_gap = gap

    signature = (request["airport_icao"], request["airline_id"],
                 request["movement"], request["requested_time"],
                 tuple(request["days_of_week"]), request["period_start"],
                 request["period_end"])

    return {
        "requested_minutes": minutes,
        "occurrences": occurrences,
        "is_series": is_series,
        "series_contiguous": contiguous,
        "historic_utilisation": utilisation,
        "historic_entitled": entitled,
        "matches_historic": matches_historic,
        "day_holdings": day_holdings,
        "largest_day_holding": largest_holding,
        "new_entrant": new_entrant,
        "priority": priority,
        "windows": windows,
        "exceeded": sorted(exceeded),
        "daily_demand": max(
            (demand["daily"][(request["airport_icao"], weekday)]
             for weekday in request["days_of_week"]), default=0.0),
        "daily_limit": airport["movements_per_day"],
        "in_night_period": in_night,
        "night_quota_used": night_quota_used,
        "night_quota_limit": airport["night_quota_count_per_night"],
        "night_movements_used": night_movements_used,
        "night_movements_limit": airport["night_movements_per_night"],
        "night_is_ban": (airport["night_period_start"]
                         != airport["night_period_end"]
                         and airport["night_quota_count_season"] == 0),
        "outside_hours": outside_operating_hours(minutes, airport["open_hour"],
                                                 airport["close_hour"]),
        "on_grid": on_coordination_grid(minutes),
        "code_permitted": (CODE_LETTER_ORDER[kind["code_letter"]]
                           <= CODE_LETTER_ORDER[airport["reference_code"]]),
        "off_slot_rate": off_slot_rate,
        "ground_gap_minutes": ground_gap,
        "minimum_ground_minutes": kind["minimum_ground_minutes"],
        "duplicate_count": demand["signatures"][signature],
    }


def derive_flags(request: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if not view["is_series"]:
        flags.append("NOT_A_SERIES")
    if not view["series_contiguous"]:
        flags.append("SERIES_NOT_CONTIGUOUS")
    if request["claims_historic_precedence"] \
            and request["historic_series_id"] is None:
        flags.append("HISTORIC_CLAIM_WITHOUT_PRIOR_SERIES")
    if request["historic_series_id"] is not None:
        if view["historic_entitled"]:
            if view["matches_historic"] and view["is_series"]:
                flags.append("HISTORIC_PRECEDENCE_CONFIRMED")
            else:
                flags.append("CHANGE_TO_HISTORIC_REQUESTED")
        else:
            flags.append("HISTORIC_PRECEDENCE_LOST")
            flags.append("UTILISATION_BELOW_THRESHOLD")
    if request["claims_new_entrant"]:
        if view["new_entrant"]:
            flags.append("NEW_ENTRANT_QUALIFIED")
        else:
            flags.append("NEW_ENTRANT_CLAIM_INVALID")
    if "ARRIVAL" in view["exceeded"]:
        flags.append("ARRIVAL_CAPACITY_EXCEEDED")
    if "DEPARTURE" in view["exceeded"]:
        flags.append("DEPARTURE_CAPACITY_EXCEEDED")
    if "TOTAL" in view["exceeded"]:
        flags.append("MOVEMENT_CAPACITY_EXCEEDED")
    if "PASSENGERS" in view["exceeded"]:
        flags.append("TERMINAL_CAPACITY_EXCEEDED")
    if "STANDS" in view["exceeded"]:
        flags.append("STAND_CAPACITY_EXCEEDED")
    if "WIDE_BODY_STANDS" in view["exceeded"]:
        flags.append("WIDE_BODY_STAND_CAPACITY_EXCEEDED")
    if view["in_night_period"] and view["night_is_ban"]:
        flags.append("NIGHT_PERIOD_CLOSED")
    if view["in_night_period"] and not view["night_is_ban"]:
        if view["night_quota_used"] > view["night_quota_limit"]:
            flags.append("NIGHT_QUOTA_EXCEEDED")
        if view["night_movements_used"] > view["night_movements_limit"]:
            flags.append("NIGHT_MOVEMENT_LIMIT_EXCEEDED")
    if view["outside_hours"]:
        flags.append("OUTSIDE_OPERATING_HOURS")
    if not view["on_grid"]:
        flags.append("TIME_NOT_ON_COORDINATION_GRID")
    if not view["code_permitted"]:
        flags.append("AERODROME_CODE_EXCEEDED")
    if view["off_slot_rate"] > OFF_SLOT_RATE_LIMIT:
        flags.append("SLOT_PERFORMANCE_POOR")
    if abs(request["prior_season_mean_deviation_minutes"]) \
            > INTENTIONAL_OFF_SLOT_BIAS_MINUTES \
            and view["off_slot_rate"] >= INTENTIONAL_OFF_SLOT_SHARE:
        flags.append("INTENTIONAL_OFF_SLOT_SUSPECTED")
    if view["ground_gap_minutes"] is not None \
            and view["ground_gap_minutes"] < view["minimum_ground_minutes"]:
        flags.append("TURNAROUND_BELOW_MINIMUM")
    if view["duplicate_count"] > 1:
        flags.append("DUPLICATE_REQUEST")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    airport_rows = build_airports()
    aircraft_rows = build_aircraft_types()
    airline_rows = build_airlines(rng)
    request_rows, historic_rows = build_requests(rng, airport_rows, aircraft_rows,
                                                 airline_rows, count)
    airports = {a["icao"]: a for a in airport_rows}
    aircraft = {t["aircraft_type"]: t for t in aircraft_rows}
    historic = {h["historic_series_id"]: h for h in historic_rows}

    demand = build_demand(request_rows, airports, aircraft)
    by_rotation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for request in request_rows:
        by_rotation[request["rotation_id"]].append(request)
    for request in request_rows:
        rotation = [r for r in by_rotation[request["rotation_id"]]
                    if r["request_id"] != request["request_id"]]
        view = evaluate_request(request, airports[request["airport_icao"]],
                                aircraft[request["aircraft_type"]],
                                historic.get(request["historic_series_id"]),
                                demand, rotation)
        request["synthetic_expected_flags"] = derive_flags(request, view)
    for request in request_rows:
        request.pop("_occurrences", None)

    policy = {
        "name": "Seasonal slot coordination at Level 3 airports",
        "standard": "IATA/ACI/WWACG Worldwide Airport Slot Guidelines, and "
                    "Council Regulation (EEC) No 95/93 on common rules for the "
                    "allocation of slots at Community airports as amended: "
                    "Article 2(m) on a series of slots, Article 8(2) on historic "
                    "precedence, Article 10(2) on the eighty per cent "
                    "utilisation test and Article 10(6) on the half of the pool "
                    "reserved for new entrants.",
        "as_of_utc": iso_utc(anchor),
        "season": SEASON_CODE,
        "season_start": SEASON_START.isoformat(),
        "season_end": SEASON_END.isoformat(),
        "season_days": SEASON_DAYS,
        "equivalent_season": EQUIVALENT_SEASON_CODE,
        "series_minimum_slots": SERIES_MINIMUM_SLOTS,
        "historic_utilisation_threshold": HISTORIC_UTILISATION_THRESHOLD,
        "new_entrant_slot_limit": NEW_ENTRANT_SLOT_LIMIT,
        "new_entrant_pool_share": NEW_ENTRANT_POOL_SHARE,
        "coordination_grid_minutes": COORDINATION_GRID_MINUTES,
        "rolling_windows_minutes": list(ROLLING_WINDOWS_MINUTES),
        "retiming_tolerance_minutes": RETIMING_TOLERANCE_MINUTES,
        "off_slot_tolerance_minutes": OFF_SLOT_TOLERANCE_MINUTES,
        "off_slot_rate_limit": OFF_SLOT_RATE_LIMIT,
        "intentional_off_slot_bias_minutes": INTENTIONAL_OFF_SLOT_BIAS_MINUTES,
        "intentional_off_slot_share": INTENTIONAL_OFF_SLOT_SHARE,
        "passengers_per_seat": PASSENGERS_PER_SEAT,
        "stand_occupancy_hours": STAND_OCCUPANCY_HOURS,
        "allocation_priority": ["HISTORIC", "CHANGE_TO_HISTORIC", "NEW_ENTRANT",
                                "OTHER"],
        "notes": "Airports and aircraft types are real, publicly documented "
                 "infrastructure and equipment; the declared capacities are "
                 "representative of published coordination parameters rather "
                 "than any one season's official figures. The carriers, flight "
                 "numbers, requests and performance records are invented.",
    }

    return {
        "policy": policy,
        "airports": airport_rows,
        "aircraft_types": aircraft_rows,
        "airlines": airline_rows,
        "historic_series": historic_rows,
        "slot_requests": request_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, usable periods."""
    airports = {a["icao"]: a for a in body["airports"]}
    aircraft = {t["aircraft_type"]: t for t in body["aircraft_types"]}
    airlines = {a["airline_id"]: a for a in body["airlines"]}
    historic = {h["historic_series_id"]: h for h in body["historic_series"]}
    if len(airports) != len(body["airports"]):
        raise AssertionError("duplicate airport")
    if len(aircraft) != len(body["aircraft_types"]):
        raise AssertionError("duplicate aircraft type")
    if len(airlines) != len(body["airlines"]):
        raise AssertionError("duplicate airline")
    if len(historic) != len(body["historic_series"]):
        raise AssertionError("duplicate historic series")
    for airport in body["airports"]:
        if airport["movements_per_hour"] <= 0:
            raise AssertionError(f"{airport['icao']}: no declared capacity")
        if airport["arrivals_per_hour"] + airport["departures_per_hour"] \
                < airport["movements_per_hour"]:
            raise AssertionError(f"{airport['icao']}: the directional limits cannot "
                                 "reach the total")
        if airport["reference_code"] not in CODE_LETTER_ORDER:
            raise AssertionError(f"{airport['icao']}: unknown reference code")
        if airport["stands"] <= 0 or airport["wide_body_stands"] < 0:
            raise AssertionError(f"{airport['icao']}: no stands")
        if airport["wide_body_stands"] > airport["stands"]:
            raise AssertionError(f"{airport['icao']}: more wide-body stands than "
                                 "stands")
        if not 0.0 <= airport["open_hour"] <= 24.0:
            raise AssertionError(f"{airport['icao']}: an impossible opening hour")
    for kind in body["aircraft_types"]:
        if kind["seats"] <= 0 or kind["mtow_tonnes"] <= 0:
            raise AssertionError(f"{kind['aircraft_type']}: an impossible aircraft")
        if kind["code_letter"] not in CODE_LETTER_ORDER:
            raise AssertionError(f"{kind['aircraft_type']}: unknown code letter")
        if kind["wake_category"] not in ("L", "M", "H", "J"):
            raise AssertionError(f"{kind['aircraft_type']}: unknown wake category")
        if kind["minimum_ground_minutes"] <= 0:
            raise AssertionError(f"{kind['aircraft_type']}: no ground time")
    for series in body["historic_series"]:
        if series["airport_icao"] not in airports:
            raise AssertionError(f"{series['historic_series_id']}: unknown airport")
        if series["airline_id"] not in airlines:
            raise AssertionError(f"{series['historic_series_id']}: unknown airline")
        if series["slots_allocated"] <= 0:
            raise AssertionError(f"{series['historic_series_id']}: allocated nothing")
        if not 0 <= series["slots_operated"] <= series["slots_allocated"]:
            raise AssertionError(f"{series['historic_series_id']}: operated more than "
                                 "allocated")
    seen = set()
    for request in body["slot_requests"]:
        rid = request["request_id"]
        if rid in seen:
            raise AssertionError(f"duplicate request_id {rid}")
        seen.add(rid)
        if request["airport_icao"] not in airports:
            raise AssertionError(f"{rid}: unknown airport")
        if request["airline_id"] not in airlines:
            raise AssertionError(f"{rid}: unknown airline")
        if request["aircraft_type"] not in aircraft:
            raise AssertionError(f"{rid}: unknown aircraft type")
        if request["historic_series_id"] is not None \
                and request["historic_series_id"] not in historic:
            raise AssertionError(f"{rid}: unknown historic series")
        if request["movement"] not in ("ARR", "DEP"):
            raise AssertionError(f"{rid}: unknown movement")
        if not request["days_of_week"] \
                or any(d < 1 or d > 7 for d in request["days_of_week"]):
            raise AssertionError(f"{rid}: an impossible day of the week")
        if sorted(set(request["days_of_week"])) != request["days_of_week"]:
            raise AssertionError(f"{rid}: the days are not distinct and sorted")
        start = date.fromisoformat(request["period_start"])
        end = date.fromisoformat(request["period_end"])
        if start > end:
            raise AssertionError(f"{rid}: a period that ends before it starts")
        if start < SEASON_START or end > SEASON_END:
            raise AssertionError(f"{rid}: a period outside the season")
        minutes = minutes_of_day(request["requested_time"])
        if not 0 <= minutes < 1440:
            raise AssertionError(f"{rid}: an impossible time of day")
        if request["seats"] <= 0 \
                or request["seats"] > aircraft[request["aircraft_type"]]["seats"]:
            raise AssertionError(f"{rid}: more seats than the type has")
        if request["prior_season_off_slot_count"] \
                > max(request["prior_season_slots_operated"], 0):
            raise AssertionError(f"{rid}: more off-slot operations than operations")
        for first, last in request["excluded_periods"]:
            if date.fromisoformat(first) > date.fromisoformat(last):
                raise AssertionError(f"{rid}: an excluded period that ends first")
        if request["request_id"] not in request["rotation_request_ids"]:
            raise AssertionError(f"{rid}: not in its own rotation")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "slot_coordination",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["slot_requests"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Times are local to the airport and on the "
                                  "five-minute coordination grid. Real airports "
                                  "and aircraft types; invented carriers, flight "
                                  "numbers and requests."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    requests = payload["slot_requests"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for request in requests:
        scenarios[request["synthetic_scenario"]] = \
            scenarios.get(request["synthetic_scenario"], 0) + 1
        for flag in request["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    slots = sum(series_occurrences(date.fromisoformat(r["period_start"]),
                                   date.fromisoformat(r["period_end"]),
                                   r["days_of_week"]) for r in requests)
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(requests):,} requests from {len(payload['airlines'])} carriers at "
        f"{len(payload['airports'])} airports, {slots:,} dated slots, "
        f"{len(payload['historic_series']):,} historic series",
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
