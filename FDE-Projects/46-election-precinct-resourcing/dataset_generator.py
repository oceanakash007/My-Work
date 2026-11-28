#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``polling_places.json`` for the Election Precinct Resourcing & Queue
Modelling service.

Sections
--------
* ``election``: the contest, the poll hours in local time, the arrival profile
  by half-hour, the service-time standards for each station, the wait-time
  standard and the statutory minimum ratios.
* ``jurisdictions``: 6 municipalities inside the county, each with its own
  time zone offset and language-minority determination.
* ``ballot_styles``: 24 styles with their contest count, page count and the
  equipment they are compatible with.
* ``equipment_models``: the ballot-marking devices, scanners and electronic
  poll books in the county's inventory, with their service characteristics
  and failure rates.
* ``inventory``: how many of each model the county actually owns, and how many
  are already committed to early voting.
* ``poll_workers``: 3,600 trained workers with their shift availability,
  language certifications, roles and home jurisdiction.
* ``precincts``: the 500 polling-place records (the record set) with
  registration, mail and early-voting shares, turnout expectation, ballot
  style, current equipment and staffing, accessibility, language requirement
  and ballot order.

Seeded scenarios (``synthetic_scenario``): CLEAN, UNDER_MACHINED, UNDERSTAFFED,
LONG_BALLOT, HIGH_TURNOUT_SURGE, EQUIPMENT_FAILURE, LANGUAGE_SUPPORT_GAP,
ACCESSIBILITY_GAP, BALLOT_SHORTAGE_RISK, SATURATED_PEAK (ground truth for
tests; the service never reads these fields).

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
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "polling_places.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 462026
SCHEMA_VERSION = "1.0.0"

POLL_OPEN_HOUR = 6
POLL_CLOSE_HOUR = 19
INTERVAL_MINUTES = 30
INTERVALS = (POLL_CLOSE_HOUR - POLL_OPEN_HOUR) * 60 // INTERVAL_MINUTES
WAIT_STANDARD_MINUTES = 30.0           # Presidential Commission on Election Administration, 2014
MACHINES_PER_REGISTERED = 400          # statutory minimum ratio
POLLBOOKS_PER_REGISTERED = 600
SCANNERS_PER_REGISTERED = 1200
MIN_POLL_WORKERS = 4
WORKERS_PER_1000_REGISTERED = 2.0
BALLOT_CONTINGENCY_PCT = 10.0          # statutory contingency over expected in-person turnout
WORKERS_OFF_CHECK_IN = 2       # door, ballot table and scanner
ASSISTANCE_MULTIPLIER = 2.5
PROVISIONAL_EXTRA_SECONDS = 240.0
SAME_DAY_EXTRA_SECONDS = 420.0
ACCESSIBLE_MACHINES_REQUIRED = 1       # Help America Vote Act section 301(a)(3)

# Arrival shape over the 26 half-hour intervals: the real morning and evening peaks
# with a lunch shoulder, from precinct arrival studies.
ARRIVAL_PROFILE = [
    0.0291, 0.0437, 0.0602, 0.0682, 0.0631, 0.0534, 0.0437, 0.0369,
    0.0320, 0.0291, 0.0272, 0.0291, 0.0330, 0.0340, 0.0291, 0.0252,
    0.0233, 0.0223, 0.0233, 0.0262, 0.0311, 0.0388, 0.0485, 0.0563,
    0.0534, 0.0398,
]

# model, kind, mean service seconds, service-time coefficient of variation,
# failure probability over the day, accessible
EQUIPMENT_MODELS = [
    ("BMD-ACCESSVOTE-5", "BALLOT_MARKING_DEVICE", 0.0, 0.55, 0.030, True),
    ("BMD-STANDARD-3", "BALLOT_MARKING_DEVICE", 0.0, 0.50, 0.025, False),
    ("BOOTH-PAPER", "BALLOT_MARKING_DEVICE", 0.0, 0.60, 0.004, False),
    ("SCAN-TABULATE-9", "SCANNER", 24.0, 0.35, 0.020, False),
    ("SCAN-TABULATE-7", "SCANNER", 31.0, 0.40, 0.035, False),
    ("EPB-ROSTER-4", "ELECTRONIC_POLL_BOOK", 46.0, 0.45, 0.028, False),
    ("EPB-ROSTER-2", "ELECTRONIC_POLL_BOOK", 58.0, 0.50, 0.045, False),
    ("PAPER-ROSTER", "ELECTRONIC_POLL_BOOK", 94.0, 0.70, 0.000, False),
]

# jurisdiction, name, time zone, VRA section 203 language, registered share
JURISDICTIONS = [
    ("JUR-01", "City of Harbor Ridge", "America/New_York", "SPANISH", 0.27),
    ("JUR-02", "Town of Quarrystone", "America/New_York", None, 0.11),
    ("JUR-03", "City of Northfield", "America/New_York", "CHINESE", 0.19),
    ("JUR-04", "Town of Larkspur", "America/New_York", None, 0.09),
    ("JUR-05", "City of Eastgate", "America/New_York", "SPANISH", 0.22),
    ("JUR-06", "Town of Pinehurst", "America/New_York", "VIETNAMESE", 0.12),
]

LANGUAGES = ["SPANISH", "CHINESE", "VIETNAMESE", "TAGALOG", "KOREAN"]
ROLES = ["INSPECTOR", "CLERK", "GREETER", "BALLOT_CLERK", "MACHINE_TECHNICIAN"]
SHIFTS = ["FULL_DAY", "MORNING", "AFTERNOON"]

PLACE_KINDS = ["SCHOOL", "CHURCH_HALL", "COMMUNITY_CENTRE", "FIRE_STATION", "LIBRARY",
               "MUNICIPAL_BUILDING", "SENIOR_CENTRE", "SPORTS_HALL"]
PLACE_NAMES = ["Alder", "Bellflower", "Cobblestone", "Dunmore", "Elmhurst", "Fairlane", "Garnet",
               "Hollybrook", "Ironwood", "Juniper", "Kestrel", "Longmeadow", "Marigold",
               "Northfield", "Oakhaven", "Primrose", "Quarrystone", "Rosemont", "Sablewood",
               "Thistledown", "Underwood", "Vireo", "Westbrook", "Yarrow"]
SURNAMES = ["Abara", "Bianchi", "Castellanos", "Delacroix", "Eriksson", "Ferreira", "Gallagher",
            "Haddad", "Ishikawa", "Jovanovic", "Kowalski", "Lindgren", "Moreau", "Nguyen",
            "Okonkwo", "Petrov", "Quiroga", "Rasmussen", "Silva", "Tanaka", "Ulloa", "Vasquez",
            "Weatherby", "Xiong", "Yarnell", "Zielinski"]
GIVEN = ["Ada", "Bram", "Cleo", "Dmitri", "Esme", "Felix", "Greta", "Hugo", "Iris", "Jonas",
         "Kira", "Luca", "Mira", "Nils", "Opal", "Piet", "Quinn", "Rosa", "Sven", "Tova"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 40), ("UNDER_MACHINED", 9), ("UNDERSTAFFED", 8), ("LONG_BALLOT", 7),
    ("HIGH_TURNOUT_SURGE", 7), ("EQUIPMENT_FAILURE", 7), ("LANGUAGE_SUPPORT_GAP", 6),
    ("ACCESSIBILITY_GAP", 5), ("BALLOT_SHORTAGE_RISK", 6), ("SATURATED_PEAK", 5),
]


# --------------------------------------------------------------------------- #
# Shared arithmetic (mirrors the service so the seeded records sit exactly on  #
# or off the line; the service never imports this module)                      #
# --------------------------------------------------------------------------- #
def booth_service_seconds(contests: int, pages: int, base: float, per_contest: float,
                          per_page: float) -> float:
    return base + per_contest * contests + per_page * max(0, pages - 1)


def loaded_booth_seconds(base: float, assistance: float, provisional: float,
                         same_day: float) -> float:
    """Marking time loaded for assistance, provisionals and same-day registration."""
    return (base * (1.0 + assistance * (ASSISTANCE_MULTIPLIER - 1.0))
            + provisional * PROVISIONAL_EXTRA_SECONDS
            + same_day * SAME_DAY_EXTRA_SECONDS)


def loaded_check_in_seconds(base: float, same_day: float) -> float:
    return base + same_day * SAME_DAY_EXTRA_SECONDS * 0.5


def peak_arrival_rate(expected_voters: float) -> float:
    """Voters per minute in the busiest half-hour."""
    return expected_voters * max(ARRIVAL_PROFILE) / INTERVAL_MINUTES


def servers_for_rho(arrival_rate: float, service_seconds: float, target_rho: float) -> int:
    """Smallest server count whose peak utilisation is at or below the target."""
    if arrival_rate <= 0 or service_seconds <= 0:
        return 1
    offered = arrival_rate * service_seconds / 60.0
    return max(1, int(math.ceil(offered / target_rho - 1e-9)))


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
def take_workers(worker_pool: dict, jur_code: str, count: int, needed_languages: set,
                 avoid_languages: bool) -> list:
    """Draw a crew from the jurisdiction's unassigned list; a worker serves one precinct only."""
    taken: list[dict] = []
    order = [jur_code] + [code for code in worker_pool if code != jur_code]
    if needed_languages and not avoid_languages:
        for language in sorted(needed_languages):
            for code in order:
                pool = worker_pool[code]
                found = next((i for i, w in enumerate(pool) if language in w["languages"]), None)
                if found is not None:
                    taken.append(pool.pop(found))
                    break
    for code in order:
        pool = worker_pool[code]
        position = 0
        while position < len(pool) and len(taken) < count:
            worker = pool[position]
            if avoid_languages and needed_languages & set(worker["languages"]):
                position += 1
                continue
            taken.append(pool.pop(position))
        if len(taken) >= count:
            break
    return taken


def build_precinct(rng: random.Random, index: int, scenario: str, styles: list,
                   jurisdiction: tuple, worker_pool: dict) -> dict:
    expected: list[str] = []
    jur_code, _jur_name, _tz, vra_language, _share = jurisdiction

    registered = int(rng.triangular(520, 4200, 1650))
    mail_share = round(rng.uniform(0.14, 0.42), 4)
    early_share = round(rng.uniform(0.10, 0.34), 4)
    turnout = round(rng.uniform(0.52, 0.86), 4)
    if scenario in ("HIGH_TURNOUT_SURGE", "SATURATED_PEAK"):
        turnout = round(min(0.95, turnout * rng.uniform(1.18, 1.32)), 4)
        mail_share = round(mail_share * 0.6, 4)
        early_share = round(early_share * 0.6, 4)
    in_person_share = max(0.08, 1.0 - mail_share - early_share)
    expected_voters = int(round(registered * turnout * in_person_share))

    if scenario in ("LONG_BALLOT", "SATURATED_PEAK"):
        style = max(styles, key=lambda s: s["contest_count"])
    else:
        style = rng.choice([s for s in styles if s["contest_count"] <= 28])

    provisional_rate = round(rng.uniform(0.004, 0.030), 5)
    same_day_rate = round(rng.uniform(0.0, 0.035), 5)
    assistance_rate = round(rng.uniform(0.02, 0.09), 5)
    booth_seconds = loaded_booth_seconds(
        booth_service_seconds(style["contest_count"], style["page_count"], 95.0, 11.0, 42.0),
        assistance_rate, provisional_rate, same_day_rate)
    checkin_model = rng.choices(["EPB-ROSTER-4", "EPB-ROSTER-2", "PAPER-ROSTER"],
                                weights=[62, 26, 12], k=1)[0]
    checkin_seconds = loaded_check_in_seconds(
        next(m[2] for m in EQUIPMENT_MODELS if m[0] == checkin_model), same_day_rate)
    scanner_model = rng.choices(["SCAN-TABULATE-9", "SCAN-TABULATE-7"], weights=[70, 30], k=1)[0]
    scanner_seconds = next(m[2] for m in EQUIPMENT_MODELS if m[0] == scanner_model)
    booth_model = rng.choices(["BMD-STANDARD-3", "BOOTH-PAPER"], weights=[64, 36], k=1)[0]

    accessible = 1 if rng.random() < 0.94 else 2
    if scenario == "ACCESSIBILITY_GAP":
        accessible = 0
        expected.append("NO_ACCESSIBLE_SYSTEM")

    lam = peak_arrival_rate(expected_voters)
    statutory_booths = max(1, math.ceil(registered / MACHINES_PER_REGISTERED))
    statutory_books = max(1, math.ceil(registered / POLLBOOKS_PER_REGISTERED))
    statutory_scanners = max(1, math.ceil(registered / SCANNERS_PER_REGISTERED))
    # A clean precinct is resourced with real headroom. The statutory ratio on its own is
    # a floor, not a plan: a precinct sized to the bare minimum is overwhelmed at the peak,
    # which is the point the seeded capacity scenarios make.
    bare_minimum = scenario in ("SATURATED_PEAK", "HIGH_TURNOUT_SURGE", "LONG_BALLOT")
    pollbooks = max(2, statutory_books, servers_for_rho(lam, checkin_seconds, 0.68))
    scanners = max(1, statutory_scanners, servers_for_rho(lam, scanner_seconds, 0.60))
    if bare_minimum:
        booths = statutory_booths
    else:
        booths = max(2, statutory_booths,
                     servers_for_rho(lam, booth_seconds, rng.uniform(0.52, 0.70)))

    out_of_service = 0
    if scenario == "EQUIPMENT_FAILURE":
        out_of_service = rng.randint(1, max(1, booths // 2))
        expected.append("EQUIPMENT_DOWN")

    if scenario == "UNDER_MACHINED":
        # The accessible units count toward the ratio too, so the shortfall has to clear them.
        booths = max(0, min(booths, statutory_booths - accessible - 1))
        expected.append("BELOW_MACHINE_MINIMUM")
    elif booths + accessible - out_of_service < statutory_booths:
        booths = statutory_booths - accessible + out_of_service

    # A crew has to cover the poll books as well as the door, the ballot table and the scanner.
    required_workers = max(MIN_POLL_WORKERS,
                           int(math.ceil(registered / 1000.0 * WORKERS_PER_1000_REGISTERED)))
    crew_for_books = pollbooks + WORKERS_OFF_CHECK_IN
    if scenario == "UNDERSTAFFED":
        worker_count = max(1, min(required_workers, crew_for_books) - rng.randint(1, 3))
        expected.append("BELOW_STAFFING_MINIMUM")
    else:
        worker_count = max(required_workers, crew_for_books) + rng.randint(0, 2)

    languages_required = [vra_language] if vra_language else []
    if rng.random() < 0.08:
        extra = rng.choice([x for x in LANGUAGES if x not in languages_required])
        languages_required.append(extra)
    languages_required = sorted(set(languages_required))

    needed_languages = set(languages_required)
    gap = scenario == "LANGUAGE_SUPPORT_GAP" and bool(languages_required)
    assigned = take_workers(worker_pool, jur_code, worker_count, needed_languages, gap)
    covered = {language for worker in assigned for language in worker["languages"]}
    if needed_languages - covered:
        expected.append("LANGUAGE_SUPPORT_MISSING")
    assigned = [w["worker_id"] for w in assigned]

    required_ballots = math.ceil(expected_voters * (1.0 + BALLOT_CONTINGENCY_PCT / 100.0))
    if scenario == "BALLOT_SHORTAGE_RISK":
        ordered = int(expected_voters * rng.uniform(0.72, 0.96))
        expected.append("BALLOT_SHORTAGE_RISK")
    else:
        ordered = required_ballots + int(required_ballots * rng.uniform(0.0, 0.18))

    return {
        "precinct_id": f"PCT-{index + 1001}",
        "name": f"{rng.choice(PLACE_NAMES)} {rng.choice(PLACE_KINDS).replace('_', ' ').title()}",
        "jurisdiction": jur_code,
        "district": f"DIST-{rng.randint(1, 9):02d}",
        "registered_voters": registered,
        "mail_ballot_share": mail_share,
        "early_voting_share": early_share,
        "expected_turnout_rate": turnout,
        "expected_in_person_voters": expected_voters,
        "ballot_style": style["ballot_style"],
        "check_in_model": checkin_model,
        "booth_model": booth_model,
        "scanner_model": scanner_model,
        "booths_allocated": booths,
        "accessible_booths_allocated": accessible,
        "booths_out_of_service": out_of_service,
        "poll_books_allocated": pollbooks,
        "scanners_allocated": scanners,
        "poll_workers_assigned": sorted(assigned),
        "languages_required": languages_required,
        "ballots_ordered": ordered,
        "provisional_rate": provisional_rate,
        "same_day_registration_rate": same_day_rate,
        "assistance_rate": assistance_rate,
        "wheelchair_accessible_entrance": scenario != "ACCESSIBILITY_GAP" or rng.random() < 0.6,
        "parking_spaces": rng.randint(8, 140),
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": sorted(set(expected)),
    }


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    election_date = date(anchor.year, 11, 3)

    styles = []
    for index in range(24):
        contests = rng.randint(8, 36)
        pages = 1 + contests // 14
        styles.append({"ballot_style": f"BS-{index + 101}", "contest_count": contests,
                       "page_count": pages,
                       "estimated_marking_seconds": round(booth_service_seconds(contests, pages,
                                                                                95.0, 11.0, 42.0), 2),
                       "compatible_booth_models": ["BMD-STANDARD-3", "BMD-ACCESSVOTE-5",
                                                   "BOOTH-PAPER"],
                       "compatible_scanner_models": ["SCAN-TABULATE-9", "SCAN-TABULATE-7"]})

    workers = []
    worker_pool: dict[str, list] = {j[0]: [] for j in JURISDICTIONS}
    for index in range(3600):
        jur = rng.choices(JURISDICTIONS, weights=[j[4] for j in JURISDICTIONS], k=1)[0]
        languages = []
        if rng.random() < 0.26:
            languages.append(jur[3] or rng.choice(LANGUAGES))
        if rng.random() < 0.06:
            languages.append(rng.choice(LANGUAGES))
        worker = {"worker_id": f"PW-{index + 10001}",
                  "name": f"{rng.choice(GIVEN)} {rng.choice(SURNAMES)}",
                  "home_jurisdiction": jur[0],
                  "shift": rng.choices(SHIFTS, weights=[72, 15, 13], k=1)[0],
                  "role": rng.choices(ROLES, weights=[14, 38, 18, 22, 8], k=1)[0],
                  "languages": sorted(set(languages)),
                  "years_experience": rng.randint(0, 22),
                  "max_travel_minutes": rng.choice([15, 20, 25, 30, 45])}
        workers.append(worker)
        worker_pool[jur[0]].append(worker)
    for code, pool in worker_pool.items():
        if len(pool) < 220:
            for _ in range(220 - len(pool)):
                index = len(workers)
                worker = {"worker_id": f"PW-{index + 10001}",
                          "name": f"{rng.choice(GIVEN)} {rng.choice(SURNAMES)}",
                          "home_jurisdiction": code, "shift": "FULL_DAY", "role": "CLERK",
                          "languages": [], "years_experience": rng.randint(0, 12),
                          "max_travel_minutes": 30}
                workers.append(worker)
                pool.append(worker)

    for pool in worker_pool.values():
        rng.shuffle(pool)
    available = {code: list(pool) for code, pool in worker_pool.items()}
    scenarios = scenario_list(count)
    rng.shuffle(scenarios)
    precincts = []
    for index, scenario in enumerate(scenarios):
        jur = rng.choices(JURISDICTIONS, weights=[j[4] for j in JURISDICTIONS], k=1)[0]
        if scenario == "LANGUAGE_SUPPORT_GAP":
            jur = rng.choice([j for j in JURISDICTIONS if j[3]])
        precincts.append(build_precinct(rng, index, scenario, styles, jur, available))

    # The county's spare inventory: what is left in the warehouse on election morning.
    spare_booths = int(sum(p["booths_allocated"] for p in precincts) * 0.07)
    spare_books = int(sum(p["poll_books_allocated"] for p in precincts) * 0.06)
    spare_scanners = int(sum(p["scanners_allocated"] for p in precincts) * 0.05)
    assigned_ids = {w for p in precincts for w in p["poll_workers_assigned"]}
    reserve_workers = sorted(w["worker_id"] for w in workers if w["worker_id"] not in assigned_ids)

    election = {
        "election_id": f"GEN-{election_date.year}",
        "name": f"{election_date.year} General Election",
        "election_date": election_date.isoformat(),
        "contest_type": "GENERAL",
        "poll_open_local": f"{POLL_OPEN_HOUR:02d}:00",
        "poll_close_local": f"{POLL_CLOSE_HOUR:02d}:00",
        "interval_minutes": INTERVAL_MINUTES,
        "intervals": INTERVALS,
        "arrival_profile": ARRIVAL_PROFILE,
        "wait_standard_minutes": WAIT_STANDARD_MINUTES,
        "wait_standard_source": "Presidential Commission on Election Administration (2014): no "
                                "voter should wait more than 30 minutes to vote.",
        "service_standards": {
            "booth_base_seconds": 95.0,
            "booth_seconds_per_contest": 11.0,
            "booth_seconds_per_extra_page": 42.0,
            "assistance_multiplier": 2.5,
            "provisional_extra_seconds": 240.0,
            "same_day_registration_extra_seconds": 420.0,
        },
        "statutory_minimums": {
            "registered_per_booth": MACHINES_PER_REGISTERED,
            "registered_per_poll_book": POLLBOOKS_PER_REGISTERED,
            "registered_per_scanner": SCANNERS_PER_REGISTERED,
            "minimum_poll_workers": MIN_POLL_WORKERS,
            "poll_workers_per_1000_registered": WORKERS_PER_1000_REGISTERED,
            "accessible_systems_required": ACCESSIBLE_MACHINES_REQUIRED,
            "accessible_authority": "Help America Vote Act section 301(a)(3)",
            "language_authority": "Voting Rights Act section 203",
        },
        "ballot_contingency_pct": BALLOT_CONTINGENCY_PCT,
        "notes": "Synthetic county. Every precinct, worker and voter is fictional.",
    }

    inventory = {
        "spare_booths": spare_booths,
        "spare_accessible_booths": max(6, int(spare_booths * 0.2)),
        "spare_poll_books": spare_books,
        "spare_scanners": spare_scanners,
        "reserve_workers": reserve_workers,
        "note": "What is left in the warehouse and on the standby list on election morning; an "
                "allocation may not exceed it.",
    }

    return {
        "election": election,
        "jurisdictions": [{"jurisdiction": j[0], "name": j[1], "time_zone": j[2],
                           "section_203_language": j[3]} for j in JURISDICTIONS],
        "ballot_styles": styles,
        "equipment_models": [{"model": m[0], "kind": m[1], "mean_service_seconds": m[2],
                              "service_time_cv": m[3], "failure_probability": m[4],
                              "accessible": m[5]} for m in EQUIPMENT_MODELS],
        "inventory": inventory,
        "poll_workers": workers,
        "precincts": precincts,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative counts."""
    precincts = body["precincts"]
    ids = {p["precinct_id"] for p in precincts}
    if len(ids) != len(precincts):
        raise AssertionError("duplicate precinct_id")
    styles = {s["ballot_style"] for s in body["ballot_styles"]}
    models = {m["model"] for m in body["equipment_models"]}
    workers = {w["worker_id"] for w in body["poll_workers"]}
    jurisdictions = {j["jurisdiction"] for j in body["jurisdictions"]}
    if len(workers) != len(body["poll_workers"]):
        raise AssertionError("duplicate worker_id")
    seen: set[str] = set()
    for precinct in precincts:
        pid = precinct["precinct_id"]
        if precinct["ballot_style"] not in styles:
            raise AssertionError(f"{pid}: unknown ballot style")
        if precinct["jurisdiction"] not in jurisdictions:
            raise AssertionError(f"{pid}: unknown jurisdiction")
        for key in ("check_in_model", "booth_model", "scanner_model"):
            if precinct[key] not in models:
                raise AssertionError(f"{pid}: unknown {key}")
        for worker in precinct["poll_workers_assigned"]:
            if worker not in workers:
                raise AssertionError(f"{pid}: unknown worker {worker}")
            if worker in seen:
                raise AssertionError(f"{pid}: worker {worker} is assigned twice")
            seen.add(worker)
        for key in ("registered_voters", "expected_in_person_voters", "booths_allocated",
                    "poll_books_allocated", "scanners_allocated", "ballots_ordered"):
            if precinct[key] < 0:
                raise AssertionError(f"{pid}: negative {key}")
        if precinct["booths_out_of_service"] > precinct["booths_allocated"]:
            raise AssertionError(f"{pid}: more booths out of service than allocated")
        if precinct["mail_ballot_share"] + precinct["early_voting_share"] >= 1.0:
            raise AssertionError(f"{pid}: mail and early shares leave nobody to vote in person")
    reserve = set(body["inventory"]["reserve_workers"])
    if reserve & seen:
        raise AssertionError("a reserve worker is also assigned to a precinct")
    if abs(sum(body["election"]["arrival_profile"]) - 1.0) > 0.005:
        raise AssertionError("the arrival profile does not sum to one")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "polling_places", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["precincts"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "election_date": body["election"]["election_date"],
                         "notes": "Synthetic polling places for a fictional county. Times are local "
                                  "poll hours; service times are seconds."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    precincts = payload["precincts"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for precinct in precincts:
        scenarios[precinct["synthetic_scenario"]] = scenarios.get(precinct["synthetic_scenario"], 0) + 1
        for flag in precinct["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    registered = sum(p["registered_voters"] for p in precincts)
    voters = sum(p["expected_in_person_voters"] for p in precincts)
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"registered {registered}, expected in person {voters}, "
            f"booths {sum(p['booths_allocated'] for p in precincts)}, "
            f"workers assigned {sum(len(p['poll_workers_assigned']) for p in precincts)}, "
            f"reserve {len(payload['inventory']['reserve_workers'])}"]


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
