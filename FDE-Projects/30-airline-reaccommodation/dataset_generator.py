#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``irrops_day.json`` for the Airline Disruption Re-accommodation
service: one irregular-operations (IRROPS) day of a fictional transatlantic
carrier (code XZ) with hubs at New York JFK and Amsterdam AMS.

Sections
--------
* ``airports``: 18 airports (real IATA codes and approximate coordinates)
  with country, customs/immigration area (US, SCHENGEN, IE), EU membership,
  hub flag and illustrative minimum connecting times (MCT), domestic and
  international.
* ``flights``: the schedule for the operating day and the next day (about
  320 flights): flight id and number, origin, destination, scheduled
  departure and arrival in UTC, aircraft type, capacity per cabin (J
  business, W premium economy, Y economy) and seats sold per cabin.
* ``disruptions``: cancellations and delays with announcement time, reason
  code, the extraordinary-circumstances flag and the new departure and
  arrival times. About a third of the delay notices carry no ETA (new
  arrival null), as when only a new departure time is known.
* ``compensation_rules``: EU261 distance bands, reduction thresholds,
  Article 5 rerouting windows, Article 10 downgrade percentages, and the US
  DOT significant-change thresholds used for refund eligibility.
* ``passengers``: 500 passenger name records (PNR) with fictional lead
  passenger, party link (families booked on several PNRs), group size and
  type, primary cabin, loyalty tier, special service requests (UMNR, WCHR,
  WCHC, BLND, DPNA, PETC), connection status, fare paid and 1 to 3 segments.

Seeded scenarios
----------------
Delays into the hubs are designed around specific onward connections so the
day contains every hard case: plain misconnects, connections that fail only
the international MCT (``MISCONNECT_INTL_MCT``), connections left with
exactly the MCT (still valid), connections held because the onward flight
was delayed too, long arrival delays, cancellations on both days, and
delays whose real arrival recovered some block time while the notice
carried no ETA.

Ground truth (never read by the service): ``synthetic_needs_rebooking``,
``synthetic_scenario`` (CANCELLED_SEGMENT, MISCONNECT, MISCONNECT_INTL_MCT,
CONNECTION_HELD, CONNECTION_HELD_EXACT_MCT, CONNECTION_HELD_BOTH_DELAYED,
DELAY_ONLY, UNAFFECTED) computed from the actual arrival times
(``synthetic_actual_arrival_utc`` on each delay), and
``synthetic_eu261_band_eur`` for journeys that start in the EU.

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

DATASET_FILENAME = "irrops_day.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 30_2026
SCHEMA_VERSION = "1.0.0"
CARRIER = "XZ"
MAX_GAP_MIN = 300

# code, name, city, country, area, eu, lat, lon, hub, mct domestic, mct international (illustrative)
AIRPORTS = [
    ("JFK", "John F. Kennedy International", "New York", "US", "US", False, 40.6413, -73.7781, True, 60, 90),
    ("BOS", "Logan International", "Boston", "US", "US", False, 42.3656, -71.0096, False, 40, 60),
    ("ORD", "O'Hare International", "Chicago", "US", "US", False, 41.9742, -87.9073, False, 50, 75),
    ("ATL", "Hartsfield-Jackson Atlanta International", "Atlanta", "US", "US", False, 33.6407, -84.4277, False, 45, 70),
    ("MIA", "Miami International", "Miami", "US", "US", False, 25.7959, -80.2870, False, 50, 75),
    ("IAD", "Washington Dulles International", "Washington", "US", "US", False, 38.9531, -77.4565, False, 45, 70),
    ("DEN", "Denver International", "Denver", "US", "US", False, 39.8561, -104.6737, False, 40, 60),
    ("SFO", "San Francisco International", "San Francisco", "US", "US", False, 37.6213, -122.3790, False, 45, 70),
    ("LAX", "Los Angeles International", "Los Angeles", "US", "US", False, 33.9416, -118.4085, False, 60, 90),
    ("AMS", "Amsterdam Schiphol", "Amsterdam", "NL", "SCHENGEN", True, 52.3105, 4.7683, True, 40, 50),
    ("CDG", "Paris Charles de Gaulle", "Paris", "FR", "SCHENGEN", True, 49.0097, 2.5479, False, 60, 90),
    ("FRA", "Frankfurt am Main", "Frankfurt", "DE", "SCHENGEN", True, 50.0379, 8.5622, False, 45, 45),
    ("MAD", "Adolfo Suarez Madrid-Barajas", "Madrid", "ES", "SCHENGEN", True, 40.4983, -3.5676, False, 45, 60),
    ("FCO", "Rome Fiumicino", "Rome", "IT", "SCHENGEN", True, 41.8003, 12.2389, False, 50, 60),
    ("MUC", "Munich", "Munich", "DE", "SCHENGEN", True, 48.3537, 11.7750, False, 30, 45),
    ("DUB", "Dublin", "Dublin", "IE", "IE", True, 53.4264, -6.2499, False, 45, 60),
    ("CPH", "Copenhagen Kastrup", "Copenhagen", "DK", "SCHENGEN", True, 55.6180, 12.6508, False, 40, 60),
    ("LIS", "Lisbon Humberto Delgado", "Lisbon", "PT", "SCHENGEN", True, 38.7742, -9.1342, False, 45, 60),
]
AIRCRAFT = {"E175": {"J": 12, "Y": 64}, "A320": {"J": 12, "Y": 138}, "A321": {"J": 16, "Y": 174},
            "B789": {"J": 30, "W": 28, "Y": 232}, "A333": {"J": 36, "W": 24, "Y": 225}}
WIDEBODY = {"B789", "A333"}
DOMESTIC_SPOKES = [("BOS", "E175"), ("ORD", "A320"), ("ATL", "A320"), ("MIA", "A321"), ("IAD", "E175"),
                   ("DEN", "A321"), ("SFO", "A321"), ("LAX", "A321")]
EU_SPOKES = [("CDG", "A320"), ("FRA", "A320"), ("MAD", "A321"), ("FCO", "A321"), ("MUC", "A320"), ("DUB", "A320"),
             ("CPH", "A320"), ("LIS", "A321")]
TRANSATLANTIC = [("JFK", "AMS", [22.0, 23.75, 2.0], "B789"), ("AMS", "JFK", [9.0, 11.25, 14.5], "B789"),
                 ("JFK", "CDG", [23.0], "A333"), ("CDG", "JFK", [10.0], "A333"),
                 ("JFK", "FRA", [22.5], "B789"), ("FRA", "JFK", [11.5], "B789"),
                 ("JFK", "DUB", [23.25], "A333"), ("DUB", "JFK", [12.0], "A333"),
                 ("JFK", "MAD", [0.5], "A333"), ("MAD", "JFK", [12.5], "A333"),
                 ("BOS", "AMS", [22.75], "B789"), ("AMS", "BOS", [12.0], "B789"),
                 ("ORD", "AMS", [21.5], "B789"), ("AMS", "ORD", [13.0], "B789")]
FIRST = ["Avery", "Jordan", "Priya", "Mateo", "Hannah", "Wei", "Fatima", "Lucas", "Sofia", "Kwame", "Elena", "Noah",
         "Aisha", "Daniel", "Mei", "Omar", "Grace", "Ravi", "Chloe", "Diego", "Nora", "Samuel", "Leila", "Ethan",
         "Ingrid", "Tomas", "Yara", "Felix", "Amara", "Luca"]
LAST = ["Nguyen", "Patel", "Garcia", "Okafor", "Schmidt", "Kim", "Rossi", "Haddad", "Johnson", "Silva", "Tanaka",
        "Mensah", "Novak", "Cohen", "Martinez", "Andersson", "Chen", "Dubois", "Kowalski", "Reyes", "Van Dijk",
        "Murphy", "Jensen", "Moreau", "Ferreira"]
PNR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CANCEL_REASONS = [("WEATHER", True), ("TECHNICAL", False), ("CREW", False), ("ATC", True), ("TECHNICAL", False)]
DELAY_REASONS = [("TECHNICAL", False), ("ATC", True), ("WEATHER", True), ("CREW", False), ("ROTATION", False)]
SCENARIO_TARGETS = [("CANCELLED_SEGMENT", 112), ("MISCONNECT", 48), ("MISCONNECT_INTL_MCT", 14),
                    ("CONNECTION_HELD_EXACT_MCT", 8), ("CONNECTION_HELD_BOTH_DELAYED", 8), ("CONNECTION_HELD", 22),
                    ("DELAY_ONLY", 56)]
PARTY_SIBLINGS = 20

AP = {a[0]: {"code": a[0], "country": a[3], "area": a[4], "eu": a[5], "lat": a[6], "lon": a[7], "hub": a[8],
             "mct_dom": a[9], "mct_intl": a[10]} for a in AIRPORTS}


def gc_km(a: str, b: str) -> float:
    """Great-circle distance (haversine, mean Earth radius 6371 km)."""
    p1, p2 = math.radians(AP[a]["lat"]), math.radians(AP[b]["lat"])
    dp, dl = p2 - p1, math.radians(AP[b]["lon"] - AP[a]["lon"])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def block_minutes(a: str, b: str) -> int:
    return int(5 * round((35 + gc_km(a, b) / 800 * 60) / 5))


def mins(td: timedelta) -> int:
    return int(td.total_seconds() // 60)


def mct(f1: dict[str, Any], f2: dict[str, Any]) -> tuple[int, bool]:
    """MCT at f2's origin; (minutes, international?)."""
    hub = AP[f2["origin"]]
    if AP[f1["origin"]]["area"] == hub["area"] == AP[f2["destination"]]["area"]:
        return hub["mct_dom"], False
    return hub["mct_intl"], True


def build_flights(day0: date) -> list[dict[str, Any]]:
    routes: list[tuple[str, str, list[float], str, str]] = []
    for idx, (s, ac) in enumerate(DOMESTIC_SPOKES):
        off = idx * 6 / 60
        routes.append((s, "JFK", [h + off for h in (10.0, 13.0, 16.0, 19.0, 22.0)], ac, "DOM"))
        routes.append(("JFK", s, [h + off for h in (11.5, 14.5, 17.5, 20.5, 23.5)], ac, "DOM"))
    for idx, (s, ac) in enumerate(EU_SPOKES):
        off = idx * 5 / 60
        routes.append((s, "AMS", [h + off for h in (5.0, 8.5, 12.5, 16.5)], ac, "EU"))
        routes.append(("AMS", s, [h + off for h in (7.0, 10.5, 14.5, 18.5)], ac, "EU"))
    for o, d, hours, ac in TRANSATLANTIC:
        routes.append((o, d, hours, ac, "TATL"))
    numbers = {"TATL": 1, "DOM": 101, "EU": 401}
    slots = []
    for o, d, hours, ac, kind in routes:
        for h in hours:
            slots.append((o, d, h, ac, f"{CARRIER}{numbers[kind]}"))
            numbers[kind] += 1
    flights = []
    for day in (day0, day0 + timedelta(days=1)):
        midnight = datetime.combine(day, time(0, 0), tzinfo=timezone.utc)
        for o, d, h, ac, number in slots:
            dep = midnight + timedelta(minutes=5 * round(h * 12))
            arr = dep + timedelta(minutes=block_minutes(o, d))
            flights.append({"flight_id": f"{number}-{day.isoformat()}", "flight_number": number, "origin": o,
                            "destination": d, "dep": dep, "arr": arr, "aircraft_type": ac,
                            "capacity": dict(AIRCRAFT[ac])})
    flights.sort(key=lambda f: (f["dep"], f["flight_id"]))
    return flights


class Ops:
    """Disruption design and the resulting current/actual times."""

    def __init__(self, rng: random.Random, flights: list[dict[str, Any]], day0: date) -> None:
        self.rng = rng
        self.flights = flights
        self.by_id = {f["flight_id"]: f for f in flights}
        self.by_origin: dict[str, list[dict[str, Any]]] = {}
        for f in flights:
            self.by_origin.setdefault(f["origin"], []).append(f)
        self.day0 = day0
        self.disruptions: dict[str, dict[str, Any]] = {}
        self.locked: set[str] = set()

    def on_day(self, f: dict[str, Any], offset: int) -> bool:
        return f["dep"].date() == self.day0 + timedelta(days=offset)

    def free(self, f: dict[str, Any]) -> bool:
        return f["flight_id"] not in self.disruptions and f["flight_id"] not in self.locked

    def cancel(self, f: dict[str, Any]) -> None:
        reason, extraordinary = self.rng.choice(CANCEL_REASONS)
        self.disruptions[f["flight_id"]] = {
            "type": "CANCELLED", "reason_code": reason, "extraordinary_circumstances": extraordinary,
            "announced": f["dep"] - timedelta(minutes=5 * self.rng.randint(12, 72)),
            "new_dep": None, "new_arr": None, "actual_arr": None}

    def delay(self, f: dict[str, Any], arr_delay: int, explicit_eta: bool, reason: tuple[str, bool] | None = None) -> None:
        rng = self.rng
        code, extraordinary = reason or rng.choice(DELAY_REASONS)
        if explicit_eta:
            dep_delay = arr_delay + rng.choice([0, 0, 5, 10])
            new_dep = f["dep"] + timedelta(minutes=dep_delay)
            new_arr = f["arr"] + timedelta(minutes=arr_delay)
            actual = new_arr
        else:
            dep_delay = arr_delay
            new_dep = f["dep"] + timedelta(minutes=dep_delay)
            new_arr = None
            actual = new_dep + (f["arr"] - f["dep"]) - timedelta(minutes=5 * rng.randint(1, 5))
        self.disruptions[f["flight_id"]] = {
            "type": "DELAYED", "reason_code": code, "extraordinary_circumstances": extraordinary,
            "announced": f["dep"] - timedelta(minutes=5 * rng.randint(6, 36)),
            "new_dep": new_dep, "new_arr": new_arr, "actual_arr": actual}

    def onward(self, f: dict[str, Any], intl_only: bool = False, min_slack: int = 0) -> list[tuple[dict[str, Any], int, int]]:
        out = []
        for o in self.by_origin.get(f["destination"], []):
            if o["destination"] == f["origin"] or not self.free(o):
                continue
            gap = mins(o["dep"] - f["arr"])
            need, intl = mct(f, o)
            if need + min_slack <= gap <= MAX_GAP_MIN and (not intl_only or (intl and AP[o["origin"]]["mct_intl"] > AP[o["origin"]]["mct_dom"] + 5)):
                out.append((o, gap, need))
        return out

    def design(self, kind: str, candidates: list[dict[str, Any]]) -> bool:
        """Delay one inbound hub flight so a chosen onward connection lands in the wanted case."""
        rng = self.rng
        pool = [f for f in candidates if self.free(f)]
        rng.shuffle(pool)
        for f in pool:
            onwards = self.onward(f, intl_only=kind == "INTL_TRAP", min_slack=15 if kind == "EXACT" else 0)
            rng.shuffle(onwards)
            for o, gap, need in onwards:
                dom = AP[o["origin"]]["mct_dom"]
                if kind == "MISCONNECT":
                    delay = gap - (need - 5 * rng.randint(2, 9))
                elif kind == "EXACT":
                    delay = gap - need
                elif kind == "INTL_TRAP":
                    delay = gap - (dom + 5 * rng.randint(0, max(0, (need - dom - 5) // 5)))
                elif kind == "HELD_BOTH":
                    delay = gap - (need - 5 * rng.randint(2, 6))
                else:
                    delay = 5 * rng.randint(40, 84)
                if not 15 <= delay <= 480:
                    continue
                self.delay(f, delay, explicit_eta=True)
                if kind == "HELD_BOTH":
                    new_gap = gap - delay
                    self.delay(o, (need - new_gap) + rng.choice([0, 5, 10, 20]), explicit_eta=True,
                               reason=("HELD_FOR_CONNECTIONS", False))
                else:
                    self.locked.add(o["flight_id"])
                return True
        return False

    def build(self) -> None:
        rng = self.rng
        fl = self.flights

        def pick(cond, n: int) -> None:
            pool = [f for f in fl if cond(f) and self.free(f)]
            for f in rng.sample(pool, min(n, len(pool))):
                self.cancel(f)

        def hour(f: dict[str, Any]) -> float:
            return f["dep"].hour + f["dep"].minute / 60

        # Cancellations, day 0.
        pick(lambda f: self.on_day(f, 0) and f["destination"] == "JFK" and AP[f["origin"]]["area"] == "US"
             and 12 <= hour(f) <= 20, 2)
        pick(lambda f: self.on_day(f, 0) and f["origin"] == "JFK" and AP[f["destination"]]["area"] == "US"
             and 13 <= hour(f) <= 21, 1)
        pick(lambda f: self.on_day(f, 0) and f["origin"] == "JFK" and f["destination"] == "AMS" and hour(f) > 23, 1)
        pick(lambda f: self.on_day(f, 0) and f["destination"] == "AMS" and AP[f["origin"]]["area"] != "US"
             and hour(f) < 9.5, 2)
        pick(lambda f: self.on_day(f, 0) and f["origin"] == "AMS" and AP[f["destination"]]["area"] != "US"
             and 10 <= hour(f) <= 15, 1)
        # Cancellations, day 1 (late in the schedule, so alternatives are scarce).
        pick(lambda f: self.on_day(f, 1) and f["origin"] == "AMS" and f["destination"] == "JFK" and hour(f) > 14, 1)
        pick(lambda f: self.on_day(f, 1) and f["origin"] == "JFK" and f["destination"] == "LAX" and hour(f) >= 21, 1)
        # Designed delays into the hubs.
        jfk_eve = [f for f in fl if self.on_day(f, 0) and f["destination"] == "JFK" and AP[f["origin"]]["area"] == "US"
                   and 19 <= f["arr"].hour + f["arr"].minute / 60 <= 23.6]
        jfk_mid = [f for f in fl if self.on_day(f, 0) and f["destination"] == "JFK" and AP[f["origin"]]["area"] == "US"
                   and 13 <= f["arr"].hour <= 18]
        ams_am = [f for f in fl if self.on_day(f, 0) and f["destination"] == "AMS" and AP[f["origin"]]["area"] != "US"
                  and 6 <= f["arr"].hour <= 12]
        to_jfk = [f for f in fl if self.on_day(f, 0) and f["destination"] == "JFK" and AP[f["origin"]]["eu"]]
        to_ams = [f for f in fl if self.on_day(f, 0) and f["destination"] == "AMS" and AP[f["origin"]]["area"] == "US"]
        plan = [(jfk_eve, "INTL_TRAP"), (jfk_eve, "MISCONNECT"), (jfk_eve, "EXACT"), (jfk_eve, "HELD_BOTH"),
                (jfk_eve, "INTL_TRAP"), (ams_am, "INTL_TRAP"), (ams_am, "EXACT"), (ams_am, "MISCONNECT"),
                (ams_am, "HELD_BOTH"), (to_jfk, "LONG"), (to_ams, "MISCONNECT"), (jfk_mid, "MISCONNECT"),
                (jfk_mid, "EXACT")]
        for cands, kind in plan:
            self.design(kind, cands)
        # Background delays (some without ETA), both days.
        for offset, n in ((0, 7), (1, 3)):
            pool = [f for f in fl if self.on_day(f, offset) and self.free(f)]
            for f in rng.sample(pool, n):
                self.delay(f, 5 * rng.randint(4, 60), explicit_eta=rng.random() < 0.4)

    def cur_dep(self, f: dict[str, Any]) -> datetime:
        d = self.disruptions.get(f["flight_id"])
        return d["new_dep"] if d and d["type"] == "DELAYED" else f["dep"]

    def actual_arr(self, f: dict[str, Any]) -> datetime:
        d = self.disruptions.get(f["flight_id"])
        return d["actual_arr"] if d and d["type"] == "DELAYED" else f["arr"]


def enumerate_itineraries(ops: Ops) -> list[list[dict[str, Any]]]:
    itins: list[list[dict[str, Any]]] = [[f] for f in ops.flights]
    for f1 in ops.flights:
        if not AP[f1["destination"]]["hub"]:
            continue
        for f2 in ops.by_origin.get(f1["destination"], []):
            gap = mins(f2["dep"] - f1["arr"])
            if f2["destination"] == f1["origin"] or not mct(f1, f2)[0] <= gap <= MAX_GAP_MIN:
                continue
            itins.append([f1, f2])
            if not AP[f2["destination"]]["hub"]:
                continue
            for f3 in ops.by_origin.get(f2["destination"], []):
                gap3 = mins(f3["dep"] - f2["arr"])
                if f3["destination"] in (f1["origin"], f1["destination"]) or not mct(f2, f3)[0] <= gap3 <= MAX_GAP_MIN:
                    continue
                itins.append([f1, f2, f3])
    return itins


def classify(ops: Ops, itin: list[dict[str, Any]]) -> str:
    """Ground truth from the actual times (independent of the service's engine)."""
    dis = ops.disruptions
    if any(dis.get(f["flight_id"], {}).get("type") == "CANCELLED" for f in itin):
        return "CANCELLED_SEGMENT"
    held = []
    for a, b in zip(itin, itin[1:]):
        gap = mins(ops.cur_dep(b) - ops.actual_arr(a))
        need, intl = mct(a, b)
        if gap < need:
            return "MISCONNECT_INTL_MCT" if intl and gap >= AP[b["origin"]]["mct_dom"] else "MISCONNECT"
        if a["flight_id"] in dis:
            held.append(("EXACT" if gap == need else "BOTH" if b["flight_id"] in dis else "HELD"))
    if held:
        if "EXACT" in held:
            return "CONNECTION_HELD_EXACT_MCT"
        return "CONNECTION_HELD_BOTH_DELAYED" if "BOTH" in held else "CONNECTION_HELD"
    if any(f["flight_id"] in dis for f in itin):
        return "DELAY_ONLY"
    return "UNAFFECTED"


def eu261_band(origin: str, dest: str) -> int | None:
    if not AP[origin]["eu"]:
        return None
    d = gc_km(origin, dest)
    if d <= 1500:
        return 250
    if d <= 3500 or AP[dest]["eu"]:
        return 400
    return 600


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    day0 = anchor.date()
    flights = build_flights(day0)
    ops = Ops(rng, flights, day0)
    ops.build()
    itins = enumerate_itineraries(ops)
    pools: dict[str, dict[str, list[list[dict[str, Any]]]]] = {}
    for it in itins:
        scen = classify(ops, it)
        cause = next((f["flight_id"] for f in it if f["flight_id"] in ops.disruptions), "NONE")
        pools.setdefault(scen, {}).setdefault(cause, []).append(it)
    base_count = max(1, count - min(PARTY_SIBLINGS, count // 10))
    chosen: list[tuple[str, list[dict[str, Any]]]] = []
    for scen, target in SCENARIO_TARGETS:
        groups = pools.get(scen, {})
        if not groups:
            continue
        keys = sorted(groups)
        for _ in range(round(target * base_count / 480)):
            chosen.append((scen, rng.choice(groups[rng.choice(keys)])))
    unaffected = pools.get("UNAFFECTED", {}).get("NONE", [])
    by_len = {n: [it for it in unaffected if len(it) == n] for n in (1, 2, 3)}
    while len(chosen) < base_count:
        n = rng.choices([1, 2, 3], weights=[45, 40, 15], k=1)[0]
        chosen.append(("UNAFFECTED", rng.choice(by_len[n] or unaffected)))
    chosen = chosen[:base_count]
    used_codes: set[str] = set()

    def pnr_code() -> str:
        while True:
            code = "".join(rng.choice(PNR_ALPHABET) for _ in range(6))
            if code not in used_codes:
                used_codes.add(code)
                return code

    def fare(it: list[dict[str, Any]], cabin: str, size: int) -> str:
        dist = sum(gc_km(f["origin"], f["destination"]) for f in it)
        per = (60 + 0.11 * dist) * {"Y": 1.0, "W": 1.9, "J": 3.6}[cabin] * rng.uniform(0.75, 1.4)
        return str(dec(per * size))

    records: list[dict[str, Any]] = []
    for scen, it in chosen:
        ssr: list[str] = []
        r = rng.random()
        if r < 0.03 and len(it) <= 2:
            ssr = ["UMNR"]
        elif r < 0.07:
            ssr = ["WCHR"]
        elif r < 0.085:
            ssr = ["WCHC"]
        elif r < 0.095:
            ssr = ["BLND"]
        elif r < 0.105:
            ssr = ["DPNA"]
        elif r < 0.125:
            ssr = ["PETC"]
        umnr = "UMNR" in ssr
        if umnr:
            gtype, size = "INDIVIDUAL", 1
        else:
            g = rng.random()
            gtype, size = (("INDIVIDUAL", 1) if g < 0.65 else ("FAMILY", rng.randint(2, 5)) if g < 0.95
                           else ("GROUP", rng.randint(6, 9)))
        tier = "NONE" if umnr else rng.choices(["NONE", "SILVER", "GOLD", "PLATINUM"], weights=[60, 18, 14, 8], k=1)[0]
        wide = any(f["aircraft_type"] in WIDEBODY for f in it)
        c = rng.random()
        cabin = "J" if c < 0.11 and size <= 3 else "W" if c < 0.20 and wide and size <= 4 else "Y"
        records.append({
            "pnr": pnr_code(), "lead_passenger": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "party_id": None,
            "group_size": size, "group_type": gtype, "cabin": cabin, "loyalty_tier": tier, "ssr": ssr,
            "connection_status": "CONNECTING" if len(it) > 1 else "NONSTOP", "fare_paid": fare(it, cabin, size),
            "fare_currency": "EUR" if AP[it[0]["origin"]]["eu"] else "USD", "_itin": it,
            "synthetic_needs_rebooking": scen.startswith(("CANCELLED", "MISCONNECT")), "synthetic_scenario": scen,
            "synthetic_eu261_band_eur": eu261_band(it[0]["origin"], it[-1]["destination"])})
    families = [r for r in records if r["group_type"] == "FAMILY"]
    for i, base in enumerate(rng.sample(families, min(count - len(records), len(families)))):
        party = f"PTY-{i + 1:04d}"
        base["party_id"] = party
        size = rng.randint(1, 3)
        sib = dict(base, pnr=pnr_code(), lead_passenger=f"{rng.choice(FIRST)} {base['lead_passenger'].split(' ', 1)[1]}",
                   group_size=size, ssr=[], loyalty_tier=rng.choice(["NONE", "NONE", "SILVER", base["loyalty_tier"]]),
                   fare_paid=fare(base["_itin"], base["cabin"], size))
        records.append(sib)
    # Per-segment cabins, keeping dataset passengers within each cabin's capacity.
    load: dict[tuple[str, str], int] = {}
    for r in records:
        for cabin in [r["cabin"], "W", "Y"] if r["cabin"] != "Y" else ["Y"]:
            segs = []
            ok = True
            for f in r["_itin"]:
                seg_cabin = cabin if cabin in f["capacity"] else "Y"
                if load.get((f["flight_id"], seg_cabin), 0) + r["group_size"] > f["capacity"][seg_cabin] * 0.7:
                    ok = False
                segs.append(seg_cabin)
            if ok or cabin == "Y":
                r["cabin"] = cabin if any(s == cabin for s in segs) else "Y"
                break
        r["segments"] = [{"flight_id": f["flight_id"], "origin": f["origin"], "destination": f["destination"],
                          "cabin": s} for f, s in zip(r["_itin"], segs)]
        for f, s in zip(r["_itin"], segs):
            load[(f["flight_id"], s)] = load.get((f["flight_id"], s), 0) + r["group_size"]
    out_flights = []
    for f in flights:
        sold = {}
        for cabin, cap in f["capacity"].items():
            lf = {"J": rng.uniform(0.6, 1.0), "W": rng.uniform(0.7, 1.0), "Y": rng.uniform(0.86, 1.0)}[cabin]
            sold[cabin] = min(cap, max(load.get((f["flight_id"], cabin), 0), round(cap * lf)))
        out_flights.append({"flight_id": f["flight_id"], "flight_number": f["flight_number"], "origin": f["origin"],
                            "destination": f["destination"], "scheduled_departure_utc": iso_utc(f["dep"]),
                            "scheduled_arrival_utc": iso_utc(f["arr"]), "aircraft_type": f["aircraft_type"],
                            "capacity": f["capacity"], "seats_sold": sold})
    disruptions = []
    for fid, d in sorted(ops.disruptions.items(), key=lambda kv: (ops.by_id[kv[0]]["dep"], kv[0])):
        disruptions.append({
            "disruption_id": f"DSR-{len(disruptions) + 1:04d}", "flight_id": fid, "type": d["type"],
            "reason_code": d["reason_code"], "extraordinary_circumstances": d["extraordinary_circumstances"],
            "announced_utc": iso_utc(d["announced"]),
            "new_departure_utc": iso_utc(d["new_dep"]) if d["new_dep"] else None,
            "new_arrival_utc": iso_utc(d["new_arr"]) if d["new_arr"] else None,
            "synthetic_actual_arrival_utc": iso_utc(d["actual_arr"]) if d["actual_arr"] else None})
    records.sort(key=lambda r: (r["_itin"][0]["dep"], r["pnr"]))
    for r in records:
        del r["_itin"]
    airports = [{"code": a[0], "name": a[1], "city": a[2], "country": a[3], "area": a[4], "eu": a[5],
                 "lat": a[6], "lon": a[7], "hub": a[8], "mct_domestic_minutes": a[9],
                 "mct_international_minutes": a[10]} for a in AIRPORTS]
    rules = {
        "eu261": {
            "scope": "JOURNEY_ORIGIN_IN_EU",
            "operating_carrier_is_eu": False,
            "bands": [{"max_km": 1500, "amount_eur": "250.00", "reduction_threshold_minutes": 120,
                       "downgrade_reimbursement_pct": 30},
                      {"max_km": 3500, "amount_eur": "400.00", "reduction_threshold_minutes": 180,
                       "downgrade_reimbursement_pct": 50},
                      {"max_km": None, "amount_eur": "600.00", "reduction_threshold_minutes": 240,
                       "downgrade_reimbursement_pct": 75}],
            "intra_eu_over_1500_km": {"amount_eur": "400.00", "reduction_threshold_minutes": 180,
                                      "downgrade_reimbursement_pct": 50},
            "delay_threshold_minutes": 180,
            "reduction_pct": 50,
            "cancellation_full_exemption_notice_days": 14,
            "reroute_windows": [{"min_notice_days": 7, "max_earlier_departure_minutes": 120,
                                 "max_later_arrival_minutes": 240},
                                {"min_notice_days": 0, "max_earlier_departure_minutes": 60,
                                 "max_later_arrival_minutes": 120}],
        },
        "us_dot": {"domestic_change_hours": 3.0, "international_change_hours": 6.0,
                   "cancellation_triggers_refund": True, "unprotected_triggers_refund": True,
                   "downgrade_is_significant": True, "additional_connection_is_significant": True},
    }
    return {"airports": airports, "flights": out_flights, "disruptions": disruptions, "compensation_rules": rules,
            "passengers": records}


def validate(body: dict[str, Any]) -> None:
    flights = {f["flight_id"]: f for f in body["flights"]}
    if len(flights) != len(body["flights"]):
        raise AssertionError("duplicate flight id")
    for f in body["flights"]:
        for cabin, sold in f["seats_sold"].items():
            if not 0 <= sold <= f["capacity"][cabin]:
                raise AssertionError(f"{f['flight_id']}: seats sold out of range")
    seen = set()
    for d in body["disruptions"]:
        if d["flight_id"] not in flights or d["flight_id"] in seen:
            raise AssertionError(f"{d['disruption_id']}: unknown or repeated flight")
        seen.add(d["flight_id"])
    codes = set()
    for r in body["passengers"]:
        if r["pnr"] in codes:
            raise AssertionError(f"duplicate PNR {r['pnr']}")
        codes.add(r["pnr"])
        for a, b in zip(r["segments"], r["segments"][1:]):
            if a["destination"] != b["origin"]:
                raise AssertionError(f"{r['pnr']}: segments are not contiguous")
        for s in r["segments"]:
            f = flights[s["flight_id"]]
            if (f["origin"], f["destination"]) != (s["origin"], s["destination"]) or s["cabin"] not in f["capacity"]:
                raise AssertionError(f"{r['pnr']}: segment does not match flight {s['flight_id']}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "irrops_day", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["passengers"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "operating_day": anchor.date().isoformat(), "carrier": CARRIER,
                         "flight_count": len(body["flights"]), "disruption_count": len(body["disruptions"]),
                         "passenger_count": sum(r["group_size"] for r in body["passengers"]),
                         "notes": "Fictional carrier, flights, people and bookings. Airport codes and coordinates are "
                                  "real; MCT values and load factors are illustrative."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for r in payload["passengers"]:
        sc[r["synthetic_scenario"]] = sc.get(r["synthetic_scenario"], 0) + 1
    kinds: dict[str, int] = {}
    for d in payload["disruptions"]:
        kinds[d["type"]] = kinds.get(d["type"], 0) + 1
    need = sum(1 for r in payload["passengers"] if r["synthetic_needs_rebooking"])
    return [f"flights: {payload['metadata']['flight_count']}, disruptions: {dict(sorted(kinds.items()))}",
            f"passengers: {payload['metadata']['passenger_count']} in {len(payload['passengers'])} PNRs, "
            f"{need} PNRs need rebooking", f"scenarios: {dict(sorted(sc.items()))}"]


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
