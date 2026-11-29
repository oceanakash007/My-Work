#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``bus_network.json`` for the Bus Arrival Prediction & Headway
Control service.

Sections
--------
* ``network``: the fictional agency and city (Lakeport Regional Transit,
  Lakeport), the IANA time zone (America/Chicago), the AVL snapshot time
  (the most recent weekday 08:40 local at or before the anchor), the bus
  capacity used for load percentages, and six local time-of-day bands.
* ``routes``: 20 frequent bus routes, each with two directions (patterns)
  of 36 to 46 ordered stops. A stop has latitude/longitude, distance along
  the pattern, a timepoint flag (every 5 to 7 stops plus both terminals), a
  turn-back flag on one or two mid-route timepoints, and a relative
  boarding-activity index. Every stop-to-stop segment carries historical
  running times per time band: median, 85th percentile and sample count.
* ``trips``: GTFS-like scheduled trips (trip id, route, direction, service
  date, block, scheduled departure, scheduled headway and per-stop scheduled
  arrival offsets in seconds). Some trips that should be in progress have no
  vehicle: they were cancelled or missed, which leaves a service gap.
* ``spare_vehicles``: standby buses at two garages with deadhead minutes per
  route, available for gap-bus dispatch.
* ``vehicle_states``: the primary records. Exactly one record per
  in-service vehicle-trip at the snapshot (500 by default): vehicle, trip,
  route, direction, AVL timestamp and position, last stop passed, whether the
  doors are open at that stop, passenger load %, and the trip's most recent
  stop-arrival events (up to 8 arrivals and departures). Stop-arrival events
  are embedded in the vehicle-trip state instead of being primary records so
  that the record count is exactly the number of buses in service.

Simulation
----------
Each pattern is simulated bus by bus, leader first. Running time per segment
is the true band median times a day factor, a route factor and a driver
factor, with AR(1) segment noise and occasional signal delays. Dwell time
follows boardings (Poisson, proportional to stop activity and to the time
since the previous bus left) and alightings (binomial on the load), with a
dead time and a crowding penalty, so late buses collect more riders and fall
further behind: the usual bunching mechanism. Historical medians are the true
medians plus sampling noise.

Ground truth (never read by the service)
----------------------------------------
* ``synthetic_actual_arrivals``: the held-out actual arrival times at the
  downstream stops within 45 minutes of the snapshot.
* ``synthetic_headway_s`` and ``synthetic_headway_status``: the true forward
  headway (departure-time difference with the vehicle ahead at the common
  reference stop) and its class (BUNCHED below 25 % of the scheduled headway,
  GAPPED above 175 %, NORMAL, or NO_LEADER).
* ``synthetic_incident``: LEADER_DELAY_INCIDENT on buses given a seeded
  long dwell (lift deployment, fare dispute or traffic incident of 70 to 95 %
  of a headway) that makes the bus behind it bunch, BEHIND_CANCELLED_TRIP on
  the bus behind a missing trip, and NONE otherwise.

Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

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

DATASET_FILENAME = "bus_network.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 31_2026
SCHEMA_VERSION = "1.0.0"

TIMEZONE = "America/Chicago"
CITY_CENTER = (42.1180, -89.3420)
SNAPSHOT_LOCAL = time(8, 40)
CAPACITY = 70
MAX_LOAD = 91  # crush load, 130 % of capacity
DEAD_S = 5.0
BOARD_S = 3.0
ALIGHT_S = 1.8
CROWD_FRAC = 0.85
CROWD_FACTOR = 1.25
ALIGHT_P = 0.05
SCHED_DWELL_S = 14.0
INCIDENT_RATE = 0.075
CANCEL_RATE = 0.30
HISTORY_EVENTS = 8
TRUTH_HORIZON_MIN = 45

# band, start, end, running-time multiplier, boardings per minute per unit of stop activity
BANDS = [("NIGHT", "22:00", "05:00", 0.82, 0.05), ("EARLY", "05:00", "06:30", 0.86, 0.15),
         ("AM_PEAK", "06:30", "09:00", 1.22, 0.30), ("MIDDAY", "09:00", "15:00", 1.00, 0.22),
         ("PM_PEAK", "15:00", "18:30", 1.30, 0.32), ("EVENING", "18:30", "22:00", 0.92, 0.15)]
ROUTES = [(2, "Harbor Boulevard"), (4, "Lakeshore Drive"), (6, "Mill Street"), (8, "Prairie Avenue"),
          (10, "Canal Street"), (12, "Union Avenue"), (14, "Orchard Road"), (16, "Riverside Drive"),
          (18, "Station Road"), (20, "Foundry Avenue"), (22, "College Avenue"), (24, "Granite Street"),
          (26, "Beacon Avenue"), (28, "Willow Road"), (30, "Market Street"), (32, "Pioneer Parkway"),
          (34, "Signal Hill Road"), (36, "Cedar Avenue"), (38, "Northgate Boulevard"), (40, "Ferry Street")]
HEADWAY_TARGET_MIN = [4, 5, 5, 6, 6, 6, 7, 7, 8, 8, 5, 6, 7, 8, 10, 10, 6, 7, 8, 10]
COLORS = ["#0B6E4F", "#C1292E", "#235789", "#F1D302", "#6A4C93", "#1982C4", "#8AC926", "#FF595E", "#3D405B",
          "#E07A5F", "#81B29A", "#F2CC8F", "#118AB2", "#073B4C", "#EF476F", "#06D6A0", "#9B5DE5", "#F15BB5",
          "#00BBF9", "#FEE440"]
NAMED_STREETS = ["Elm", "Oak", "Maple", "Birch", "Aspen", "Linden", "Hawthorn", "Juniper", "Sycamore", "Chestnut",
                 "Poplar", "Spruce", "Hickory", "Magnolia", "Laurel", "Alder", "Cypress", "Walnut", "Dogwood",
                 "Redbud", "Tamarack", "Buckeye", "Sumac", "Hazel", "Larch", "Mulberry", "Sassafras", "Catalpa",
                 "Ironwood", "Basswood", "Locust", "Yew", "Holly", "Rowan", "Cherry", "Plum", "Quince", "Pecan",
                 "Butternut", "Hemlock"]
GARAGES = [("GAR-N", "North Garage"), ("GAR-S", "South Garage")]


class Ctx:
    """Shared counters and lookups for one generation run."""

    def __init__(self, rng: random.Random, tz: ZoneInfo, snap: datetime, count: int) -> None:
        self.rng = rng
        self.tz = tz
        self.snap = snap
        self.trip_seq = 0
        ids = list(range(1001, 1001 + count))
        rng.shuffle(ids)
        self.vehicle_ids = ids
        self.band_cache: dict[int, tuple[str, float, float]] = {}

    def band(self, t: datetime) -> tuple[str, float, float]:
        local = t.astimezone(self.tz)
        minute = local.hour * 60 + local.minute
        hit = self.band_cache.get(minute)
        if hit is None:
            hit = band_for_minute(minute)
            self.band_cache[minute] = hit
        return hit

    def next_trip_id(self, route_num: int, direction: int) -> str:
        self.trip_seq += 1
        return f"TRP-{route_num:02d}{direction}-{self.trip_seq:05d}"

    def next_vehicle_id(self) -> str:
        return f"BUS-{self.vehicle_ids.pop()}"


def hhmm(value: str) -> int:
    h, m = value.split(":")
    return int(h) * 60 + int(m)


def band_for_minute(minute: int) -> tuple[str, float, float]:
    for name, start, end, mult, rate in BANDS:
        s, e = hhmm(start), hhmm(end)
        if (s <= minute < e) if s < e else (minute >= s or minute < e):
            return name, mult, rate
    raise AssertionError(f"no band covers minute {minute}")


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def binomial(rng: random.Random, n: int, p: float) -> int:
    return sum(1 for _ in range(n) if rng.random() < p)


def snapshot_for(anchor: datetime, tz: ZoneInfo) -> datetime:
    """Most recent weekday SNAPSHOT_LOCAL at or before the anchor (frequent weekday service)."""
    local = anchor.astimezone(tz)
    for back in range(0, 10):
        day = local.date() - timedelta(days=back)
        if day.weekday() >= 5:
            continue
        cand = datetime.combine(day, SNAPSHOT_LOCAL, tzinfo=tz)
        if cand <= local:
            return cand.astimezone(timezone.utc)
    raise AssertionError("no weekday snapshot found")


def build_routes(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clat, clon = CITY_CENTER
    routes, patterns = [], []
    for idx, (num, street) in enumerate(ROUTES):
        n = rng.randint(36, 46)
        bearing = math.radians(idx * 180.0 / len(ROUTES) + rng.uniform(-6, 6))
        speed_ms = rng.uniform(23.0, 29.0) / 3.6
        spacing = [rng.uniform(290, 520) for _ in range(n - 1)]
        total = sum(spacing)
        shift = rng.uniform(-0.25, 0.25) * total
        lateral = rng.uniform(-1.8, 1.8)
        along = [0.0]
        for s in spacing:
            along.append(along[-1] + s)
        crosses = rng.sample(NAMED_STREETS, k=min(len(NAMED_STREETS), n // 2)) + \
            [f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')} Avenue"
             for k in rng.sample(range(1, 80), k=n)]
        phys = []
        for j, a in enumerate(along):
            u = (a - total / 2 + shift) / 1000.0
            x = u * math.sin(bearing) + lateral * math.cos(bearing) + rng.uniform(-0.03, 0.03)
            y = u * math.cos(bearing) - lateral * math.sin(bearing) + rng.uniform(-0.03, 0.03)
            dist_c = math.hypot(x, y)
            act = math.exp(rng.gauss(0, 0.45)) * (1 + 0.9 * math.exp(-(dist_c / 2.0) ** 2))
            cross = crosses[j]
            if not cross.endswith("Avenue"):
                cross = f"{cross} Street"
            phys.append({"lat": round(clat + y / 111.32, 6),
                         "lon": round(clon + x / (111.32 * math.cos(math.radians(clat))), 6),
                         "dist_c": dist_c, "activity": round(min(4.5, max(0.25, act)), 2), "cross": cross})
        phys[0]["activity"] = phys[-1]["activity"] = 2.2
        congestion = []
        for j in range(n - 1):
            mid = (phys[j]["dist_c"] + phys[j + 1]["dist_c"]) / 2
            congestion.append(0.95 + 0.5 * math.exp(-(mid / 2.2) ** 2) + rng.uniform(-0.05, 0.15))
        tps = {0, n - 1}
        j = 0
        while True:
            j += rng.randint(5, 7)
            if j >= n - 3:
                break
            tps.add(j)
        mids = sorted(t for t in tps if 0.3 * n <= t <= 0.75 * n)
        turnbacks = set(rng.sample(mids, k=min(len(mids), rng.choice([1, 2])))) if mids else set()
        route_id = f"R{num}"
        route = {"route_id": route_id, "short_name": str(num), "long_name": f"{street} Frequent",
                 "color": COLORS[idx % len(COLORS)], "frequent": True, "patterns": []}
        for d in (0, 1):
            order = list(range(n)) if d == 0 else list(range(n - 1, -1, -1))
            stops, true_med, segs, cum = [], [], [], 0.0
            for seq, pj in enumerate(order):
                if seq > 0:
                    prev = order[seq - 1]
                    cum += spacing[min(prev, pj)]
                p = phys[pj]
                lat_off = 0.00012 if d == 1 else 0.0
                stops.append({"stop_sequence": seq, "stop_id": f"S{num:02d}-{d}-{seq:02d}",
                              "name": f"{street} & {p['cross']}" + (" (terminal)" if pj in (0, n - 1) else ""),
                              "lat": round(p["lat"] + lat_off, 6), "lon": p["lon"], "distance_m": round(cum, 1),
                              "timepoint": pj in tps, "turnback_allowed": pj in turnbacks,
                              "activity_index": p["activity"]})
            for seq in range(n - 1):
                a, b = order[seq], order[seq + 1]
                k = min(a, b)
                base = spacing[k] / speed_ms * congestion[k]
                med: dict[str, float] = {}
                hist_med: dict[str, float] = {}
                p85: dict[str, float] = {}
                for name, _, _, mult, _ in BANDS:
                    peak = 1.06 if (d == 0 and name == "AM_PEAK") or (d == 1 and name == "PM_PEAK") else 1.0
                    med[name] = base * mult * peak
                    hist_med[name] = round(med[name] * (1 + rng.gauss(0, 0.025)), 1)
                    p85[name] = round(hist_med[name] * rng.uniform(1.12, 1.30), 1)
                true_med.append(med)
                segs.append({"from_sequence": seq, "distance_m": round(spacing[k], 1), "median_s": hist_med,
                             "p85_s": p85, "n_obs": rng.randint(60, 420)})
            last_cross = phys[order[-1]]["cross"]
            route["patterns"].append({"direction_id": d, "headsign": f"{last_cross} via {street}",
                                      "stops": stops, "segments": segs})
            patterns.append({"route_id": route_id, "route_num": num, "direction_id": d, "stops": stops,
                             "segments": segs, "true_med": true_med, "h_target": HEADWAY_TARGET_MIN[idx],
                             "timepoints": sorted(s["stop_sequence"] for s in stops if s["timepoint"])})
        routes.append(route)
    return routes, patterns


def schedule_offsets(ctx: Ctx, pat: dict[str, Any], dep: datetime) -> list[int]:
    """Scheduled arrival offsets: historical band medians plus a dwell allowance by stop activity."""
    stops, segs = pat["stops"], pat["segments"]
    t, offs = 0.0, [0]
    for i, seg in enumerate(segs):
        t += seg["median_s"][ctx.band(dep + timedelta(seconds=t))[0]]
        offs.append(int(round(t)))
        if i + 1 < len(stops) - 1:
            t += SCHED_DWELL_S * stops[i + 1]["activity_index"]
    return offs


def simulate_vehicle(ctx: Ctx, pat: dict[str, Any], dep0: datetime, last_dep: list[datetime], factor: float,
                     incident: dict[str, Any] | None) -> tuple[list[list[Any]], list[int]]:
    rng = ctx.rng
    stops = pat["stops"]
    n = len(stops)
    gap_min = max(0.0, (dep0 - last_dep[0]).total_seconds() / 60)
    load = min(MAX_LOAD, poisson(rng, stops[0]["activity_index"] * ctx.band(dep0)[2] * min(gap_min, 30)))
    events: list[list[Any]] = [[0, dep0, dep0]]
    loads = [load]
    t, e = dep0, 0.0
    applied = incident is None
    for j in range(1, n):
        band = ctx.band(t)[0]
        e = 0.6 * e + rng.gauss(0, 0.07)
        run = pat["true_med"][j - 1][band] * factor * max(0.6, 1 + e)
        if rng.random() < 0.06:
            run += rng.uniform(15, 50)
        arr = t + timedelta(seconds=run)
        if j == n - 1:
            events.append([j, arr, arr])
            loads.append(0)
            break
        act = stops[j]["activity_index"]
        gap_min = max(0.0, (arr - last_dep[j]).total_seconds() / 60)
        board = poisson(rng, act * ctx.band(arr)[2] * min(gap_min, 30))
        alight = binomial(rng, load, min(0.5, ALIGHT_P * act))
        board = max(0, min(board, MAX_LOAD - (load - alight)))
        crowded = load >= CROWD_FRAC * CAPACITY
        dwell = 0.0 if board + alight == 0 else DEAD_S + BOARD_S * board * (CROWD_FACTOR if crowded else 1.0) \
            + ALIGHT_S * alight
        if not applied and arr >= incident["time"]:  # type: ignore[index]
            dwell += incident["delay_s"]  # type: ignore[index]
            applied = True
        dep = arr + timedelta(seconds=dwell)
        load += board - alight
        events.append([j, arr, dep])
        loads.append(load)
        t = dep
    return events, loads


def dep_at(sim: dict[str, Any], seq: int) -> datetime:
    return sim["events"][seq][2]


def truth_headways(pat: dict[str, Any], sims: list[dict[str, Any]], headway_s: int) -> None:
    """True forward headway with the same reference-stop definition the service uses."""
    tps = pat["timepoints"]

    def ahead(a: dict[str, Any], b: dict[str, Any]) -> bool:
        c = max(a["last_seq"], b["last_seq"])
        return (dep_at(a, c), a["vehicle_id"]) < (dep_at(b, c), b["vehicle_id"])

    order: list[dict[str, Any]] = []
    for s in sims:
        i = 0
        while i < len(order) and ahead(order[i], s):
            i += 1
        order.insert(i, s)
    n = len(pat["stops"])
    for i, f in enumerate(order):
        if i == 0:
            f["truth_h"], f["truth_status"] = None, "NO_LEADER"
            continue
        lead = order[i - 1]
        start = min(n - 1, f["last_seq"] if f["at_stop"] else f["last_seq"] + 1)
        ntp = next(t for t in tps if t >= start)
        ref = max(lead["last_seq"], ntp)
        h = max(0.0, (dep_at(f, ref) - dep_at(lead, ref)).total_seconds())
        ratio = h / headway_s
        f["truth_h"] = round(h, 1)
        f["truth_status"] = "BUNCHED" if ratio < 0.25 else ("GAPPED" if ratio > 1.75 else "NORMAL")


def allocate(count: int, weights: list[float]) -> list[int]:
    """Largest-remainder allocation of exactly `count` vehicles (at least one per pattern when possible)."""
    k = len(weights)
    floor_each = 1 if count >= k else 0
    rest = count - floor_each * k
    total = sum(weights)
    raw = [rest * w / total for w in weights]
    alloc = [floor_each + int(r) for r in raw]
    order = sorted(range(k), key=lambda i: -(raw[i] - int(raw[i])))
    short = count - sum(alloc)
    for i in order[:short]:
        alloc[i] += 1
    return alloc


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    tz = ZoneInfo(TIMEZONE)
    snap = snapshot_for(anchor, tz)
    ctx = Ctx(rng, tz, snap, count)
    routes, patterns = build_routes(rng)
    nominal = [schedule_offsets(ctx, p, snap - timedelta(minutes=35))[-1] for p in patterns]
    alloc = allocate(count, [nominal[i] / (p["h_target"] * 60) for i, p in enumerate(patterns)])
    day_factor = rng.uniform(1.02, 1.07)
    route_factor = {num: rng.gauss(1.0, 0.04) for num, _ in ROUTES}
    service_date = snap.astimezone(tz).date()
    trips: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    for pi, pat in enumerate(patterns):
        n_veh = alloc[pi]
        if n_veh == 0:
            continue
        cancel = 1 if (n_veh >= 4 and rng.random() < CANCEL_RATE) else 0
        m = n_veh + cancel
        T = nominal[pi]
        H = max(120, int(0.82 * T / m // 30) * 30)
        phi = rng.uniform(0.15, 0.95) * H
        cancelled_k = rng.randint(1, m - 2) if cancel and m >= 3 else None
        prev_base = snap - timedelta(seconds=phi + m * H)
        last_dep = [prev_base + timedelta(seconds=o) for o in schedule_offsets(ctx, pat, prev_base)]
        sims: list[dict[str, Any]] = []
        slot_trip: dict[int, str] = {}
        for k in range(m - 1, -1, -1):
            sched_dep = (snap - timedelta(seconds=phi + k * H)).replace(microsecond=0)
            offs = schedule_offsets(ctx, pat, sched_dep)
            trip_id = ctx.next_trip_id(pat["route_num"], pat["direction_id"])
            slot_trip[k] = trip_id
            trips.append({"trip_id": trip_id, "route_id": pat["route_id"], "direction_id": pat["direction_id"],
                          "service_date": service_date.isoformat(),
                          "block_id": f"BLK-{pat['route_num']:02d}-{rng.randint(1, 40):02d}",
                          "scheduled_departure_utc": iso_utc(sched_dep), "scheduled_headway_s": H,
                          "stop_offsets_s": offs})
            if k == cancelled_k:
                continue
            avl = snap - timedelta(seconds=rng.uniform(0, 30))
            dep0 = sched_dep + timedelta(seconds=min(240.0, max(-60.0, rng.gauss(30, 60))))
            dep0 = min(dep0, avl - timedelta(seconds=30 + rng.uniform(0, 60)))
            incident = None
            if k >= 1 and rng.random() < INCIDENT_RATE:
                incident = {"time": snap - timedelta(minutes=rng.uniform(3, 22)),
                            "delay_s": rng.uniform(0.70, 0.95) * H}
            factor = day_factor * route_factor[pat["route_num"]] * rng.gauss(1.0, 0.04)
            events, loads = simulate_vehicle(ctx, pat, dep0, last_dep, factor, incident)
            if events[-1][1] <= avl:  # finished early: keep it in service by starting it later
                delta = (avl - events[-1][1]) + timedelta(seconds=rng.uniform(60, 240))
                for ev in events:
                    ev[1] += delta
                    ev[2] += delta
            for ev in events:
                last_dep[ev[0]] = ev[2]
            known = [ev for ev in events if ev[1] <= avl]
            last = known[-1]
            at_stop = last[2] > avl
            sims.append({"vehicle_id": ctx.next_vehicle_id(), "k": k, "trip_id": trip_id, "events": events,
                         "loads": loads, "avl": avl, "last_seq": last[0], "at_stop": at_stop,
                         "incident": "LEADER_DELAY_INCIDENT" if incident else "NONE"})
        if cancelled_k is not None:
            for s in sims:
                if s["k"] == cancelled_k - 1 and s["incident"] == "NONE":
                    s["incident"] = "BEHIND_CANCELLED_TRIP"
        truth_headways(pat, sims, H)
        stops = pat["stops"]
        for s in sims:
            events, ls, avl = s["events"], s["last_seq"], s["avl"]
            known = events[:ls + 1]
            recent = []
            for ev in known[-HISTORY_EVENTS:]:
                open_doors = ev[0] == ls and s["at_stop"]
                recent.append({"stop_sequence": ev[0], "arrival_utc": iso_utc(ev[1]),
                               "departure_utc": None if open_doors else iso_utc(ev[2])})
            if s["at_stop"]:
                lat, lon = stops[ls]["lat"], stops[ls]["lon"]
                load = s["loads"][ls - 1] if ls > 0 else s["loads"][0]
            else:
                load = s["loads"][ls]
                nxt = events[ls + 1]
                span = (nxt[1] - events[ls][2]).total_seconds()
                frac = 0.0 if span <= 0 else min(0.97, max(0.0, (avl - events[ls][2]).total_seconds() / span))
                lat = round(stops[ls]["lat"] + frac * (stops[ls + 1]["lat"] - stops[ls]["lat"]), 6)
                lon = round(stops[ls]["lon"] + frac * (stops[ls + 1]["lon"] - stops[ls]["lon"]), 6)
            horizon = snap + timedelta(minutes=TRUTH_HORIZON_MIN)
            states.append({
                "vehicle_id": s["vehicle_id"], "trip_id": s["trip_id"], "route_id": pat["route_id"],
                "direction_id": pat["direction_id"], "avl_timestamp_utc": iso_utc(avl), "lat": lat, "lon": lon,
                "load_pct": round(100.0 * load / CAPACITY, 1), "last_stop_sequence": ls,
                "last_stop_id": stops[ls]["stop_id"], "at_stop": s["at_stop"], "recent_stop_events": recent,
                "synthetic_actual_arrivals": [{"stop_sequence": ev[0], "arrival_utc": iso_utc(ev[1])}
                                              for ev in events[ls + 1:] if ev[1] <= horizon],
                "synthetic_headway_s": s["truth_h"], "synthetic_headway_status": s["truth_status"],
                "synthetic_incident": s["incident"],
            })
    states.sort(key=lambda v: int(v["vehicle_id"].split("-")[1]))
    trips.sort(key=lambda t: t["trip_id"])
    spares = []
    for gi, (gid, gname) in enumerate(GARAGES):
        for s in range(5):
            spares.append({"vehicle_id": f"SPARE-{gi * 5 + s + 1:02d}", "garage_id": gid, "garage_name": gname,
                           "available": not (gi == 1 and s == 4),
                           "deadhead_minutes": {r["route_id"]: round(rng.uniform(6, 28), 1) for r in routes}})
    network = {
        "agency_name": "Lakeport Regional Transit (fictional)", "city": "Lakeport", "timezone": TIMEZONE,
        "snapshot_utc": iso_utc(snap), "vehicle_capacity": CAPACITY,
        "time_bands": [{"band": b[0], "start_local": b[1], "end_local": b[2]} for b in BANDS],
    }
    return {"network": network, "routes": routes, "trips": trips, "spare_vehicles": spares, "vehicle_states": states}


def validate(body: dict[str, Any]) -> None:
    trips = {t["trip_id"]: t for t in body["trips"]}
    pats = {(r["route_id"], p["direction_id"]): p for r in body["routes"] for p in r["patterns"]}
    seen = set()
    for t in body["trips"]:
        if len(t["stop_offsets_s"]) != len(pats[(t["route_id"], t["direction_id"])]["stops"]):
            raise AssertionError(f"{t['trip_id']}: offsets do not match the pattern")
    used_trips = set()
    for v in body["vehicle_states"]:
        if v["vehicle_id"] in seen:
            raise AssertionError(f"duplicate vehicle {v['vehicle_id']}")
        seen.add(v["vehicle_id"])
        t = trips.get(v["trip_id"])
        if t is None or (t["route_id"], t["direction_id"]) != (v["route_id"], v["direction_id"]):
            raise AssertionError(f"{v['vehicle_id']}: bad trip reference")
        if v["trip_id"] in used_trips:
            raise AssertionError(f"{v['trip_id']} assigned twice")
        used_trips.add(v["trip_id"])
        seqs = [e["stop_sequence"] for e in v["recent_stop_events"]]
        if seqs != sorted(set(seqs)) or seqs[-1] != v["last_stop_sequence"]:
            raise AssertionError(f"{v['vehicle_id']}: stop events out of order")
        if v["recent_stop_events"][-1]["arrival_utc"] > v["avl_timestamp_utc"]:
            raise AssertionError(f"{v['vehicle_id']}: event after the AVL timestamp")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    stops = sum(len(p["stops"]) for r in body["routes"] for p in r["patterns"])
    return {"metadata": {"dataset": "bus_network", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["vehicle_states"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "primary_records": "vehicle_states: one in-service vehicle-trip per record, with its "
                                            "recent stop-arrival events embedded",
                         "snapshot_utc": body["network"]["snapshot_utc"], "routes": len(body["routes"]),
                         "stops": stops, "trips": len(body["trips"]),
                         "trips_without_vehicle": len(body["trips"]) - len(body["vehicle_states"]),
                         "notes": "Fictional agency, city, streets and vehicles. Running and dwell parameters are "
                                  "illustrative."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    status: dict[str, int] = {}
    incidents: dict[str, int] = {}
    for v in payload["vehicle_states"]:
        status[v["synthetic_headway_status"]] = status.get(v["synthetic_headway_status"], 0) + 1
        incidents[v["synthetic_incident"]] = incidents.get(v["synthetic_incident"], 0) + 1
    heads = sorted({t["scheduled_headway_s"] for t in payload["trips"]})
    md = payload["metadata"]
    return [f"snapshot {md['snapshot_utc']}, {md['routes']} routes, {md['stops']} stops, {md['trips']} trips "
            f"({md['trips_without_vehicle']} without a vehicle)",
            f"scheduled headways (s): {heads[0]} to {heads[-1]}",
            f"true headway status: {dict(sorted(status.items()))}",
            f"seeded incidents: {dict(sorted(incidents.items()))}"]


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
