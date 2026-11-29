#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``corporate_resource_bookings.json`` for the Geofenced Workplace
Reservation & Automatic Release service.

Sections
--------
* ``buildings``: campus buildings with time zone, Wi-Fi salt and iBeacon UUID.
* ``resources``: bookable rooms, desks and equipment. Each carries capacity,
  capabilities and its geofence verifiers: an NFC tag UID, a salted SSID hash
  with allowed BSSID hashes, and an iBeacon UUID/major/minor/TX power.
* ``bookings``: 500 reservations. Each holds the booking ID, resource
  descriptor, employee identification marker (pseudonymous), reservation slot,
  required verification method (NFC | WIFI_SSID_HASH | BLE_BEACON), dynamic
  occupancy (capacity versus expected attendees), check-in window markers
  (opens/expires) and calendar-system linkage.

Bookings never overlap on the same resource. Slots are laid out in local
business hours from one day before the anchor to two days after it, so at any
moment some buildings are mid-day and the live check-in flow can be exercised.
Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
import uuid
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

DATASET_FILENAME = "corporate_resource_bookings.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 5_5_2026
SCHEMA_VERSION = "1.3.0"
CHECKIN_OPENS_BEFORE_MIN = 10
DEFAULT_RELEASE_MIN = 5

BUILDINGS = [
    {"building_id": "BLR-HQ", "name": "Bengaluru Tech Park HQ", "timezone": "Asia/Kolkata", "floors": 6,
     "ssid": "CORP-SECURE-BLR"},
    {"building_id": "LON-STP", "name": "London St Pancras Office", "timezone": "Europe/London", "floors": 4,
     "ssid": "CORP-SECURE-LON"},
    {"building_id": "NYC-HY", "name": "New York Hudson Yards", "timezone": "America/New_York", "floors": 5,
     "ssid": "CORP-SECURE-NYC"},
    {"building_id": "SFO-MB", "name": "San Francisco Mission Bay", "timezone": "America/Los_Angeles", "floors": 3,
     "ssid": "CORP-SECURE-SFO"},
]

RESOURCE_TYPES: dict[str, dict[str, Any]] = {
    "BOARDROOM": {"cap": (14, 24), "caps": ["VIDEO_CONF", "DISPLAY_4K", "WHITEBOARD", "SPEAKERPHONE",
                                            "WHEELCHAIR_ACCESSIBLE", "CATERING_READY"],
                  "per_floor": 1, "dur": [60, 90, 120], "verify": ["NFC", "BLE_BEACON"], "ble_range_m": 10.0},
    "MEETING_ROOM": {"cap": (4, 12), "caps": ["VIDEO_CONF", "DISPLAY_4K", "WHITEBOARD", "SPEAKERPHONE",
                                              "WHEELCHAIR_ACCESSIBLE"],
                     "per_floor": 4, "dur": [30, 30, 45, 60, 60, 90], "verify": ["NFC", "BLE_BEACON", "WIFI_SSID_HASH"],
                     "ble_range_m": 8.0},
    "FOCUS_POD": {"cap": (1, 2), "caps": ["VIDEO_CONF", "PHONE_BOOTH", "DISPLAY_4K"],
                  "per_floor": 3, "dur": [30, 60, 90], "verify": ["NFC", "BLE_BEACON"], "ble_range_m": 3.0},
    "HOT_DESK": {"cap": (1, 1), "caps": ["DUAL_MONITOR", "STANDING_DESK", "DOCKING_STATION"],
                 "per_floor": 6, "dur": [120, 240, 480], "verify": ["NFC", "WIFI_SSID_HASH", "BLE_BEACON"],
                 "ble_range_m": 3.0},
    "EQUIPMENT": {"cap": (1, 1), "caps": ["PORTABLE", "VR_HEADSET", "CAMERA_KIT", "PROJECTOR"],
                  "per_floor": 1, "dur": [60, 120, 240], "verify": ["NFC"], "ble_range_m": 2.0},
}
EQUIPMENT_NAMES = ["4K Projector Kit", "VR Headset Cart", "Podcast Camera Kit", "Mobile Video-Conf Cart"]
ROOM_NAMES = ["Everest", "Kilimanjaro", "Denali", "Aconcagua", "Elbrus", "Vinson", "Kosciuszko", "Matterhorn",
              "Fuji", "Olympus", "Rainier", "Shasta", "Logan", "Blanc", "Etna", "Kailash", "Annapurna", "Lhotse"]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def nfc_uid(rng: random.Random) -> str:
    """7-byte NTAG21x-style UID, NXP manufacturer byte 0x04."""
    return ":".join(["04"] + [f"{rng.randint(0, 255):02X}" for _ in range(6)])


def build_catalog(rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buildings, resources = [], []
    for b in BUILDINGS:
        salt = sha(f"salt|{b['building_id']}")[:16]
        beacon_uuid = str(uuid.UUID(int=rng.getrandbits(128), version=4)).upper()
        buildings.append({"building_id": b["building_id"], "name": b["name"], "timezone": b["timezone"],
                          "floors": b["floors"], "wifi_salt": salt,
                          "wifi_ssid_hash": sha(f"{salt}|{b['ssid']}"), "ibeacon_uuid": beacon_uuid,
                          "business_hours": {"open": "08:00", "close": "19:00"}})
        name_pool = list(ROOM_NAMES)
        rng.shuffle(name_pool)
        minor = 0
        for floor in range(1, b["floors"] + 1):
            floor_bssids = [sha(f"{salt}|bssid|{floor}|{i}") for i in range(rng.randint(3, 6))]
            for rtype, spec in RESOURCE_TYPES.items():
                for n in range(spec["per_floor"]):
                    minor += 1
                    if rtype in ("BOARDROOM", "MEETING_ROOM"):
                        name = f"{name_pool[(floor * 7 + n) % len(name_pool)]} {floor}{n + 1:02d}"
                    elif rtype == "FOCUS_POD":
                        name = f"Focus Pod {floor}.{n + 1}"
                    elif rtype == "HOT_DESK":
                        name = f"Desk {floor}-{chr(65 + n)}{rng.randint(1, 40):02d}"
                    else:
                        name = f"{rng.choice(EQUIPMENT_NAMES)} #{floor}{n + 1}"
                    caps_pool = spec["caps"]
                    k = rng.randint(max(1, len(caps_pool) // 2), len(caps_pool))
                    capabilities = sorted(rng.sample(caps_pool, k))
                    resources.append({
                        "resource_id": f"{b['building_id']}-F{floor:02d}-{rtype[:3]}-{n + 1:02d}",
                        "name": name,
                        "resource_type": rtype,
                        "building_id": b["building_id"],
                        "floor": floor,
                        "zone": rng.choice(["NORTH", "SOUTH", "EAST", "WEST", "CORE"]),
                        "capacity": rng.randint(*spec["cap"]),
                        "capabilities": capabilities,
                        "in_service": rng.random() > 0.03,
                        "auto_release_minutes": DEFAULT_RELEASE_MIN,
                        "allowed_verification_methods": spec["verify"],
                        "verifiers": {
                            "nfc_tag_uid": nfc_uid(rng),
                            "wifi": {"ssid_hash": buildings[-1]["wifi_ssid_hash"],
                                     "allowed_bssid_hashes": floor_bssids,
                                     "min_rssi_dbm": -72 if rtype != "HOT_DESK" else -67},
                            "ble": {"uuid": beacon_uuid, "major": floor, "minor": minor,
                                    "tx_power_dbm_at_1m": rng.choice([-59, -60, -62]),
                                    "max_distance_m": spec["ble_range_m"]},
                        },
                    })
    return buildings, resources


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    buildings, resources = build_catalog(rng)
    bmap = {b["building_id"]: b for b in buildings}
    bookable = [r for r in resources if r["in_service"]]
    employees = [f"EMP-{sha(f'{seed}|emp|{i}')[:8].upper()}" for i in range(260)]
    bookings: list[dict[str, Any]] = []
    cursor: dict[str, datetime] = {}

    attempts = 0
    while len(bookings) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError("could not place enough non-overlapping bookings; reduce --count")
        res = rng.choice(bookable)
        spec = RESOURCE_TYPES[res["resource_type"]]
        tz = ZoneInfo(bmap[res["building_id"]]["timezone"])
        local_anchor = anchor.astimezone(tz)
        day_offset = rng.choice([-1, 0, 0, 0, 1, 2])
        day = (local_anchor + timedelta(days=day_offset)).date()
        duration = rng.choice(spec["dur"])
        start_local = datetime.combine(day, time(8, 0), tzinfo=tz) + timedelta(minutes=15 * rng.randint(0, 40))
        start = start_local.astimezone(timezone.utc)
        prev_end = cursor.get(f"{res['resource_id']}|{day.isoformat()}")
        if prev_end is not None and start < prev_end:
            start = prev_end + timedelta(minutes=rng.choice([0, 15, 30]))
        end = start + timedelta(minutes=duration)
        close_local = datetime.combine(day, time(19, 0), tzinfo=tz).astimezone(timezone.utc)
        if end > close_local:
            continue
        # global overlap guard for this resource (across days)
        overlap = any(bk["resource_id"] == res["resource_id"] and
                      not (end <= datetime.fromisoformat(bk["slot"]["start_utc"].replace("Z", "+00:00")) or
                           start >= datetime.fromisoformat(bk["slot"]["end_utc"].replace("Z", "+00:00")))
                      for bk in bookings)
        if overlap:
            continue
        cursor[f"{res['resource_id']}|{day.isoformat()}"] = end

        method = rng.choice(res["allowed_verification_methods"])
        opens = start - timedelta(minutes=CHECKIN_OPENS_BEFORE_MIN)
        expires = start + timedelta(minutes=res["auto_release_minutes"])
        cap = res["capacity"]
        expected = 1 if cap == 1 else rng.randint(max(1, cap // 3), cap)

        # Status consistent with the anchor time.
        if expires < anchor:
            roll = rng.random()
            if roll < 0.68:
                status, checked_in = ("COMPLETED" if end < anchor else "CHECKED_IN"), \
                    start + timedelta(minutes=rng.randint(-8, 4))
            elif roll < 0.88:
                status, checked_in = "AUTO_RELEASED", None
            else:
                status, checked_in = "CANCELLED", None
        else:
            status = "CONFIRMED" if rng.random() > 0.06 else "CANCELLED"
            checked_in = None
            if status == "CONFIRMED" and opens <= anchor and rng.random() < 0.35:
                status, checked_in = "CHECKED_IN", max(opens, anchor - timedelta(minutes=rng.randint(0, 9)))

        organizer = rng.choice(employees)
        provider = rng.choice(["MICROSOFT_GRAPH", "GOOGLE_CALENDAR"])
        booking_id = f"BKG-{len(bookings) + 1:05d}"
        bookings.append({
            "booking_id": booking_id,
            "resource_id": res["resource_id"],
            "resource_descriptor": {"name": res["name"], "type": res["resource_type"],
                                    "building_id": res["building_id"], "floor": res["floor"]},
            "employee_marker": organizer,
            "delegate_markers": rng.sample([e for e in employees if e != organizer], k=rng.choice([0, 0, 1, 2])),
            "slot": {"start_utc": iso_utc(start), "end_utc": iso_utc(end),
                     "timezone": bmap[res["building_id"]]["timezone"],
                     "start_local": start.astimezone(tz).replace(microsecond=0).isoformat(),
                     "duration_minutes": duration},
            "verification_method": method,
            "occupancy": {"capacity": cap, "expected_attendees": expected,
                          "utilisation_ratio": round(expected / cap, 3)},
            "checkin_window": {"opens_at": iso_utc(opens), "expires_at": iso_utc(expires),
                               "auto_release_minutes": res["auto_release_minutes"]},
            "status": status,
            "checked_in_at": iso_utc(checked_in) if checked_in else None,
            "calendar": {"provider": provider,
                         "event_id": ("AAMk" if provider == "MICROSOFT_GRAPH" else "g_") + sha(booking_id)[:24],
                         "ical_uid": f"{sha(booking_id + 'ical')[:32]}@calendar.corp.example",
                         "etag": f"W/\"{rng.randint(10**8, 10**9 - 1)}\""},
            "created_at": iso_utc(start - timedelta(days=rng.randint(0, 14), minutes=rng.randint(30, 600))),
        })
    bookings.sort(key=lambda b: (b["slot"]["start_utc"], b["resource_id"]))
    for i, b in enumerate(bookings, start=1):
        b["booking_id"] = f"BKG-{i:05d}"
    return {"buildings": buildings, "resources": resources, "bookings": bookings}


def validate(payload: dict[str, Any]) -> None:
    rids = {r["resource_id"] for r in payload["resources"]}
    ids = set()
    per_res: dict[str, list[tuple[str, str]]] = {}
    for b in payload["bookings"]:
        if b["booking_id"] in ids:
            raise AssertionError("duplicate booking id")
        ids.add(b["booking_id"])
        if b["resource_id"] not in rids:
            raise AssertionError("unknown resource")
        if b["slot"]["end_utc"] <= b["slot"]["start_utc"]:
            raise AssertionError("slot end before start")
        per_res.setdefault(b["resource_id"], []).append((b["slot"]["start_utc"], b["slot"]["end_utc"]))
    for rid, slots in per_res.items():
        slots.sort()
        for (s1, e1), (s2, _) in zip(slots, slots[1:]):
            if s2 < e1:
                raise AssertionError(f"overlap on {rid}")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".bookings-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "corporate_resource_bookings", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["bookings"]), "resource_count": len(body["resources"]),
                         "seed": seed, "anchor_utc": iso_utc(anchor),
                         "checkin_opens_before_minutes": CHECKIN_OPENS_BEFORE_MIN,
                         "default_auto_release_minutes": DEFAULT_RELEASE_MIN},
            **body}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate corporate resource bookings.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor (default: now)")
    args = parser.parse_args(argv)
    anchor = (datetime.fromisoformat(args.anchor.replace("Z", "+00:00")) if args.anchor
              else datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    by_status: dict[str, int] = {}
    for b in payload["bookings"]:
        by_status[b["status"]] = by_status.get(b["status"], 0) + 1
    print(f"Wrote {len(payload['bookings'])} bookings across {len(payload['resources'])} resources to {args.output}")
    print("  status mix:", dict(sorted(by_status.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
