#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``bluetooth_device_profiles.json``: 500 saved Bluetooth accessory
profiles for the profile-based Bluetooth Volume Automation Utility.

Each record models what a phone-side agent learns about a paired accessory:

* A unique MAC address. Every address uses a fictional, *locally administered*
  OUI, with bit 1 of the first octet set and bit 0 cleared (unicast), so no
  real vendor block is impersonated.
* A user-chosen device name plus the hardware manufacturer vector: vendor,
  OUI, model, firmware, Bluetooth core version, codecs, and AVRCP
  absolute-volume support.
* A hardware profile class (Car Audio, True Wireless Earbuds, Party Speakers,
  and so on) with an acoustic model: maximum output SPL and volume taper.
* Separate per-stream baselines for Media, Notifications, In-call Voice and
  System Alerts, each expressed as percent, discrete step and max steps.
* Quiet-hours and hearing-safety policy.
* Connection-history metadata: pairing time, last connection, counts, mean
  session length, RSSI, last disconnect reason, and an opaque history token.

Deterministic for a given ``--seed`` and ``--anchor``. Standard library only.

Usage
-----
    python dataset_generator.py
    python dataset_generator.py --count 500 --seed 424242 --output bluetooth_device_profiles.json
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
from datetime import datetime, timedelta, timezone
from typing import Any

DATASET_FILENAME = "bluetooth_device_profiles.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 424242
SCHEMA_VERSION = "2.0.0"

# Android-style stream step resolution (AOSP defaults: music 15, ring/notification 7,
# voice call 5 (+1 floor), system 7). iOS uses a continuous 0..1 scalar; the API
# returns both percent and step so either platform can apply it.
STREAM_MAX_STEPS: dict[str, int] = {
    "media": 15,
    "notification": 7,
    "in_call_voice": 5,
    "system_alert": 7,
}

# Fictional manufacturers. OUIs are locally administered (x2, x6, xA, xE first nibble pattern).
MANUFACTURERS: list[dict[str, Any]] = [
    {"name": "Aurelion Acoustics", "oui": "02:1A:7C", "classes": ["TRUE_WIRELESS_EARBUDS", "OVER_EAR_HEADPHONES"]},
    {"name": "Northwind Audio", "oui": "06:4F:B2", "classes": ["OVER_EAR_HEADPHONES", "PARTY_SPEAKER", "SOUNDBAR"]},
    {"name": "Velocity Motorworks", "oui": "0A:93:11", "classes": ["CAR_AUDIO"]},
    {"name": "Harborline Auto Systems", "oui": "0E:2D:58", "classes": ["CAR_AUDIO"]},
    {"name": "Pulsewave Labs", "oui": "12:C0:3E", "classes": ["TRUE_WIRELESS_EARBUDS", "PARTY_SPEAKER"]},
    {"name": "Quietpeak", "oui": "16:77:A9", "classes": ["OVER_EAR_HEADPHONES", "TRUE_WIRELESS_EARBUDS"]},
    {"name": "Boomcraft", "oui": "1A:05:E4", "classes": ["PARTY_SPEAKER", "SOUNDBAR"]},
    {"name": "Clarity Hearing Tech", "oui": "1E:B8:60", "classes": ["HEARING_AID_LE_AUDIO"]},
    {"name": "Commlink Pro", "oui": "22:3C:9D", "classes": ["MONO_CALL_HEADSET"]},
    {"name": "Stellar Mobility", "oui": "26:E1:47", "classes": ["CAR_AUDIO", "MONO_CALL_HEADSET"]},
]

# Acoustic + behavioural model per device class.
# max_spl_dba: SPL at the listener with stream at 100% and full-scale content.
# taper_exponent: amplitude ∝ (percent/100)^exponent  =>  gain_dB = 20*exp*log10(p/100).
DEVICE_CLASSES: dict[str, dict[str, Any]] = {
    "CAR_AUDIO": {
        "max_spl_dba": (98.0, 106.0), "taper_exponent": 2.0, "personal_listening": False,
        "media": (35, 65), "notification": (20, 45), "in_call_voice": (55, 85), "system_alert": (25, 50),
        "names": ["{owner}'s Car", "Family SUV", "Work Truck", "Hatchback", "Road Trip Van", "Commuter Sedan",
                  "Weekend Convertible", "Fleet Vehicle 07", "EV Crossover", "Pickup"],
        "models": ["HU-8100 Infotainment", "Drive Connect 5", "CabinSound X2", "NavLink Pro", "MyRide Hub 3"],
        "codecs": [["SBC", "AAC"], ["SBC"], ["SBC", "AAC", "LC3"]],
        "max_safe_spl_dba": (85.0, 90.0),
    },
    "TRUE_WIRELESS_EARBUDS": {
        "max_spl_dba": (96.0, 104.0), "taper_exponent": 2.5, "personal_listening": True,
        "media": (25, 55), "notification": (15, 35), "in_call_voice": (45, 75), "system_alert": (15, 35),
        "names": ["Gym Buds", "Running Earbuds", "Commute Buds", "{owner}'s Buds", "Travel Earbuds",
                  "Sleep Buds", "Spare Earbuds", "Work Buds", "Daily Buds"],
        "models": ["AirStride 2", "Pulse TWS Pro", "QuietBud S", "Aurel Mini", "FlexFit ANC"],
        "codecs": [["SBC", "AAC"], ["SBC", "AAC", "LDAC"], ["SBC", "aptX Adaptive"], ["SBC", "AAC", "LC3"]],
        "max_safe_spl_dba": (80.0, 85.0),
    },
    "OVER_EAR_HEADPHONES": {
        "max_spl_dba": (98.0, 108.0), "taper_exponent": 2.5, "personal_listening": True,
        "media": (25, 55), "notification": (15, 35), "in_call_voice": (45, 70), "system_alert": (15, 30),
        "names": ["Studio Cans", "Office Headphones", "Flight Headphones", "{owner}'s ANC", "Gaming Headset",
                  "Home Headphones", "Editing Monitors", "Library Headphones"],
        "models": ["Quietpeak 700", "Northwind Over-Ear ANC", "Aurel Studio", "Monitor M50 BT", "Cloud Max"],
        "codecs": [["SBC", "AAC", "LDAC"], ["SBC", "aptX HD"], ["SBC", "AAC"], ["SBC", "AAC", "LC3"]],
        "max_safe_spl_dba": (80.0, 85.0),
    },
    "PARTY_SPEAKER": {
        "max_spl_dba": (100.0, 112.0), "taper_exponent": 2.0, "personal_listening": False,
        "media": (40, 75), "notification": (10, 30), "in_call_voice": (50, 80), "system_alert": (10, 30),
        "names": ["Patio Speaker", "Pool Party Box", "Kitchen Speaker", "Backyard Boom", "Garage Speaker",
                  "Camping Speaker", "Shower Speaker", "{owner}'s Speaker"],
        "models": ["BoomBox XL", "Pulse Party 300", "Northwind Arena", "Fiesta Max", "Outdoor Go 2"],
        "codecs": [["SBC"], ["SBC", "AAC"], ["SBC", "LC3"]],
        "max_safe_spl_dba": (85.0, 95.0),
    },
    "SOUNDBAR": {
        "max_spl_dba": (95.0, 104.0), "taper_exponent": 2.0, "personal_listening": False,
        "media": (30, 60), "notification": (5, 25), "in_call_voice": (40, 70), "system_alert": (5, 25),
        "names": ["Living Room Soundbar", "Bedroom TV Bar", "Den Soundbar", "Basement Theater"],
        "models": ["Northwind Bar 5.1", "Boomcraft Cinema", "SlimBar 300"],
        "codecs": [["SBC", "AAC"], ["SBC"]],
        "max_safe_spl_dba": (85.0, 90.0),
    },
    "HEARING_AID_LE_AUDIO": {
        "max_spl_dba": (88.0, 96.0), "taper_exponent": 1.8, "personal_listening": True,
        "media": (30, 55), "notification": (25, 45), "in_call_voice": (55, 80), "system_alert": (25, 45),
        "names": ["Left Hearing Aid", "Right Hearing Aid", "Hearing Aids (Pair)", "{owner}'s Aids"],
        "models": ["Clarity LE 3", "Clarity Sense Mini", "EarAssist Pro"],
        "codecs": [["LC3"]],
        "max_safe_spl_dba": (80.0, 85.0),
    },
    "MONO_CALL_HEADSET": {
        "max_spl_dba": (92.0, 100.0), "taper_exponent": 2.2, "personal_listening": True,
        "media": (20, 45), "notification": (15, 35), "in_call_voice": (50, 80), "system_alert": (15, 35),
        "names": ["Call Headset", "Driving Headset", "Office Earpiece", "Field Headset"],
        "models": ["Commlink Voyager", "TalkPro Mono", "Stellar Earpiece 4"],
        "codecs": [["CVSD", "mSBC"], ["CVSD", "mSBC", "LC3-SWB"]],
        "max_safe_spl_dba": (80.0, 85.0),
    },
}

CLASS_WEIGHTS: dict[str, int] = {
    "CAR_AUDIO": 22, "TRUE_WIRELESS_EARBUDS": 30, "OVER_EAR_HEADPHONES": 18, "PARTY_SPEAKER": 13,
    "SOUNDBAR": 7, "HEARING_AID_LE_AUDIO": 4, "MONO_CALL_HEADSET": 6,
}

OWNER_FIRST_NAMES = ["Arjun", "Maya", "Liam", "Priya", "Noah", "Sofia", "Arjun", "Emma", "Diego", "Aisha",
                     "Kenji", "Olivia", "Ravi", "Chloe", "Mateo", "Zara", "Ethan", "Ananya", "Lucas", "Mei"]
DISCONNECT_REASONS = ["USER_INITIATED", "LINK_LOSS_SUPERVISION_TIMEOUT", "REMOTE_POWER_OFF",
                      "LOW_BATTERY", "IGNITION_OFF", "OUT_OF_RANGE", "AUTH_FAILURE"]
BT_VERSIONS = ["4.2", "5.0", "5.1", "5.2", "5.3", "5.4"]
TIMEZONES = ["Asia/Kolkata", "America/New_York", "America/Los_Angeles", "Europe/London", "Europe/Berlin",
             "Asia/Singapore", "Australia/Sydney", "America/Chicago"]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def make_mac(rng: random.Random, oui: str, used: set[str]) -> str:
    first_octet = int(oui.split(":")[0], 16)
    if not (first_octet & 0b10) or (first_octet & 0b01):
        raise ValueError(f"OUI {oui} must be locally administered unicast")
    for _ in range(100_000):
        nic = ":".join(f"{rng.randint(0, 255):02X}" for _ in range(3))
        mac = f"{oui}:{nic}"
        if mac not in used:
            used.add(mac)
            return mac
    raise RuntimeError("MAC space exhausted")


def gain_db(percent: float, exponent: float) -> float:
    """Digital gain relative to full scale for a stream level (taper model)."""
    if percent <= 0:
        return -96.0
    return 20.0 * exponent * math.log10(percent / 100.0)


def stream_entry(percent: int, stream: str, exponent: float, max_spl: float) -> dict[str, Any]:
    max_steps = STREAM_MAX_STEPS[stream]
    step = int(math.floor(percent / 100.0 * max_steps + 1e-9))
    g = gain_db(percent, exponent)
    return {
        "level_percent": percent,
        "step": step,
        "max_steps": max_steps,
        "gain_dbfs": round(g, 2),
        "estimated_spl_dba": round(max_spl + g, 1) if percent > 0 else 0.0,
    }


def frequency_tier(connections_30d: int) -> str:
    if connections_30d >= 20:
        return "DAILY"
    if connections_30d >= 4:
        return "WEEKLY"
    if connections_30d >= 1:
        return "OCCASIONAL"
    return "DORMANT"


def generate_profiles(count: int, seed: int, anchor: datetime) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    used_macs: set[str] = set()
    used_names_per_owner: dict[str, set[str]] = {}
    classes = list(CLASS_WEIGHTS)
    weights = [CLASS_WEIGHTS[c] for c in classes]
    owners = [f"usr_{hashlib.sha1(f'{seed}-{i}'.encode()).hexdigest()[:10]}" for i in range(140)]
    owner_names = {o: rng.choice(OWNER_FIRST_NAMES) for o in owners}
    owner_tz = {o: rng.choice(TIMEZONES) for o in owners}
    records: list[dict[str, Any]] = []

    while len(records) < count:
        device_class = rng.choices(classes, weights=weights, k=1)[0]
        spec = DEVICE_CLASSES[device_class]
        vendor = rng.choice([m for m in MANUFACTURERS if device_class in m["classes"]])
        owner = rng.choice(owners)
        name_template = rng.choice(spec["names"])
        custom_name = name_template.format(owner=owner_names[owner])
        taken = used_names_per_owner.setdefault(owner, set())
        suffix = 2
        base_name = custom_name
        while custom_name in taken:
            custom_name = f"{base_name} {suffix}"
            suffix += 1
        taken.add(custom_name)

        mac = make_mac(rng, vendor["oui"], used_macs)
        exponent = spec["taper_exponent"]
        max_spl = round(rng.uniform(*spec["max_spl_dba"]), 1)
        max_safe = round(rng.uniform(*spec["max_safe_spl_dba"]), 1)

        baselines: dict[str, Any] = {}
        for stream in ("media", "notification", "in_call_voice", "system_alert"):
            lo, hi = spec[stream]
            pct = rng.randint(lo, hi)
            # Never store a baseline that exceeds the device's safe SPL ceiling.
            while pct > 1 and max_spl + gain_db(pct, exponent) > max_safe and spec["personal_listening"]:
                pct -= 1
            baselines[stream] = stream_entry(pct, stream, exponent, max_spl)

        first_paired = anchor - timedelta(days=rng.randint(3, 1400), minutes=rng.randint(0, 1439))
        dormant = rng.random() < 0.12
        if dormant:
            last_connected = anchor - timedelta(days=rng.randint(31, 400), minutes=rng.randint(0, 1439))
            if last_connected < first_paired:
                last_connected = first_paired + timedelta(hours=rng.randint(1, 48))
            conn_30d = 0
        else:
            last_connected = anchor - timedelta(minutes=rng.randint(5, 60 * 24 * 25))
            if last_connected < first_paired:
                last_connected = first_paired + timedelta(minutes=30)
            conn_30d = {
                "CAR_AUDIO": rng.randint(8, 62), "TRUE_WIRELESS_EARBUDS": rng.randint(6, 90),
                "OVER_EAR_HEADPHONES": rng.randint(2, 40), "PARTY_SPEAKER": rng.randint(1, 12),
                "SOUNDBAR": rng.randint(2, 30), "HEARING_AID_LE_AUDIO": rng.randint(25, 70),
                "MONO_CALL_HEADSET": rng.randint(3, 45),
            }[device_class]
        days_paired = max(1, (anchor - first_paired).days)
        total_conn = max(conn_30d, int(conn_30d * days_paired / 30 * rng.uniform(0.6, 1.1)) + rng.randint(1, 20))
        avg_session = {
            "CAR_AUDIO": rng.uniform(12, 55), "TRUE_WIRELESS_EARBUDS": rng.uniform(20, 95),
            "OVER_EAR_HEADPHONES": rng.uniform(35, 180), "PARTY_SPEAKER": rng.uniform(45, 240),
            "SOUNDBAR": rng.uniform(60, 200), "HEARING_AID_LE_AUDIO": rng.uniform(240, 900),
            "MONO_CALL_HEADSET": rng.uniform(5, 40),
        }[device_class]
        quiet_enabled = device_class in ("PARTY_SPEAKER", "SOUNDBAR", "TRUE_WIRELESS_EARBUDS",
                                         "OVER_EAR_HEADPHONES") and rng.random() < 0.6
        history_seed = f"{mac}|{iso_utc(first_paired)}|{total_conn}"
        bt_version = rng.choice(BT_VERSIONS if device_class != "HEARING_AID_LE_AUDIO" else ["5.2", "5.3", "5.4"])
        codecs = rng.choice(spec["codecs"])
        weekly_minutes = round(avg_session * max(conn_30d, 0) / 4.3, 1)

        record = {
            "profile_id": f"bvp_{hashlib.sha256(mac.encode()).hexdigest()[:16]}",
            "mac_address": mac,
            "owner_user_id": owner,
            "custom_device_name": custom_name,
            "manufacturer": {
                "vendor_name": vendor["name"],
                "oui": vendor["oui"],
                "model": rng.choice(spec["models"]),
                "firmware_version": f"{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}",
                "bluetooth_core_version": bt_version,
                "codecs": codecs,
                "supports_absolute_volume": device_class not in ("MONO_CALL_HEADSET",) and rng.random() < 0.82,
                "supports_le_audio": "LC3" in codecs or "LC3-SWB" in codecs,
            },
            "device_class": device_class,
            "acoustic_model": {
                "max_output_spl_dba": max_spl,
                "taper_exponent": exponent,
                "personal_listening_device": spec["personal_listening"],
                "max_safe_spl_dba": max_safe,
            },
            "stream_baselines": baselines,
            "policy": {
                "quiet_hours": {
                    "enabled": quiet_enabled,
                    "start_local": rng.choice(["21:30", "22:00", "22:30", "23:00"]),
                    "end_local": rng.choice(["06:30", "07:00", "07:30"]),
                    "media_cap_percent": rng.choice([20, 25, 30, 35]),
                },
                "ambient_compensation_enabled": device_class in ("CAR_AUDIO", "TRUE_WIRELESS_EARBUDS",
                                                                 "MONO_CALL_HEADSET") and rng.random() < 0.8,
                "ramp_on_connect": rng.random() < 0.9,
                "user_locked": rng.random() < 0.05,
                "timezone": owner_tz[owner],
            },
            "connection_history": {
                "first_paired_at": iso_utc(first_paired),
                "last_connected_at": iso_utc(last_connected),
                "total_connections": total_conn,
                "connections_last_30d": conn_30d,
                "frequency_tier": frequency_tier(conn_30d),
                "avg_session_minutes": round(avg_session, 1),
                "est_weekly_listening_minutes": weekly_minutes,
                "avg_rssi_dbm": rng.randint(-82, -38),
                "last_disconnect_reason": rng.choice(DISCONNECT_REASONS),
                "history_token": "bth_" + hashlib.sha256(history_seed.encode()).hexdigest()[:32],
            },
            "profile_version": rng.randint(1, 14),
            "updated_at": iso_utc(max(last_connected, first_paired)),
        }
        records.append(record)

    records.sort(key=lambda r: r["mac_address"])
    return records


def validate(records: list[dict[str, Any]]) -> None:
    macs: set[str] = set()
    ids: set[str] = set()
    for r in records:
        mac = r["mac_address"]
        if mac in macs:
            raise AssertionError(f"duplicate MAC {mac}")
        octets = mac.split(":")
        if len(octets) != 6 or not all(len(o) == 2 for o in octets):
            raise AssertionError(f"malformed MAC {mac}")
        if r["profile_id"] in ids:
            raise AssertionError(f"duplicate profile_id {r['profile_id']}")
        for stream, entry in r["stream_baselines"].items():
            if not 0 <= entry["level_percent"] <= 100:
                raise AssertionError(f"{mac}: {stream} percent out of range")
            if not 0 <= entry["step"] <= entry["max_steps"]:
                raise AssertionError(f"{mac}: {stream} step out of range")
        h = r["connection_history"]
        if h["last_connected_at"] < h["first_paired_at"]:
            raise AssertionError(f"{mac}: last connection before pairing")
        macs.add(mac)
        ids.add(r["profile_id"])


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".bt-", suffix=".json", dir=directory)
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
    records = generate_profiles(count, seed, anchor)
    validate(records)
    return {
        "metadata": {
            "dataset": "bluetooth_device_profiles",
            "schema_version": SCHEMA_VERSION,
            "record_count": len(records),
            "seed": seed,
            "anchor_utc": iso_utc(anchor),
            "stream_max_steps": STREAM_MAX_STEPS,
            "notes": "All OUIs are fictional, locally administered unicast prefixes.",
        },
        "profiles": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Bluetooth device volume profiles.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor timestamp (default: now)")
    args = parser.parse_args(argv)
    anchor = (datetime.fromisoformat(args.anchor.replace("Z", "+00:00")) if args.anchor
              else datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    by_class: dict[str, int] = {}
    for p in payload["profiles"]:
        by_class[p["device_class"]] = by_class.get(p["device_class"], 0) + 1
    print(f"Wrote {len(payload['profiles'])} profiles to {args.output} (seed={args.seed})")
    for k in sorted(by_class):
        print(f"  {k:<24} {by_class[k]:>4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
