#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``enterprise_asset_ledger.json`` for the Physical Asset Tracking Core.

The file holds four sections:

* ``assets``: 500 tracked assets (the ledger proper);
* ``workers``: the credential registry of hashed worker identities with roles
  and asset-class certifications;
* ``job_sites``: active job sites with geofences;
* ``depots``: storage depots with geofences.

Each asset tracks:
    barcode/QR UUID string (plus an encoded QR payload with a CRC-16 check),
    asset model label, asset class (SURVEYING_GEAR, CINEMA_CAMERAS,
    HIGH_END_WORKSTATIONS, DRONES_UAS, TEST_MEASUREMENT), timestamped worker
    identity hash of the custodian and of the last scanner, precise decimal
    GPS coordinates (6 dp, about 0.11 m), active job site, status code
    (IN_USE | IN_TRANSIT | STORAGE), and last maintenance check date.

Worker identities are SHA-256 hashes of (salt, employee number); no
plaintext personal data is stored. Deterministic for a given seed and anchor.
Standard library only.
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
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

DATASET_FILENAME = "enterprise_asset_ledger.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 55_2026
SCHEMA_VERSION = "2.2.0"
IDENTITY_SALT = "asset-core-demo-salt-v1"

REGIONS: list[dict[str, Any]] = [
    {"code": "DEN", "city": "Denver, CO", "lat": 39.7392, "lon": -104.9903},
    {"code": "AUS", "city": "Austin, TX", "lat": 30.2672, "lon": -97.7431},
    {"code": "BLR", "city": "Bengaluru, KA", "lat": 12.9716, "lon": 77.5946},
    {"code": "LON", "city": "London, UK", "lat": 51.5072, "lon": -0.1276},
    {"code": "SYD", "city": "Sydney, NSW", "lat": -33.8688, "lon": 151.2093},
    {"code": "VAN", "city": "Vancouver, BC", "lat": 49.2827, "lon": -123.1207},
]

SITE_TYPES = ["Highway interchange survey", "Mixed-use tower build", "Feature film unit", "Commercial shoot",
              "Data-center fit-out", "Rail corridor survey", "Solar farm commissioning", "Bridge inspection",
              "Documentary location", "Post-production suite"]

ASSET_CLASSES: dict[str, dict[str, Any]] = {
    "SURVEYING_GEAR": {
        "models": ["Robotic Total Station RTS-9 1\"", "GNSS Rover GR-5 RTK", "Digital Level DL-200",
                   "3D Laser Scanner LS-360", "Machine Control Base MCB-2"],
        "value": (8_000, 95_000), "maint_interval": [180, 365], "cert": "CERT_SURVEY",
    },
    "CINEMA_CAMERAS": {
        "models": ["CineBody 8K S35", "CineBody 6K FF", "Studio Cam 4.6K LF", "Prime Lens Kit 7-pc",
                   "Wireless Video TX/RX Kit"],
        "value": (12_000, 140_000), "maint_interval": [90, 180], "cert": "CERT_CAMERA",
    },
    "HIGH_END_WORKSTATIONS": {
        "models": ["Render Node RX-64 (2x GPU)", "Mobile Workstation MW-17 RTX", "Colour Grading Station CG-4",
                   "VFX Tower VT-128", "Rugged Field Laptop RF-14"],
        "value": (4_500, 38_000), "maint_interval": [180, 365], "cert": None,
    },
    "DRONES_UAS": {
        "models": ["Survey Quadcopter SQ-4 RTK", "Cinema Heavy-Lift HL-8", "Mapping Fixed-Wing FW-2"],
        "value": (6_000, 60_000), "maint_interval": [60, 120], "cert": "CERT_UAS_PILOT",
    },
    "TEST_MEASUREMENT": {
        "models": ["Spectrum Analyzer SA-26G", "Power Quality Logger PQ-3", "Fiber OTDR Kit OT-1550"],
        "value": (3_500, 52_000), "maint_interval": [365], "cert": None,
    },
}
CLASS_WEIGHTS = {"SURVEYING_GEAR": 28, "CINEMA_CAMERAS": 24, "HIGH_END_WORKSTATIONS": 26, "DRONES_UAS": 10,
                 "TEST_MEASUREMENT": 12}
ROLES = ["FIELD_TECH", "FIELD_TECH", "FIELD_TECH", "CREW_LEAD", "STOREKEEPER", "SUPERVISOR"]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def qr_payload(tracking_id: str) -> str:
    return f"urn:asset:{tracking_id}#{crc16_ccitt(tracking_id.encode()):04X}"


def offset_point(rng: random.Random, lat: float, lon: float, max_km: float, min_km: float = 0.0) -> tuple[float, float]:
    """Random point between min_km and max_km from (lat, lon), uniform in area."""
    r = math.sqrt(rng.uniform((min_km / max_km) ** 2 if max_km else 0, 1)) * max_km
    theta = rng.uniform(0, 2 * math.pi)
    dlat = (r / 111.32) * math.cos(theta)
    dlon = (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(theta)
    return round(lat + dlat, 6), round(lon + dlon, 6)


def worker_hash(employee_no: str) -> str:
    return hashlib.sha256(f"{IDENTITY_SALT}|{employee_no}".encode()).hexdigest()


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    uuid_rng = random.Random(seed ^ 0x5EED)

    depots, sites, workers = [], [], []
    for reg in REGIONS:
        for n in range(2):
            lat, lon = offset_point(rng, reg["lat"], reg["lon"], 12.0, 2.0)
            depots.append({"depot_id": f"DEP-{reg['code']}-{n + 1}", "name": f"{reg['city']} Equipment Depot {n + 1}",
                           "region": reg["code"], "lat": lat, "lon": lon, "geofence_radius_m": rng.choice([150, 200, 250])})
        for n in range(5):
            lat, lon = offset_point(rng, reg["lat"], reg["lon"], 45.0, 3.0)
            sites.append({"site_id": f"SITE-{reg['code']}-{n + 1:02d}",
                          "name": f"{rng.choice(SITE_TYPES)} - {reg['city']}",
                          "region": reg["code"], "lat": lat, "lon": lon,
                          "geofence_radius_m": rng.choice([300, 500, 750, 1000]),
                          "active": rng.random() > 0.08})
        for n in range(14):
            emp = f"E{reg['code']}{n + 1:04d}"
            role = rng.choice(ROLES)
            certs = sorted({c["cert"] for c in ASSET_CLASSES.values() if c["cert"] and rng.random() < 0.55})
            if role in ("SUPERVISOR", "STOREKEEPER"):
                certs = sorted({c["cert"] for c in ASSET_CLASSES.values() if c["cert"]})
            workers.append({"worker_hash": worker_hash(emp), "employee_ref": f"emp:{hashlib.sha1(emp.encode()).hexdigest()[:8]}",
                            "region": reg["code"], "role": role, "certifications": certs,
                            "active": rng.random() > 0.04, "max_concurrent_assets": 6 if role == "FIELD_TECH" else 15})

    sites_by_region: dict[str, list[dict[str, Any]]] = {}
    for s in sites:
        sites_by_region.setdefault(s["region"], []).append(s)
    depots_by_region: dict[str, list[dict[str, Any]]] = {}
    for d in depots:
        depots_by_region.setdefault(d["region"], []).append(d)

    classes = list(CLASS_WEIGHTS)
    weights = [CLASS_WEIGHTS[c] for c in classes]
    assets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    serial_counter: dict[str, int] = {}

    for _ in range(count):
        asset_class = rng.choices(classes, weights=weights, k=1)[0]
        spec = ASSET_CLASSES[asset_class]
        region = rng.choice(REGIONS)["code"]
        model = rng.choice(spec["models"])
        tracking_id = str(uuid.UUID(int=uuid_rng.getrandbits(128), version=4))
        if tracking_id in seen_ids:
            raise RuntimeError("UUID collision")
        seen_ids.add(tracking_id)
        prefix = "".join(w[0] for w in model.split()[:3]).upper()
        serial_counter[prefix] = serial_counter.get(prefix, 0) + 1

        eligible = [w for w in workers if w["region"] == region and w["active"]
                    and (spec["cert"] is None or spec["cert"] in w["certifications"])]
        status = rng.choices(["IN_USE", "IN_TRANSIT", "STORAGE"], weights=[52, 13, 35], k=1)[0]
        depot = rng.choice(depots_by_region[region])
        site = rng.choice([s for s in sites_by_region[region] if s["active"]] or sites_by_region[region])
        maint_interval = rng.choice(spec["maint_interval"])
        last_maint = anchor - timedelta(days=rng.randint(5, int(maint_interval * 1.25)))

        if status == "IN_USE" and eligible:
            custodian = rng.choice(eligible)["worker_hash"]
            lat, lon = offset_point(rng, site["lat"], site["lon"], site["geofence_radius_m"] / 1000 * 0.9)
            last_seen = anchor - timedelta(hours=rng.uniform(0.2, 96))
            custody_since = last_seen - timedelta(days=rng.uniform(0, 20))
            overdue_roll = rng.random()
            expected_return = (anchor - timedelta(hours=rng.uniform(2, 120))) if overdue_roll < 0.12 \
                else anchor + timedelta(days=rng.uniform(1, 30))
            job_site = site["site_id"]
            scan_type = "CHECK_OUT" if rng.random() < 0.6 else "AUDIT_SCAN"
        elif status == "IN_TRANSIT" and eligible:
            custodian = rng.choice(eligible)["worker_hash"]
            t = rng.uniform(0.15, 0.85)
            lat = round(depot["lat"] + (site["lat"] - depot["lat"]) * t + rng.uniform(-0.01, 0.01), 6)
            lon = round(depot["lon"] + (site["lon"] - depot["lon"]) * t + rng.uniform(-0.01, 0.01), 6)
            stale = rng.random() < 0.15
            last_seen = anchor - (timedelta(hours=rng.uniform(73, 200)) if stale else timedelta(hours=rng.uniform(0.1, 10)))
            custody_since = last_seen - timedelta(hours=rng.uniform(0.1, 3))
            expected_return = anchor + timedelta(days=rng.uniform(2, 21))
            job_site = site["site_id"]
            scan_type = "CHECK_OUT"
        else:
            status = "STORAGE"
            custodian = None
            lat, lon = offset_point(rng, depot["lat"], depot["lon"], depot["geofence_radius_m"] / 1000 * 0.8)
            last_seen = anchor - timedelta(days=rng.uniform(0.1, 60))
            custody_since = None
            expected_return = None
            job_site = None
            scan_type = rng.choice(["CHECK_IN", "AUDIT_SCAN"])

        scanner_pool = [w for w in workers if w["region"] == region and w["active"]]
        last_scanner = custodian if custodian and rng.random() < 0.8 else rng.choice(scanner_pool)["worker_hash"]
        value = Decimal(rng.randint(*spec["value"])) + Decimal(rng.choice([0, 0.5, 0.99])).quantize(Decimal("0.01"))

        assets.append({
            "tracking_id": tracking_id,
            "barcode": {
                "symbology": rng.choice(["QR", "QR", "DATA_MATRIX"]),
                "payload": qr_payload(tracking_id),
                "label_printed_at": iso_utc(anchor - timedelta(days=rng.randint(30, 1500))),
            },
            "asset_model_label": model,
            "asset_class": asset_class,
            "serial_number": f"{prefix}-{rng.randint(10, 99)}{serial_counter[prefix]:05d}",
            "home_region": region,
            "home_depot_id": depot["depot_id"],
            "replacement_value": str(value.quantize(Decimal("0.01"))),
            "currency": "USD",
            "status": status,
            "custody": {
                "custodian_worker_hash": custodian,
                "custody_since": iso_utc(custody_since) if custody_since else None,
                "expected_return_at": iso_utc(expected_return) if expected_return else None,
                "custody_version": rng.randint(1, 240),
            },
            "active_job_site_id": job_site,
            "last_known_location": {
                "lat": lat,
                "lon": lon,
                "accuracy_m": round(rng.uniform(2.5, 25.0), 1),
                "captured_at": iso_utc(last_seen),
                "source": rng.choice(["MOBILE_GPS", "MOBILE_GPS", "BLE_GATEWAY", "LTE_TRACKER"]),
            },
            "last_scan": {
                "scan_type": scan_type,
                "worker_hash": last_scanner,
                "scanned_at": iso_utc(last_seen),
                "device_id": f"MDM-{rng.randint(10000, 99999)}",
            },
            "maintenance": {
                "last_maintenance_check_date": last_maint.date().isoformat(),
                "interval_days": maint_interval,
                "requires_calibration": asset_class in ("SURVEYING_GEAR", "TEST_MEASUREMENT"),
                "condition": rng.choices(["OK", "OK", "OK", "MINOR_WEAR", "NEEDS_SERVICE"], k=1)[0],
            },
        })

    return {"assets": assets, "workers": workers, "job_sites": sites, "depots": depots}


def validate(payload: dict[str, Any]) -> None:
    ids: set[str] = set()
    worker_hashes = {w["worker_hash"] for w in payload["workers"]}
    site_ids = {s["site_id"] for s in payload["job_sites"]}
    for a in payload["assets"]:
        if a["tracking_id"] in ids:
            raise AssertionError("duplicate tracking id")
        ids.add(a["tracking_id"])
        uuid.UUID(a["tracking_id"])
        loc = a["last_known_location"]
        if not (-90 <= loc["lat"] <= 90 and -180 <= loc["lon"] <= 180):
            raise AssertionError(f"bad coordinates on {a['tracking_id']}")
        c = a["custody"]
        if a["status"] in ("IN_USE", "IN_TRANSIT"):
            if c["custodian_worker_hash"] not in worker_hashes:
                raise AssertionError(f"{a['tracking_id']}: custodian unknown")
            if a["active_job_site_id"] not in site_ids:
                raise AssertionError(f"{a['tracking_id']}: job site unknown")
        elif c["custodian_worker_hash"] is not None:
            raise AssertionError(f"{a['tracking_id']}: storage asset must have no custodian")
        payload_str = a["barcode"]["payload"]
        tid, crc = payload_str.removeprefix("urn:asset:").split("#")
        if f"{crc16_ccitt(tid.encode()):04X}" != crc:
            raise AssertionError("QR checksum mismatch")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".assets-", suffix=".json", dir=directory)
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
    return {
        "metadata": {
            "dataset": "enterprise_asset_ledger",
            "schema_version": SCHEMA_VERSION,
            "record_count": len(body["assets"]),
            "worker_count": len(body["workers"]),
            "seed": seed,
            "anchor_utc": iso_utc(anchor),
            "identity_hashing": "sha256(salt|employee_no); salt managed outside the dataset in production",
            "coordinate_precision_dp": 6,
        },
        **body,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the enterprise asset ledger.")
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
    for a in payload["assets"]:
        by_status[a["status"]] = by_status.get(a["status"], 0) + 1
    print(f"Wrote {len(payload['assets'])} assets, {len(payload['workers'])} workers, "
          f"{len(payload['job_sites'])} sites, {len(payload['depots'])} depots to {args.output}")
    print("  status mix:", by_status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
