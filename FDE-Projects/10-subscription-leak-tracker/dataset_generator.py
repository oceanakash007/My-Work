#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``subscription_ledger.json`` for the Subscription Leak Tracker.

Sections
--------
* ``merchant_catalog``: fictional subscription merchants with category, typical
  plans, the noisy card-statement descriptor variants seen on bank feeds (for
  example ``PAYPAL *STREAMFLIX 4029357733 CA``), and cancellation notice rules.
* ``subscriptions``: 500 subscriptions owned by about 140 users. Each has
  billing cadence, current price, price history, full charge history with raw
  descriptors, trial details, next renewal date, auto-renew flag, cancellation
  notice period, and product-usage signals (last used, sessions in 30 days).

Scenarios are seeded on purpose: price hikes, free trials that converted to
paid, duplicate services in the same category, unused subscriptions, and
annual renewals inside the next 14 days.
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

DATASET_FILENAME = "subscription_ledger.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 10_2026
SCHEMA_VERSION = "1.0.0"

MERCHANTS = [
    # id, name, category, plans [(name, price, cadence)], descriptor variants, cancel notice days
    ("M-STRF", "StreamFlix", "VIDEO_STREAMING", [("Basic", 7.99, "MONTHLY"), ("Standard", 15.49, "MONTHLY"), ("Premium", 22.99, "MONTHLY")],
     ["STREAMFLIX.COM", "PAYPAL *STREAMFLIX", "STREAMFLIX 866-579-7172 CA"], 0),
    ("M-VIDO", "Vidora+", "VIDEO_STREAMING", [("Ad-supported", 6.99, "MONTHLY"), ("Annual", 109.99, "ANNUAL")],
     ["VIDORAPLUS", "VIDORA PLUS SUBSCR", "GOOGLE *VIDORA PLUS"], 0),
    ("M-CINE", "CineVault", "VIDEO_STREAMING", [("Monthly", 9.99, "MONTHLY")], ["CINEVAULT*SUB", "CINEVAULT.TV"], 0),
    ("M-TUNE", "TuneWave", "MUSIC_STREAMING", [("Individual", 10.99, "MONTHLY"), ("Family", 16.99, "MONTHLY")],
     ["TUNEWAVE P2F8A1", "TUNEWAVE USA", "APPLE.COM/BILL TUNEWAVE"], 0),
    ("M-SONO", "SonicBox", "MUSIC_STREAMING", [("Plus", 9.99, "MONTHLY")], ["SONICBOX*PLUS", "SQ *SONICBOX"], 0),
    ("M-FITL", "FitLoop Gym", "FITNESS", [("Club", 39.99, "MONTHLY"), ("Club Annual", 399.00, "ANNUAL")],
     ["FITLOOP GYM #2231", "FITLOOP CLUB DUES", "ACH FITLOOP GYM"], 30),
    ("M-YOGA", "ZenFlow Yoga App", "FITNESS", [("Monthly", 12.99, "MONTHLY"), ("Yearly", 69.99, "ANNUAL")],
     ["ZENFLOW YOGA", "APPLE.COM/BILL ZENFLOW"], 0),
    ("M-CLDB", "CloudBox Storage", "CLOUD_STORAGE", [("200GB", 2.99, "MONTHLY"), ("2TB", 9.99, "MONTHLY")],
     ["CLOUDBOX STORAGE", "CLOUDBOX*2TB PLAN"], 0),
    ("M-DRVX", "DriveNest", "CLOUD_STORAGE", [("100GB", 1.99, "MONTHLY"), ("1TB Annual", 99.99, "ANNUAL")],
     ["DRIVENEST", "GOOGLE *DRIVENEST"], 0),
    ("M-NEWS", "Daily Ledger News", "NEWS_MEDIA", [("Digital", 4.00, "WEEKLY"), ("Digital Annual", 189.00, "ANNUAL")],
     ["DAILY LEDGER DIGITAL", "DLEDGER*SUBSCRIPTION"], 0),
    ("M-MEAL", "PlateCrate Meal Kits", "MEAL_KIT", [("2 people x 3 meals", 71.94, "WEEKLY")],
     ["PLATECRATE", "PLATECRATE*BOX 7756"], 5),
    ("M-SOFT", "DesignSuite Pro", "SOFTWARE", [("Monthly", 22.99, "MONTHLY"), ("Annual", 239.88, "ANNUAL")],
     ["DESIGNSUITE PRO", "DSUITE *CREATIVE"], 14),
    ("M-VPNX", "ShieldVPN", "SOFTWARE", [("Monthly", 11.99, "MONTHLY"), ("2-Year", 79.00, "ANNUAL")],
     ["SHIELDVPN.COM", "PADDLE.NET* SHIELDVPN"], 0),
    ("M-GAME", "PixelPass Gaming", "GAMING", [("Core", 9.99, "MONTHLY"), ("Ultimate", 16.99, "MONTHLY")],
     ["PIXELPASS", "MSFT *PIXELPASS"], 0),
    ("M-LRNG", "LinguaLeap", "EDUCATION", [("Super", 12.99, "MONTHLY"), ("Super Annual", 84.00, "ANNUAL")],
     ["LINGUALEAP", "APPLE.COM/BILL LINGUALEAP"], 0),
    ("M-PETS", "PawPantry Autoship", "PET_SUPPLIES", [("Monthly autoship", 46.50, "MONTHLY")],
     ["PAWPANTRY AUTOSHIP", "PAWPANTRY*ORDER"], 2),
    ("M-RAZR", "EdgeShave Club", "PERSONAL_CARE", [("Refills", 15.00, "QUARTERLY")], ["EDGESHAVE CLUB", "EDGESHAVE*REFILL"], 0),
    ("M-INSR", "PhoneGuard Protection", "INSURANCE", [("Device plan", 8.49, "MONTHLY")], ["PHONEGUARD PROT", "PHONEGUARD*PLAN"], 30),
]
CADENCE_DAYS = {"WEEKLY": 7, "MONTHLY": 30.4375, "QUARTERLY": 91.3, "ANNUAL": 365.25}


def charge_dates(rng: random.Random, cadence: str, start: date, end: date) -> list[date]:
    dates = []
    d = start
    anchor_day = start.day
    while d <= end:
        dates.append(d)
        if cadence == "WEEKLY":
            d = d + timedelta(days=7)
        elif cadence == "MONTHLY":
            m = d.month + 1
            y = d.year + (1 if m > 12 else 0)
            m = 1 if m > 12 else m
            day = min(anchor_day, [31, 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28, 31, 30, 31, 30,
                                   31, 31, 30, 31, 30, 31][m - 1])
            d = date(y, m, day) + timedelta(days=rng.choice([0, 0, 0, 1]))  # card networks post +/- a day
        elif cadence == "QUARTERLY":
            d = d + timedelta(days=91)
        else:
            d = date(d.year + 1, d.month, min(d.day, 28))
    return dates


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    users = [f"USR-{hashlib.sha256(f'{seed}|u|{i}'.encode()).hexdigest()[:8].upper()}" for i in range(140)]
    subs: list[dict[str, Any]] = []
    owned: dict[str, set[str]] = {u: set() for u in users}
    attempts = 0
    while len(subs) < count:
        attempts += 1
        if attempts > count * 50:
            raise RuntimeError("could not place subscriptions; increase user pool")
        user = rng.choice(users)
        mid, name, category, plans, descriptors, notice = rng.choice(MERCHANTS)
        if mid in owned[user]:
            continue
        owned[user].add(mid)
        plan_name, price, cadence = rng.choice(plans)
        scenario = rng.choices(["STEADY", "PRICE_HIKE", "TRIAL_CONVERTED", "UNUSED", "CANCELLED", "IN_TRIAL"],
                               weights=[46, 14, 10, 16, 8, 6], k=1)[0]
        history_span = {"WEEKLY": 120, "MONTHLY": rng.randint(130, 420), "QUARTERLY": 500, "ANNUAL": 800}[cadence]
        start = today - timedelta(days=rng.randint(int(history_span * 0.6), history_span))
        status = "ACTIVE"
        trial = None
        end = today
        if scenario == "CANCELLED":
            end = today - timedelta(days=rng.randint(20, 90))
            status = "CANCELLED"
        if scenario == "IN_TRIAL":
            trial_start = today - timedelta(days=rng.randint(1, 10))
            trial = {"started_at": trial_start.isoformat(),
                     "ends_at": (trial_start + timedelta(days=rng.choice([7, 14, 30]))).isoformat(),
                     "converts_to_price": str(dec(price)), "authorization_amount": "1.00"}
            status = "TRIAL"
            dates: list[date] = [trial_start]
        else:
            dates = charge_dates(rng, cadence, start, end)
        old_price = dec(price * rng.uniform(0.78, 0.9)) if scenario == "PRICE_HIKE" else dec(price)
        hike_from = len(dates) - rng.randint(1, 2) if scenario == "PRICE_HIKE" else len(dates) + 1
        charges = []
        for idx, d in enumerate(dates):
            amount = old_price if idx < hike_from else dec(price)
            if scenario == "TRIAL_CONVERTED" and idx == 0:
                amount = dec(rng.choice([0.0, 1.0]))
            if scenario == "IN_TRIAL":
                amount = dec(1.00)
            charges.append({"date": d.isoformat(), "amount": str(amount), "descriptor": rng.choice(descriptors)
                            + (f" {rng.randint(1000, 9999)}" if rng.random() < 0.3 else "")})
        if scenario == "TRIAL_CONVERTED" and len(charges) > 1:
            first = date.fromisoformat(charges[0]["date"])
            trial = {"started_at": first.isoformat(), "ends_at": (first + timedelta(days=14)).isoformat(),
                     "converts_to_price": str(dec(price)), "authorization_amount": charges[0]["amount"]}
            charges[1]["date"] = (first + timedelta(days=14)).isoformat()
            charges = [charges[0]] + sorted(charges[1:], key=lambda c: c["date"])
            # keep strictly ascending dates
            dedup, seen = [], set()
            for ch in charges:
                if ch["date"] not in seen:
                    dedup.append(ch)
                    seen.add(ch["date"])
            charges = dedup
        last_charge = date.fromisoformat(charges[-1]["date"])
        if status == "TRIAL":
            next_renewal = date.fromisoformat(trial["ends_at"])  # type: ignore[index]
        elif status == "CANCELLED":
            next_renewal = None
        else:
            step = CADENCE_DAYS[cadence]
            nxt = last_charge + timedelta(days=round(step))
            while nxt <= today:
                nxt += timedelta(days=round(step))
            if cadence == "ANNUAL" and rng.random() < 0.35:
                nxt = today + timedelta(days=rng.randint(2, 14))  # renewal coming up soon
            next_renewal = nxt
        if scenario == "UNUSED":
            last_used = today - timedelta(days=rng.randint(50, 240))
            sessions = 0
        elif status == "CANCELLED":
            last_used = end - timedelta(days=rng.randint(0, 20))
            sessions = 0
        else:
            last_used = today - timedelta(days=rng.randint(0, 12))
            sessions = rng.randint(3, 60)
        price_history = [{"effective": charges[0]["date"], "price": str(old_price)}]
        if scenario == "PRICE_HIKE" and hike_from < len(charges):
            price_history.append({"effective": charges[hike_from]["date"], "price": str(dec(price))})
        subs.append({
            "subscription_id": f"SUB-{len(subs) + 1:05d}",
            "user_id": user,
            "merchant_id": mid,
            "merchant_name": name,
            "category": category,
            "plan_name": plan_name,
            "cadence": cadence,
            "status": status,
            "current_price": str(dec(price)),
            "currency": "USD",
            "price_history": price_history,
            "charges": charges,
            "trial": trial,
            "next_renewal_date": next_renewal.isoformat() if next_renewal else None,
            "auto_renew": status in ("ACTIVE", "TRIAL"),
            "cancellation": {"notice_days": notice,
                             "method": rng.choice(["IN_APP", "WEBSITE", "PHONE_ONLY", "EMAIL"]),
                             "cancelled_at": end.isoformat() if status == "CANCELLED" else None},
            "usage": {"last_used_at": last_used.isoformat(), "sessions_30d": sessions},
            "payment_method_last4": f"{rng.randint(0, 9999):04d}",
            "synthetic_scenario": scenario,
        })
    catalog = [{"merchant_id": m[0], "name": m[1], "category": m[2],
                "plans": [{"name": p[0], "price": str(dec(p[1])), "cadence": p[2]} for p in m[3]],
                "descriptor_patterns": m[4], "cancel_notice_days": m[5]} for m in MERCHANTS]
    return {"merchant_catalog": catalog, "subscriptions": subs}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    for s in body["subscriptions"]:
        if s["subscription_id"] in ids:
            raise AssertionError("duplicate subscription id")
        ids.add(s["subscription_id"])
        dates = [c["date"] for c in s["charges"]]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise AssertionError(f"{s['subscription_id']}: charges must be strictly ascending")
        if not s["charges"]:
            raise AssertionError(f"{s['subscription_id']}: no charges")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "subscription_ledger", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["subscriptions"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "notes": "Fictional merchants; synthetic card-statement descriptors."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for s in payload["subscriptions"]:
        sc[s["synthetic_scenario"]] = sc.get(s["synthetic_scenario"], 0) + 1
    return [f"users: {len({s['user_id'] for s in payload['subscriptions']})}", f"scenarios: {dict(sorted(sc.items()))}"]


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
