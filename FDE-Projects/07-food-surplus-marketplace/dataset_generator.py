#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``food_surplus_marketplace.json`` for the Urban Food Surplus
Redistribution Marketplace.

Sections
--------
* ``listings``: 500 surplus offers. Each has a unique listing ID, the vendor
  ID with venue category (BAKERY | RESTAURANT | GROCER | CAFE | CATERER), a
  package descriptor with contents, allergens and dietary tags, freshness
  countdown limits (prepared-at, pickup window, hard expiry), a dynamic pricing
  matrix (regular, discount, time-to-expiry tiers, charity price), decimal
  geographic coordinates, inventory counts, and charity driver pick-up
  authorisation signatures.
* ``vendors``: the vendor registry (food-safety certificate, coordinates).
* ``charity_orgs``: verified non-profits and their driver IDs.

Driver signatures are ``HMAC-SHA256(secret, listing_id|org_id|driver_id|valid_until)``.
The server recomputes them with the same secret (``FOODMKT_SIGNING_SECRET``).
The default demo secret below is for local development only.

Three cities with local currencies (INR, GBP, CAD). Prices are decimal
strings. Deterministic for a given seed and anchor. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import random
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "food_surplus_marketplace.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 7_7_2026
SCHEMA_VERSION = "1.1.0"
DEMO_SIGNING_SECRET = "dev-foodmkt-signing-secret-change-me"

CITIES = [
    {"code": "BLR", "name": "Bengaluru", "lat": 12.9716, "lon": 77.5946, "currency": "INR", "price_scale": Decimal("85"),
     "areas": ["Indiranagar", "Koramangala", "Jayanagar", "Whitefield", "HSR Layout", "Malleshwaram", "MG Road"]},
    {"code": "LON", "name": "London", "lat": 51.5072, "lon": -0.1276, "currency": "GBP", "price_scale": Decimal("1"),
     "areas": ["Shoreditch", "Camden", "Brixton", "Islington", "Hackney", "Southwark", "Clapham"]},
    {"code": "TOR", "name": "Toronto", "lat": 43.6532, "lon": -79.3832, "currency": "CAD", "price_scale": Decimal("1.75"),
     "areas": ["Kensington Market", "Leslieville", "The Annex", "Liberty Village", "Yorkville", "Danforth"]},
]

VENUES: dict[str, dict[str, Any]] = {
    "BAKERY": {"names": ["Crumb & Co.", "Golden Loaf", "Rise Bakehouse", "The Flour Pot", "Morning Knead"],
               "packages": [("Surprise Pastry Bag", ["croissants", "danishes", "muffins"], ["GLUTEN", "DAIRY", "EGG"],
                             "AMBIENT", 0.8, (6.0, 12.0)),
                            ("Day-End Bread Box", ["sourdough loaf", "baguette", "rolls"], ["GLUTEN"], "AMBIENT", 1.5,
                             (5.0, 9.0)),
                            ("Celebration Cake Slices", ["cake slices"], ["GLUTEN", "DAIRY", "EGG", "NUTS"], "CHILLED",
                             0.9, (8.0, 16.0))],
               "shelf_hours": (3, 14)},
    "RESTAURANT": {"names": ["Spice Route Kitchen", "Trattoria Verde", "Bowl & Basil", "Ember Grill", "Saffron House"],
                   "packages": [("Chef's Surplus Meal Box", ["main", "side", "salad"], ["GLUTEN", "DAIRY"], "HOT_HELD",
                                 0.7, (9.0, 18.0)),
                                ("Family Curry Tray", ["curry", "rice", "flatbread"], ["DAIRY", "GLUTEN"], "HOT_HELD",
                                 2.2, (14.0, 28.0)),
                                ("Grain Bowl Pair", ["grain bowl x2"], ["SESAME", "SOY"], "CHILLED", 1.0, (10.0, 20.0))],
                   "shelf_hours": (1, 4)},
    "GROCER": {"names": ["Fresh Fields Market", "Corner Greens", "Harvest Co-op", "Urban Pantry", "Daily Basket"],
               "packages": [("Wonky Veg Box", ["seasonal vegetables"], [], "AMBIENT", 4.0, (6.0, 12.0)),
                            ("Dairy Rescue Pack", ["milk", "yoghurt", "cheese"], ["DAIRY"], "CHILLED", 2.5, (7.0, 14.0)),
                            ("Fruit Bundle", ["mixed fruit"], [], "AMBIENT", 3.0, (5.0, 10.0)),
                            ("Deli Short-Date Pack", ["sliced meats", "dips"], ["DAIRY", "SESAME"], "CHILLED", 1.2,
                             (8.0, 15.0))],
               "shelf_hours": (6, 30)},
    "CAFE": {"names": ["Brew Lab", "The Daily Grind", "Leaf & Bean", "Corner Cup"],
             "packages": [("Sandwich & Wrap Bag", ["sandwiches", "wraps"], ["GLUTEN", "DAIRY", "EGG"], "CHILLED", 0.8,
                           (6.0, 11.0)),
                          ("Bakery Counter Mix", ["cookies", "brownies", "scones"], ["GLUTEN", "DAIRY", "EGG"],
                           "AMBIENT", 0.6, (5.0, 9.0))],
             "shelf_hours": (2, 8)},
    "CATERER": {"names": ["Event Table Catering", "Platter Perfect", "Banquet Bros."],
                "packages": [("Event Buffet Surplus Tray", ["mixed buffet items"], ["GLUTEN", "DAIRY", "NUTS"],
                              "CHILLED", 5.0, (25.0, 60.0)),
                             ("Canape Platter", ["canapes"], ["GLUTEN", "DAIRY", "FISH"], "CHILLED", 1.5, (18.0, 40.0))],
                "shelf_hours": (2, 6)},
}
VENUE_WEIGHTS = {"BAKERY": 26, "RESTAURANT": 26, "GROCER": 22, "CAFE": 16, "CATERER": 10}
DIETARY = ["VEGETARIAN", "VEGAN", "HALAL", "GLUTEN_FREE", "DAIRY_FREE"]
CHARITY_NAMES = ["City Harvest Collective", "Second Plate Foundation", "Meals on Bikes", "Community Fridge Network",
                 "Shelter Kitchen Alliance", "Night Shelter Trust"]


def money(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def offset(rng: random.Random, lat: float, lon: float, km: float) -> tuple[float, float]:
    r = math.sqrt(rng.random()) * km
    t = rng.uniform(0, 2 * math.pi)
    return (round(lat + (r / 111.32) * math.cos(t), 6),
            round(lon + (r / (111.32 * math.cos(math.radians(lat)))) * math.sin(t), 6))


def sign_driver(secret: str, listing_id: str, org_id: str, driver_id: str, valid_until: str) -> str:
    msg = f"{listing_id}|{org_id}|{driver_id}|{valid_until}".encode()
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def generate(count: int, seed: int, anchor: datetime, secret: str) -> dict[str, Any]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    vendors: list[dict[str, Any]] = []
    for city in CITIES:
        for cat, spec in VENUES.items():
            for name in spec["names"]:
                lat, lon = offset(rng, city["lat"], city["lon"], 9.0)
                city_code = city["code"]
                digest = hashlib.sha1(f"{city_code}{name}".encode()).hexdigest()[:6].upper()
                vid = f"VND-{city_code}-{digest}"
                area = rng.choice(city["areas"])
                vendors.append({"vendor_id": vid, "name": f"{name} {area}", "area": area,
                                "venue_category": cat, "city": city_code, "currency": city["currency"],
                                "lat": lat, "lon": lon,
                                "food_safety_certificate": f"FSC-{city['code']}-{rng.randint(100000, 999999)}",
                                "rating": round(rng.uniform(3.6, 4.9), 1), "active": rng.random() > 0.03})
    charities: list[dict[str, Any]] = []
    for city in CITIES:
        for name in rng.sample(CHARITY_NAMES, 3):
            city_code = city["code"]
            oid = f"NPO-{city_code}-{hashlib.sha1(f'{city_code}{name}'.encode()).hexdigest()[:6].upper()}"
            charities.append({"org_id": oid, "name": f"{name} ({city['name']})", "city": city["code"],
                              "registration_number": f"REG-{rng.randint(1000000, 9999999)}",
                              "verified": rng.random() > 0.1,
                              "driver_ids": [f"DRV-{oid[-6:]}-{i:02d}" for i in range(1, rng.randint(3, 6))]})

    vendor_by_city: dict[str, list[dict[str, Any]]] = {}
    for v in vendors:
        if v["active"]:
            vendor_by_city.setdefault(v["city"], []).append(v)
    charity_by_city: dict[str, list[dict[str, Any]]] = {}
    for c in charities:
        if c["verified"]:
            charity_by_city.setdefault(c["city"], []).append(c)

    weights = [VENUE_WEIGHTS[v["venue_category"]] for v in vendors if v["active"]]
    active_vendors = [v for v in vendors if v["active"]]
    listings: list[dict[str, Any]] = []
    for i in range(count):
        vendor = rng.choices(active_vendors, weights=weights, k=1)[0]
        city = next(c for c in CITIES if c["code"] == vendor["city"])
        spec = VENUES[vendor["venue_category"]]
        descriptor, contents, allergens, storage, kg, (lo, hi) = rng.choice(spec["packages"])
        regular = money(Decimal(str(round(rng.uniform(lo, hi), 2))) * city["price_scale"])
        discount_pct = Decimal(rng.choice([50, 55, 60, 65, 70]))
        discount = money(regular * (Decimal(100) - discount_pct) / Decimal(100))
        tier_120 = money(discount * Decimal("0.90"))
        tier_60 = money(discount * Decimal("0.75"))
        tier_30 = money(discount * Decimal("0.55"))

        shelf = rng.uniform(*spec["shelf_hours"])
        # ~8% of listings are already past expiry (exercise expiry filters); the rest
        # expire between 30 minutes and min(shelf life, 12 h) after the anchor.
        if rng.random() < 0.08:
            remaining_h = -rng.uniform(0.1, 2.0)
        else:
            remaining_h = rng.uniform(0.5, max(0.75, min(shelf, 12.0)))
        expires_at = anchor + timedelta(hours=remaining_h)
        prepared_at = expires_at - timedelta(hours=shelf)
        listed_at = prepared_at + timedelta(minutes=rng.uniform(10, max(15.0, shelf * 60 * 0.3)))
        listed_at = min(listed_at, expires_at - timedelta(minutes=45), anchor + timedelta(minutes=30))
        pickup_start = max(listed_at, expires_at - timedelta(hours=rng.uniform(1, min(6, shelf))))
        safety_margin = 15 if storage in ("HOT_HELD", "CHILLED") else 5
        pickup_end = expires_at - timedelta(minutes=safety_margin)
        total = rng.randint(1, 12) if vendor["venue_category"] != "CATERER" else rng.randint(2, 6)
        reserved = rng.randint(0, max(0, total // 3))
        exclusive_minutes = rng.choice([0, 0, 30, 45, 60, 90])
        listing_id = f"LST-{vendor['city']}-{i + 1:05d}"
        valid_until = iso_utc(expires_at)
        authorized_orgs = rng.sample(charity_by_city[vendor["city"]],
                                     k=min(len(charity_by_city[vendor["city"]]), rng.randint(1, 3)))
        signatures = []
        for org in authorized_orgs:
            for drv in org["driver_ids"][: rng.randint(1, len(org["driver_ids"]))]:
                signatures.append({"org_id": org["org_id"], "driver_id": drv, "valid_until": valid_until,
                                   "signature": sign_driver(secret, listing_id, org["org_id"], drv, valid_until)})
        tags = sorted(set(rng.sample(DIETARY, rng.randint(0, 2))))
        if "VEGAN" in tags and "DAIRY" in allergens:
            tags.remove("VEGAN")
        if "GLUTEN_FREE" in tags and "GLUTEN" in allergens:
            tags.remove("GLUTEN_FREE")
        if "DAIRY_FREE" in tags and "DAIRY" in allergens:
            tags.remove("DAIRY_FREE")

        listings.append({
            "listing_id": listing_id,
            "vendor_id": vendor["vendor_id"],
            "vendor_name": vendor["name"],
            "venue_category": vendor["venue_category"],
            "city": vendor["city"],
            "location": {"lat": vendor["lat"], "lon": vendor["lon"], "area": vendor["area"]},
            "package": {"descriptor": descriptor, "contents": contents, "allergens": allergens,
                        "dietary_tags": tags, "storage": storage,
                        "est_weight_kg": round(kg * rng.uniform(0.8, 1.25), 2),
                        "est_meals": max(1, int(round(kg * rng.uniform(1.5, 2.5))))},
            "freshness": {"prepared_at": iso_utc(prepared_at), "listed_at": iso_utc(listed_at),
                          "expires_at": iso_utc(expires_at), "pickup_window_start": iso_utc(pickup_start),
                          "pickup_window_end": iso_utc(pickup_end), "safety_margin_minutes": safety_margin,
                          "countdown_minutes_at_generation": int((expires_at - anchor).total_seconds() // 60)},
            "pricing": {"currency": vendor["currency"], "regular_price": str(regular),
                        "discount_price": str(discount), "discount_pct": str(discount_pct),
                        "dynamic_tiers": [{"minutes_to_expiry_lte": 120, "price": str(tier_120)},
                                          {"minutes_to_expiry_lte": 60, "price": str(tier_60)},
                                          {"minutes_to_expiry_lte": 30, "price": str(tier_30)}],
                        "charity_price": "0.00", "price_floor": str(money(regular * Decimal("0.10")))},
            "inventory": {"total_units": total, "reserved_units": reserved, "available_units": total - reserved,
                          "max_units_per_consumer_claim": min(2, total),
                          "inventory_version": rng.randint(1, 20)},
            "access_rules": {"charity_exclusive_until": iso_utc(listed_at + timedelta(minutes=exclusive_minutes))
                             if exclusive_minutes else None,
                             "consumer_enabled": rng.random() > 0.08,
                             "non_profit_enabled": True},
            "charity_pickup_authorization": {"scheme": "HMAC-SHA256",
                                             "authorized_org_ids": [o["org_id"] for o in authorized_orgs],
                                             "driver_signatures": signatures},
            "status": "ACTIVE",
        })
    return {"listings": listings, "vendors": vendors, "charity_orgs": charities}


def validate(payload: dict[str, Any]) -> None:
    ids = set()
    vids = {v["vendor_id"] for v in payload["vendors"]}
    for l in payload["listings"]:
        if l["listing_id"] in ids:
            raise AssertionError("duplicate listing")
        ids.add(l["listing_id"])
        if l["vendor_id"] not in vids:
            raise AssertionError("unknown vendor")
        p = l["pricing"]
        if not Decimal(p["discount_price"]) < Decimal(p["regular_price"]):
            raise AssertionError(f"{l['listing_id']}: discount must be below regular price")
        tiers = [Decimal(t["price"]) for t in p["dynamic_tiers"]]
        if tiers != sorted(tiers, reverse=True):
            raise AssertionError(f"{l['listing_id']}: tiers must decrease as expiry approaches")
        inv = l["inventory"]
        if inv["available_units"] + inv["reserved_units"] != inv["total_units"] or inv["available_units"] < 0:
            raise AssertionError(f"{l['listing_id']}: inventory mismatch")
        f = l["freshness"]
        if not (f["pickup_window_start"] <= f["pickup_window_end"] < f["expires_at"]):
            raise AssertionError(f"{l['listing_id']}: pickup window must end before expiry")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".food-", suffix=".json", dir=directory)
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


def build_payload(count: int, seed: int, anchor: datetime, secret: str = DEMO_SIGNING_SECRET) -> dict[str, Any]:
    body = generate(count, seed, anchor, secret)
    validate(body)
    return {"metadata": {"dataset": "food_surplus_marketplace", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["listings"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "signature_scheme": "HMAC-SHA256(secret, listing_id|org_id|driver_id|valid_until)",
                         "cities": [{"code": c["code"], "name": c["name"], "currency": c["currency"],
                                     "lat": c["lat"], "lon": c["lon"]} for c in CITIES]},
            **body}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the food surplus marketplace dataset.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor", default=None, help="ISO-8601 UTC anchor (default: now)")
    parser.add_argument("--signing-secret", default=os.environ.get("FOODMKT_SIGNING_SECRET", DEMO_SIGNING_SECRET))
    args = parser.parse_args(argv)
    anchor = (datetime.fromisoformat(args.anchor.replace("Z", "+00:00")) if args.anchor
              else datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    payload = build_payload(args.count, args.seed, anchor, args.signing_secret)
    write_atomic(args.output, payload)
    by_cat: dict[str, int] = {}
    for l in payload["listings"]:
        by_cat[l["venue_category"]] = by_cat.get(l["venue_category"], 0) + 1
    expired = sum(1 for l in payload["listings"] if l["freshness"]["countdown_minutes_at_generation"] <= 0)
    print(f"Wrote {len(payload['listings'])} listings ({expired} already past expiry) to {args.output}")
    print("  by category:", dict(sorted(by_cat.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
