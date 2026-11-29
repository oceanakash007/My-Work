#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``store_inventory_positions.json`` for the Retail Stockout Risk &
Replenishment service.

Sections
--------
* ``suppliers``: lead-time mean and standard deviation, order cycle, minimum
  order value and fill rate.
* ``positions``: 500 SKU x store inventory positions. Each has on-hand,
  reserved (click-and-collect) quantity, open purchase orders with ETAs,
  shelf capacity, case pack and MOQ, unit cost and price, holding and
  ordering cost, ABC class with service-level target, perishable shelf life,
  shrink rate, 56 days of daily unit sales (with weekly seasonality, trend
  and noise), and upcoming promotions with expected uplift.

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
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "store_inventory_positions.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 15_2026
SCHEMA_VERSION = "1.0.0"
HISTORY_DAYS = 56

SUPPLIERS = [
    ("SUP-01", "Midwest Dairy Co-op", 2, 0.5, 2, 150), ("SUP-02", "Fresh Fields Produce", 1, 0.4, 1, 200),
    ("SUP-03", "National Grocery Distributors", 4, 1.2, 7, 500), ("SUP-04", "Snack Brands Direct", 6, 1.8, 7, 400),
    ("SUP-05", "Beverage Bottlers Inc.", 3, 0.8, 3, 600), ("SUP-06", "HomeCare Products", 7, 2.5, 14, 350),
    ("SUP-07", "Bakery Partners", 1, 0.3, 1, 100), ("SUP-08", "Frozen Foods Logistics", 5, 1.5, 7, 450),
]
PRODUCTS = [
    # name, category, supplier, unit cost, price, base daily demand, case pack, shelf life (None = non-perishable)
    ("Whole milk 1 gal", "DAIRY", "SUP-01", 2.35, 3.79, 22, 4, 12), ("Greek yogurt 32oz", "DAIRY", "SUP-01", 3.10, 5.49, 7, 6, 21),
    ("Large eggs dozen", "DAIRY", "SUP-01", 1.95, 3.49, 18, 15, 30), ("Bananas (lb)", "PRODUCE", "SUP-02", 0.32, 0.65, 45, 40, 6),
    ("Gala apples 3lb", "PRODUCE", "SUP-02", 2.40, 4.99, 9, 12, 21), ("Baby spinach 5oz", "PRODUCE", "SUP-02", 1.60, 3.49, 8, 12, 7),
    ("Pasta 1lb", "PANTRY", "SUP-03", 0.85, 1.79, 12, 20, None), ("Canned tomatoes 28oz", "PANTRY", "SUP-03", 1.05, 2.29, 9, 12, None),
    ("Olive oil 500ml", "PANTRY", "SUP-03", 5.20, 9.99, 3, 12, None), ("Cereal 18oz", "PANTRY", "SUP-03", 2.60, 4.99, 8, 14, None),
    ("Potato chips 8oz", "SNACKS", "SUP-04", 1.70, 4.29, 14, 12, None), ("Granola bars 6pk", "SNACKS", "SUP-04", 2.10, 4.49, 6, 12, None),
    ("Cola 12pk", "BEVERAGES", "SUP-05", 4.10, 7.99, 16, 2, None), ("Sparkling water 8pk", "BEVERAGES", "SUP-05", 2.80, 5.49, 10, 3, None),
    ("Orange juice 52oz", "BEVERAGES", "SUP-05", 2.90, 4.99, 9, 8, 45), ("Laundry detergent 92oz", "HOUSEHOLD", "SUP-06", 7.40, 13.99, 3, 6, None),
    ("Paper towels 6pk", "HOUSEHOLD", "SUP-06", 6.10, 10.99, 5, 4, None), ("Dish soap 24oz", "HOUSEHOLD", "SUP-06", 1.90, 3.99, 4, 12, None),
    ("Sourdough loaf", "BAKERY", "SUP-07", 2.10, 4.99, 11, 8, 4), ("Bagels 6ct", "BAKERY", "SUP-07", 1.80, 3.99, 7, 12, 5),
    ("Frozen pizza", "FROZEN", "SUP-08", 3.20, 6.99, 8, 10, 270), ("Ice cream 1.5qt", "FROZEN", "SUP-08", 2.70, 5.49, 6, 8, 180),
    ("Frozen vegetables 12oz", "FROZEN", "SUP-08", 1.10, 2.49, 7, 12, 365),
]
STORES = [("ST-101", "NORTH"), ("ST-102", "NORTH"), ("ST-205", "CENTRAL"), ("ST-206", "CENTRAL"), ("ST-207", "CENTRAL"),
          ("ST-310", "SOUTH"), ("ST-311", "SOUTH"), ("ST-412", "WEST"), ("ST-413", "WEST"), ("ST-414", "WEST"),
          ("ST-515", "EAST"), ("ST-516", "EAST"), ("ST-517", "EAST"), ("ST-618", "AIRPORT"), ("ST-719", "CAMPUS"),
          ("ST-820", "SUBURBAN"), ("ST-821", "SUBURBAN"), ("ST-922", "DOWNTOWN"), ("ST-923", "DOWNTOWN"), ("ST-924", "RURAL"),
          ("ST-925", "RURAL"), ("ST-926", "RURAL")]
DOW_PATTERN = [0.88, 0.85, 0.9, 0.95, 1.12, 1.25, 1.05]  # Mon..Sun


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    suppliers = [{"supplier_id": s[0], "name": s[1], "lead_time_days_mean": s[2], "lead_time_days_std": s[3],
                  "order_cycle_days": s[4], "min_order_value": str(dec(s[5])), "fill_rate": round(rng.uniform(0.9, 0.99), 3)}
                 for s in SUPPLIERS]
    sup = {s["supplier_id"]: s for s in suppliers}
    combos = [(st, p) for st in STORES for p in PRODUCTS]
    rng.shuffle(combos)
    positions = []
    for i, ((store_id, region), prod) in enumerate(combos[:count]):
        name, cat, sid, cost, price, base, case, shelf_life = prod
        store_factor = rng.uniform(0.5, 1.6) * (1.4 if region in ("DOWNTOWN", "AIRPORT") and cat in ("BEVERAGES", "SNACKS") else 1.0)
        mean = base * store_factor
        trend = rng.uniform(-0.004, 0.006)
        history = []
        for back in range(HISTORY_DAYS, 0, -1):
            day = today - timedelta(days=back)
            mu = mean * DOW_PATTERN[day.weekday()] * (1 + trend * (HISTORY_DAYS - back))
            history.append(max(0, int(round(rng.gauss(mu, math.sqrt(mu) * rng.uniform(1.0, 1.6))))))
        abc = "A" if mean * price > 40 else ("B" if mean * price > 15 else "C")
        lt = sup[sid]["lead_time_days_mean"]
        scenario = rng.choices(["HEALTHY", "LOW", "CRITICAL", "OVERSTOCK"], weights=[55, 20, 15, 10], k=1)[0]
        days_cover = {"HEALTHY": rng.uniform(lt + 3, lt + 10), "LOW": rng.uniform(lt * 0.8, lt + 1.5),
                      "CRITICAL": rng.uniform(0, lt * 0.5), "OVERSTOCK": rng.uniform(25, 60)}[scenario]
        if shelf_life and scenario == "OVERSTOCK":
            days_cover = min(days_cover, shelf_life * 1.3)
        on_hand = int(round(mean * days_cover))
        capacity = max(int(round(mean * (lt + sup[sid]["order_cycle_days"]) * 2.2)), case * 3, on_hand)
        on_order = []
        if scenario in ("HEALTHY", "LOW") and rng.random() < 0.45:
            qty = case * rng.randint(1, 6)
            on_order.append({"po_id": f"PO-{rng.randint(100000, 999999)}", "quantity": qty,
                             "eta": (today + timedelta(days=rng.randint(1, max(1, lt)))).isoformat()})
        promos = []
        if rng.random() < 0.18:
            ps = today + timedelta(days=rng.randint(1, 10))
            promos.append({"promo_id": f"PRM-{rng.randint(1000, 9999)}", "start": ps.isoformat(),
                           "end": (ps + timedelta(days=rng.choice([3, 7]))).isoformat(),
                           "uplift_pct": rng.choice([20, 35, 50, 80])})
        positions.append({
            "position_id": f"POS-{i + 1:05d}",
            "store_id": store_id,
            "region": region,
            "sku": f"SKU-{PRODUCTS.index(prod) + 1:04d}",
            "product_name": name,
            "category": cat,
            "supplier_id": sid,
            "abc_class": abc,
            "service_level_target": {"A": 0.98, "B": 0.95, "C": 0.90}[abc],
            "on_hand": on_hand,
            "reserved": rng.randint(0, max(0, int(mean * 0.3))) if rng.random() < 0.3 else 0,
            "backorders": 0 if scenario != "CRITICAL" or rng.random() > 0.3 else rng.randint(1, 5),
            "on_order": on_order,
            "shelf_capacity": capacity,
            "case_pack": case,
            "moq_units": case * rng.choice([1, 1, 2]),
            "unit_cost": str(dec(cost * rng.uniform(0.97, 1.03))),
            "unit_price": str(dec(price)),
            "holding_cost_rate_annual": round(rng.uniform(0.18, 0.30), 3),
            "ordering_cost": str(dec(rng.uniform(8, 25))),
            "shelf_life_days": shelf_life,
            "shrink_rate": round(rng.uniform(0.002, 0.03 if shelf_life else 0.008), 4),
            "last_cycle_count": (today - timedelta(days=rng.randint(1, 45))).isoformat(),
            "daily_sales_history": history,
            "promotions": promos,
            "synthetic_scenario": scenario,
        })
    return {"suppliers": suppliers, "positions": positions}


def validate(body: dict[str, Any]) -> None:
    ids = set()
    for p in body["positions"]:
        if p["position_id"] in ids:
            raise AssertionError("duplicate position")
        ids.add(p["position_id"])
        if len(p["daily_sales_history"]) != HISTORY_DAYS or p["on_hand"] < 0:
            raise AssertionError(f"{p['position_id']}: bad history or stock")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    if count > len(STORES) * len(PRODUCTS):
        raise ValueError(f"at most {len(STORES) * len(PRODUCTS)} unique store x SKU positions")
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "store_inventory_positions", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["positions"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "history_days": HISTORY_DAYS, "history_end_date": (anchor.date() - timedelta(days=1)).isoformat(),
                         "currency": "USD"}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    sc: dict[str, int] = {}
    for p in payload["positions"]:
        sc[p["synthetic_scenario"]] = sc.get(p["synthetic_scenario"], 0) + 1
    return [f"scenarios: {dict(sorted(sc.items()))}"]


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
