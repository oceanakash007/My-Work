#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``household_pantry_inventory.json`` for the Pantry Expiry & Meal
Planner.

Sections
--------
* ``ingredients``: canonical ingredient catalog (about 45 entries). Each has a
  unit, category, default storage, sealed and opened shelf life, use-by vs
  best-before semantics, freezability, allergens, price per unit, and
  nutrition per unit.
* ``recipes``: 40 recipes with meal type, servings, prep time, diet tags,
  allergens, calories per serving, and ingredient quantities (optional ones
  flagged).
* ``pantry_items``: 500 stock lots across about 60 households. Each has
  quantity remaining, storage location, purchase/opened/frozen dates, use-by
  or best-before date, and price paid.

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
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "household_pantry_inventory.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 12_2026
SCHEMA_VERSION = "1.0.0"

# key, name, unit, category, storage, sealed shelf days, opened shelf days, date_type, freezable, allergens,
# price per unit (USD), kcal per unit, typical pack size
INGREDIENTS = [
    ("chicken_breast", "Chicken breast", "g", "MEAT", "FRIDGE", 3, 2, "USE_BY", True, [], 0.011, 1.65, 500),
    ("ground_beef", "Ground beef", "g", "MEAT", "FRIDGE", 3, 1, "USE_BY", True, [], 0.012, 2.5, 500),
    ("salmon_fillet", "Salmon fillet", "g", "SEAFOOD", "FRIDGE", 2, 1, "USE_BY", True, ["FISH"], 0.026, 2.08, 300),
    ("eggs", "Eggs", "pcs", "DAIRY_EGGS", "FRIDGE", 28, 28, "BEST_BEFORE", False, ["EGG"], 0.33, 72, 12),
    ("milk", "Milk", "ml", "DAIRY_EGGS", "FRIDGE", 10, 7, "USE_BY", True, ["DAIRY"], 0.0011, 0.64, 1890),
    ("greek_yogurt", "Greek yogurt", "g", "DAIRY_EGGS", "FRIDGE", 21, 5, "USE_BY", False, ["DAIRY"], 0.0065, 0.97, 900),
    ("cheddar", "Cheddar cheese", "g", "DAIRY_EGGS", "FRIDGE", 60, 21, "BEST_BEFORE", True, ["DAIRY"], 0.018, 4.03, 227),
    ("butter", "Butter", "g", "DAIRY_EGGS", "FRIDGE", 90, 30, "BEST_BEFORE", True, ["DAIRY"], 0.011, 7.17, 454),
    ("spinach", "Baby spinach", "g", "PRODUCE", "FRIDGE", 6, 3, "USE_BY", False, [], 0.022, 0.23, 142),
    ("tomato", "Tomatoes", "pcs", "PRODUCE", "PANTRY", 7, 7, "BEST_BEFORE", False, [], 0.55, 22, 6),
    ("onion", "Onions", "pcs", "PRODUCE", "PANTRY", 30, 7, "BEST_BEFORE", False, [], 0.45, 44, 5),
    ("garlic", "Garlic", "pcs", "PRODUCE", "PANTRY", 60, 10, "BEST_BEFORE", False, [], 0.15, 4, 10),
    ("bell_pepper", "Bell pepper", "pcs", "PRODUCE", "FRIDGE", 10, 4, "BEST_BEFORE", True, [], 1.10, 31, 3),
    ("broccoli", "Broccoli", "g", "PRODUCE", "FRIDGE", 7, 4, "BEST_BEFORE", True, [], 0.006, 0.34, 400),
    ("carrot", "Carrots", "g", "PRODUCE", "FRIDGE", 25, 25, "BEST_BEFORE", True, [], 0.003, 0.41, 900),
    ("potato", "Potatoes", "g", "PRODUCE", "PANTRY", 35, 35, "BEST_BEFORE", False, [], 0.0022, 0.77, 2270),
    ("mushroom", "Mushrooms", "g", "PRODUCE", "FRIDGE", 6, 3, "BEST_BEFORE", True, [], 0.011, 0.22, 227),
    ("banana", "Bananas", "pcs", "PRODUCE", "PANTRY", 6, 6, "BEST_BEFORE", True, [], 0.25, 105, 6),
    ("avocado", "Avocado", "pcs", "PRODUCE", "PANTRY", 5, 1, "BEST_BEFORE", False, [], 1.25, 240, 4),
    ("lemon", "Lemon", "pcs", "PRODUCE", "FRIDGE", 21, 7, "BEST_BEFORE", True, [], 0.65, 17, 4),
    ("berries", "Mixed berries", "g", "PRODUCE", "FRIDGE", 5, 3, "USE_BY", True, [], 0.024, 0.57, 340),
    ("herbs_cilantro", "Fresh cilantro", "g", "PRODUCE", "FRIDGE", 7, 4, "BEST_BEFORE", True, [], 0.035, 0.23, 30),
    ("bread", "Sandwich bread", "g", "BAKERY", "PANTRY", 7, 5, "BEST_BEFORE", True, ["GLUTEN"], 0.0055, 2.65, 680),
    ("tortilla", "Flour tortillas", "pcs", "BAKERY", "PANTRY", 21, 10, "BEST_BEFORE", True, ["GLUTEN"], 0.33, 140, 10),
    ("pasta", "Dry pasta", "g", "PANTRY_STAPLE", "PANTRY", 540, 365, "BEST_BEFORE", False, ["GLUTEN"], 0.0035, 3.71, 454),
    ("rice", "Rice", "g", "PANTRY_STAPLE", "PANTRY", 720, 365, "BEST_BEFORE", False, [], 0.0028, 3.65, 907),
    ("oats", "Rolled oats", "g", "PANTRY_STAPLE", "PANTRY", 365, 180, "BEST_BEFORE", False, [], 0.0045, 3.89, 1000),
    ("canned_tomato", "Canned tomatoes", "g", "PANTRY_STAPLE", "PANTRY", 730, 5, "BEST_BEFORE", True, [], 0.0042, 0.32, 794),
    ("black_beans", "Black beans (canned)", "g", "PANTRY_STAPLE", "PANTRY", 730, 4, "BEST_BEFORE", True, [], 0.0035, 0.91, 439),
    ("chickpeas", "Chickpeas (canned)", "g", "PANTRY_STAPLE", "PANTRY", 730, 4, "BEST_BEFORE", True, [], 0.0036, 1.39, 439),
    ("coconut_milk", "Coconut milk", "ml", "PANTRY_STAPLE", "PANTRY", 540, 4, "BEST_BEFORE", True, [], 0.0058, 1.97, 400),
    ("peanut_butter", "Peanut butter", "g", "PANTRY_STAPLE", "PANTRY", 270, 90, "BEST_BEFORE", False, ["PEANUT"], 0.009, 5.88, 454),
    ("olive_oil", "Olive oil", "ml", "PANTRY_STAPLE", "PANTRY", 540, 180, "BEST_BEFORE", False, [], 0.016, 8.84, 500),
    ("soy_sauce", "Soy sauce", "ml", "PANTRY_STAPLE", "PANTRY", 730, 365, "BEST_BEFORE", False, ["SOY", "GLUTEN"], 0.012, 0.53, 296),
    ("tofu", "Firm tofu", "g", "PROTEIN_ALT", "FRIDGE", 30, 4, "USE_BY", True, ["SOY"], 0.0078, 1.44, 396),
    ("lentils", "Red lentils", "g", "PANTRY_STAPLE", "PANTRY", 540, 365, "BEST_BEFORE", False, [], 0.0044, 3.58, 907),
    ("frozen_peas", "Frozen peas", "g", "FROZEN", "FREEZER", 365, 90, "BEST_BEFORE", True, [], 0.005, 0.81, 454),
    ("cream", "Heavy cream", "ml", "DAIRY_EGGS", "FRIDGE", 14, 5, "USE_BY", True, ["DAIRY"], 0.0085, 3.4, 473),
    ("parmesan", "Parmesan", "g", "DAIRY_EGGS", "FRIDGE", 120, 30, "BEST_BEFORE", True, ["DAIRY"], 0.035, 4.31, 200),
    ("ham", "Sliced ham", "g", "MEAT", "FRIDGE", 10, 4, "USE_BY", True, [], 0.022, 1.45, 255),
    ("shrimp", "Shrimp", "g", "SEAFOOD", "FREEZER", 180, 1, "USE_BY", True, ["SHELLFISH"], 0.028, 0.99, 454),
    ("cucumber", "Cucumber", "pcs", "PRODUCE", "FRIDGE", 8, 3, "BEST_BEFORE", False, [], 0.8, 45, 2),
    ("apple", "Apples", "pcs", "PRODUCE", "FRIDGE", 30, 30, "BEST_BEFORE", False, [], 0.6, 95, 6),
    ("almonds", "Almonds", "g", "PANTRY_STAPLE", "PANTRY", 365, 180, "BEST_BEFORE", False, ["TREE_NUT"], 0.022, 5.79, 340),
    ("feta", "Feta cheese", "g", "DAIRY_EGGS", "FRIDGE", 45, 7, "USE_BY", True, ["DAIRY"], 0.024, 2.64, 200),
]

# name, meal type, servings, prep minutes, diet tags, kcal/serving, [(ingredient, qty, optional)]
RECIPES = [
    ("Spinach & Cheddar Omelette", "BREAKFAST", 2, 15, ["VEGETARIAN", "GLUTEN_FREE"], 380, [("eggs", 4, False), ("spinach", 60, False), ("cheddar", 50, False), ("butter", 10, False), ("tomato", 1, True)]),
    ("Overnight Oats with Berries", "BREAKFAST", 2, 10, ["VEGETARIAN"], 360, [("oats", 100, False), ("milk", 250, False), ("greek_yogurt", 100, False), ("berries", 120, False)]),
    ("Banana Peanut Butter Toast", "BREAKFAST", 2, 8, ["VEGETARIAN", "VEGAN", "DAIRY_FREE"], 410, [("bread", 120, False), ("banana", 2, False), ("peanut_butter", 40, False)]),
    ("Avocado Egg Toast", "BREAKFAST", 2, 12, ["VEGETARIAN", "DAIRY_FREE"], 430, [("bread", 120, False), ("avocado", 1, False), ("eggs", 2, False), ("lemon", 1, True)]),
    ("Yogurt Parfait", "BREAKFAST", 2, 5, ["VEGETARIAN", "GLUTEN_FREE"], 290, [("greek_yogurt", 300, False), ("berries", 150, False), ("almonds", 30, True)]),
    ("Ham & Cheese Scramble", "BREAKFAST", 2, 12, ["GLUTEN_FREE"], 420, [("eggs", 4, False), ("ham", 100, False), ("cheddar", 40, False), ("milk", 50, True)]),
    ("Chicken Stir-Fry with Rice", "DINNER", 4, 30, ["DAIRY_FREE"], 540, [("chicken_breast", 500, False), ("bell_pepper", 2, False), ("broccoli", 250, False), ("soy_sauce", 45, False), ("garlic", 3, False), ("rice", 300, False), ("olive_oil", 20, False)]),
    ("Beef Tacos", "DINNER", 4, 25, ["DAIRY_FREE"], 610, [("ground_beef", 450, False), ("tortilla", 8, False), ("onion", 1, False), ("tomato", 2, False), ("herbs_cilantro", 15, True), ("avocado", 1, True)]),
    ("Creamy Mushroom Pasta", "DINNER", 4, 25, ["VEGETARIAN"], 620, [("pasta", 400, False), ("mushroom", 300, False), ("cream", 200, False), ("garlic", 2, False), ("parmesan", 50, False), ("spinach", 80, True)]),
    ("Lemon Garlic Salmon & Potatoes", "DINNER", 2, 35, ["GLUTEN_FREE", "DAIRY_FREE"], 590, [("salmon_fillet", 300, False), ("potato", 500, False), ("lemon", 1, False), ("garlic", 2, False), ("olive_oil", 25, False)]),
    ("Chickpea Coconut Curry", "DINNER", 4, 30, ["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"], 480, [("chickpeas", 439, False), ("coconut_milk", 400, False), ("canned_tomato", 400, False), ("onion", 1, False), ("garlic", 3, False), ("spinach", 100, True), ("rice", 300, False)]),
    ("Red Lentil Dal", "DINNER", 4, 35, ["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"], 420, [("lentils", 300, False), ("canned_tomato", 400, False), ("onion", 1, False), ("garlic", 3, False), ("coconut_milk", 200, True)]),
    ("Black Bean Burrito Bowls", "LUNCH", 4, 20, ["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"], 520, [("black_beans", 439, False), ("rice", 250, False), ("bell_pepper", 1, False), ("tomato", 2, False), ("avocado", 1, False), ("herbs_cilantro", 15, True), ("lemon", 1, True)]),
    ("Chicken Caesar Wraps", "LUNCH", 4, 20, [], 560, [("chicken_breast", 400, False), ("tortilla", 4, False), ("parmesan", 40, False), ("lemon", 1, False), ("greek_yogurt", 80, False)]),
    ("Greek Salad with Feta", "LUNCH", 2, 15, ["VEGETARIAN", "GLUTEN_FREE"], 340, [("cucumber", 1, False), ("tomato", 2, False), ("feta", 100, False), ("onion", 1, True), ("olive_oil", 20, False), ("lemon", 1, True)]),
    ("Tofu Veggie Stir-Fry", "DINNER", 3, 25, ["VEGAN", "VEGETARIAN", "DAIRY_FREE"], 450, [("tofu", 396, False), ("broccoli", 250, False), ("carrot", 150, False), ("soy_sauce", 40, False), ("garlic", 2, False), ("rice", 250, False)]),
    ("Shrimp Fried Rice", "DINNER", 4, 25, ["DAIRY_FREE"], 520, [("shrimp", 300, False), ("rice", 300, False), ("eggs", 2, False), ("frozen_peas", 150, False), ("carrot", 100, False), ("soy_sauce", 40, False)]),
    ("Tomato Basil Pasta", "DINNER", 4, 20, ["VEGETARIAN", "VEGAN", "DAIRY_FREE"], 480, [("pasta", 400, False), ("canned_tomato", 794, False), ("garlic", 3, False), ("olive_oil", 30, False), ("onion", 1, True)]),
    ("Ham & Cheese Toastie", "LUNCH", 2, 10, [], 520, [("bread", 160, False), ("ham", 100, False), ("cheddar", 60, False), ("butter", 15, False)]),
    ("Loaded Baked Potatoes", "DINNER", 4, 60, ["VEGETARIAN", "GLUTEN_FREE"], 470, [("potato", 900, False), ("cheddar", 120, False), ("greek_yogurt", 150, False), ("broccoli", 200, True)]),
    ("Chicken & Vegetable Soup", "DINNER", 6, 50, ["DAIRY_FREE", "GLUTEN_FREE"], 290, [("chicken_breast", 450, False), ("carrot", 250, False), ("onion", 1, False), ("potato", 400, False), ("frozen_peas", 150, True), ("garlic", 2, False)]),
    ("Spinach Mushroom Frittata", "BREAKFAST", 4, 30, ["VEGETARIAN", "GLUTEN_FREE"], 300, [("eggs", 8, False), ("spinach", 100, False), ("mushroom", 150, False), ("feta", 80, True), ("milk", 100, False)]),
    ("Beef & Broccoli", "DINNER", 4, 25, ["DAIRY_FREE"], 560, [("ground_beef", 450, False), ("broccoli", 400, False), ("soy_sauce", 50, False), ("garlic", 3, False), ("rice", 300, False)]),
    ("Apple Cinnamon Oatmeal", "BREAKFAST", 2, 12, ["VEGETARIAN", "VEGAN", "DAIRY_FREE"], 320, [("oats", 100, False), ("apple", 1, False), ("almonds", 25, True)]),
    ("Pea & Ham Pasta", "DINNER", 4, 20, [], 590, [("pasta", 400, False), ("ham", 150, False), ("frozen_peas", 200, False), ("cream", 150, False), ("parmesan", 40, True)]),
    ("Veggie Quesadillas", "LUNCH", 2, 15, ["VEGETARIAN"], 540, [("tortilla", 4, False), ("cheddar", 120, False), ("bell_pepper", 1, False), ("black_beans", 200, True), ("onion", 1, True)]),
    ("Salmon Rice Bowls", "LUNCH", 2, 25, ["DAIRY_FREE"], 560, [("salmon_fillet", 250, False), ("rice", 200, False), ("cucumber", 1, False), ("avocado", 1, False), ("soy_sauce", 30, False)]),
    ("Berry Banana Smoothie", "BREAKFAST", 2, 5, ["VEGETARIAN", "GLUTEN_FREE"], 260, [("banana", 2, False), ("berries", 150, False), ("milk", 300, False), ("greek_yogurt", 100, True)]),
    ("Garlic Butter Shrimp Pasta", "DINNER", 4, 25, [], 610, [("shrimp", 400, False), ("pasta", 400, False), ("butter", 50, False), ("garlic", 4, False), ("lemon", 1, False), ("parmesan", 30, True)]),
    ("Carrot Lentil Soup", "LUNCH", 4, 40, ["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"], 310, [("lentils", 200, False), ("carrot", 400, False), ("onion", 1, False), ("garlic", 2, False), ("coconut_milk", 150, True)]),
    ("Egg Fried Rice", "LUNCH", 2, 15, ["VEGETARIAN", "DAIRY_FREE"], 450, [("rice", 200, False), ("eggs", 3, False), ("frozen_peas", 100, False), ("soy_sauce", 25, False), ("onion", 1, True)]),
    ("Tuna-free Chickpea Salad Sandwich", "LUNCH", 2, 10, ["VEGAN", "VEGETARIAN", "DAIRY_FREE"], 430, [("chickpeas", 300, False), ("bread", 160, False), ("lemon", 1, False), ("cucumber", 1, True)]),
    ("Stuffed Bell Peppers", "DINNER", 4, 50, ["GLUTEN_FREE"], 500, [("bell_pepper", 4, False), ("ground_beef", 400, False), ("rice", 150, False), ("canned_tomato", 400, False), ("cheddar", 80, True)]),
    ("Mushroom Risotto", "DINNER", 4, 45, ["VEGETARIAN", "GLUTEN_FREE"], 540, [("rice", 320, False), ("mushroom", 300, False), ("onion", 1, False), ("butter", 40, False), ("parmesan", 60, False)]),
    ("Peanut Noodle Bowl", "LUNCH", 2, 20, ["VEGETARIAN", "VEGAN", "DAIRY_FREE"], 590, [("pasta", 200, False), ("peanut_butter", 60, False), ("soy_sauce", 30, False), ("carrot", 100, False), ("cucumber", 1, True)]),
    ("Potato Leek-less Soup", "DINNER", 4, 40, ["VEGETARIAN", "GLUTEN_FREE"], 330, [("potato", 800, False), ("onion", 2, False), ("cream", 150, False), ("butter", 30, False)]),
    ("Chicken Burrito Bowls", "DINNER", 4, 30, ["GLUTEN_FREE", "DAIRY_FREE"], 600, [("chicken_breast", 450, False), ("rice", 250, False), ("black_beans", 439, False), ("tomato", 2, False), ("lemon", 1, True), ("herbs_cilantro", 15, True)]),
    ("French Toast", "BREAKFAST", 2, 15, ["VEGETARIAN"], 450, [("bread", 160, False), ("eggs", 3, False), ("milk", 150, False), ("butter", 20, False), ("berries", 100, True)]),
    ("Caprese-style Tomato Salad", "LUNCH", 2, 10, ["VEGETARIAN", "GLUTEN_FREE"], 280, [("tomato", 4, False), ("feta", 80, False), ("olive_oil", 20, False), ("herbs_cilantro", 10, True)]),
    ("Vegetable Pasta Primavera", "DINNER", 4, 30, ["VEGETARIAN"], 520, [("pasta", 400, False), ("broccoli", 200, False), ("bell_pepper", 1, False), ("carrot", 150, False), ("parmesan", 40, False), ("olive_oil", 30, False)]),
]


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    ing_rows = []
    for key, name, unit, cat, storage, sealed, opened, dtype, freezable, allergens, price, kcal, pack in INGREDIENTS:
        ing_rows.append({"ingredient": key, "name": name, "unit": unit, "category": cat, "default_storage": storage,
                         "sealed_shelf_days": sealed, "opened_shelf_days": opened, "date_type": dtype,
                         "freezable": freezable, "frozen_shelf_days": 120 if freezable else None,
                         "thawed_shelf_days": 1 if dtype == "USE_BY" else 3,
                         "allergens": allergens, "price_per_unit": str(dec(price, "0.0001")),
                         "kcal_per_unit": kcal, "typical_pack_size": pack})
    allergen_map = {i[0]: set(i[9]) for i in INGREDIENTS}
    recipes = []
    for idx, (name, meal, servings, prep, tags, kcal, ings) in enumerate(RECIPES, start=1):
        allergens = sorted(set().union(*[allergen_map[i] for i, _, opt in ings if not opt]))
        recipes.append({"recipe_id": f"RCP-{idx:03d}", "name": name, "meal_type": meal, "servings": servings,
                        "prep_minutes": prep, "diet_tags": tags, "allergens": allergens, "kcal_per_serving": kcal,
                        "ingredients": [{"ingredient": i, "quantity": q, "optional": opt} for i, q, opt in ings]})
    households = [f"HH-{hashlib.sha256(f'{seed}|hh|{i}'.encode()).hexdigest()[:8].upper()}" for i in range(60)]
    items = []
    for n in range(count):
        hh = rng.choice(households)
        key, name, unit, cat, storage, sealed, opened_days, dtype, freezable, allergens, price, kcal, pack = rng.choice(INGREDIENTS)
        purchased = today - timedelta(days=rng.randint(0, max(1, min(sealed + 3, 60))))
        loc = storage
        frozen_at = None
        if freezable and storage == "FRIDGE" and rng.random() < 0.12:
            loc = "FREEZER"
            frozen_at = purchased + timedelta(days=rng.randint(0, 1))
        is_opened = rng.random() < 0.45 and cat not in ("PRODUCE",)
        opened_at = purchased + timedelta(days=rng.randint(0, 3)) if is_opened else None
        if opened_at and opened_at > today:
            opened_at = today
        printed = purchased + timedelta(days=sealed + rng.randint(-1, 2))
        frac = rng.uniform(0.25, 1.0) if is_opened else 1.0
        qty = round(pack * frac) if unit == "pcs" else round(pack * frac, 1)
        qty = max(1, qty) if unit == "pcs" else max(1.0, qty)
        items.append({
            "item_id": f"PI-{n + 1:05d}",
            "household_id": hh,
            "ingredient": key,
            "display_name": name,
            "brand": rng.choice(["Store brand", "Harvest Basket", "Green Valley", "Morning Dew", "Hillside"]),
            "quantity": qty,
            "unit": unit,
            "storage": loc,
            "purchased_at": purchased.isoformat(),
            "opened_at": opened_at.isoformat() if opened_at else None,
            "frozen_at": frozen_at.isoformat() if frozen_at else None,
            "printed_date": printed.isoformat(),
            "date_type": dtype,
            "price_paid": str(dec(price * pack * rng.uniform(0.9, 1.15))),
            "pack_size": pack,
        })
    return {"ingredients": ing_rows, "recipes": recipes, "pantry_items": items}


def validate(body: dict[str, Any]) -> None:
    keys = {i["ingredient"] for i in body["ingredients"]}
    for r in body["recipes"]:
        for ing in r["ingredients"]:
            if ing["ingredient"] not in keys:
                raise AssertionError(f"{r['recipe_id']}: unknown ingredient {ing['ingredient']}")
    ids = set()
    for it in body["pantry_items"]:
        if it["item_id"] in ids:
            raise AssertionError("duplicate item id")
        ids.add(it["item_id"])
        if it["ingredient"] not in keys or it["quantity"] <= 0:
            raise AssertionError(f"{it['item_id']}: invalid ingredient or quantity")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "household_pantry_inventory", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["pantry_items"]), "recipe_count": len(body["recipes"]),
                         "ingredient_count": len(body["ingredients"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "food_safety_note": "USE_BY dates are safety limits; BEST_BEFORE dates are quality guidance."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    st: dict[str, int] = {}
    for i in payload["pantry_items"]:
        st[i["storage"]] = st.get(i["storage"], 0) + 1
    return [f"households: {len({i['household_id'] for i in payload['pantry_items']})}", f"storage: {st}"]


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
