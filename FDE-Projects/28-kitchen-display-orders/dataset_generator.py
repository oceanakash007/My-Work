#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``kitchen_orders.json`` for the Restaurant Kitchen Order
Orchestration service.

Sections
--------
* ``restaurant``: a fictional 280-seat brasserie (Juniper & Ash Brasserie) in
  the America/Chicago time zone, the service date, the snapshot time
  (``as_of``, 19:45 local during the dinner rush), the local service periods
  (LUNCH, AFTERNOON, DINNER), ticket-time standards per period and course,
  expo assembly times, the pickup pack buffer, the courier hand-off lead and
  the delivery grace period.
* ``stations``: GRILL (positions), FRY (baskets, shared oil), SAUTE (burners),
  COLD and PASTRY (cooks) and EXPO (expediters), with staffed capacity per
  service period and the allergens each station can cross-contact.
* ``modifiers``: temperatures, preparation changes, removals and add-ons with
  upcharges, added allergens and extra ingredients.
* ``menu_items``: 30 items with station routing, course type, price, the
  chef's prep-time standard (median and p90 minutes), batchable flag and
  batch size, recipe allergens (FDA major allergens), allergens removable by
  a modifier, allowed modifiers and ingredient usage per portion.
* ``ingredients``: opening stock for the day.
* ``prep_history``: about 5,000 observed cook times from the previous 28
  services (one new dessert has none, a recently added main very few).
* ``tickets``: 500 tickets from 11:00 local to the snapshot, with channel
  (DINE_IN, PICKUP, DELIVERY), table and covers, declared allergies, lines
  with course, seat and modifiers, the POS pickup quote or courier ETA, and
  per-course fire and bump (expo completion) timestamps. Bump times are the
  actual completion times; courses still cooking at the snapshot have no bump.

How the actual kitchen is simulated
-----------------------------------
Every station is a set of parallel slots with interval bookings, with slots
above the staffed capacity blocked per period. Cooks stagger each course so
items finish together using their own sense of each dish (the true median),
while each cook time is drawn from a log-normal around the true median, with
modifier effects and a slowdown when the station is busy. Expo assembly
follows on the expediter slots. Stock is decremented at order entry and a
guest switches dish when an item is out (three proteins are stocked short so
they are 86'd before the snapshot).

Ground truth (never read by the service)
----------------------------------------
* ``synthetic_scenario`` per ticket: NORMAL, REFIRE (an item was remade) or
  STATION_DISRUPTION (a course overlapped a fryer oil change at lunch or a
  grill cook pulled off the line at dinner).
* ``synthetic_allergy_conflict``: an item on the ticket contains a declared
  allergen that no applied modifier removes.
* per course still cooking at the snapshot: ``synthetic_completion_at`` (the
  future bump time) and ``synthetic_will_be_late`` (bump after the course's
  due time).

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
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
import heapq
import statistics
from zoneinfo import ZoneInfo

DATASET_FILENAME = "kitchen_orders.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 28_2026
SCHEMA_VERSION = "1.0.0"

TZ_NAME = "America/Chicago"
RESTAURANT_NAME = "Juniper & Ash Brasserie"
PERIODS = [("LUNCH", "11:00", "14:30"), ("AFTERNOON", "14:30", "17:00"), ("DINNER", "17:00", "22:00")]
SNAPSHOT_LOCAL = (19, 45)
STANDARDS = {"LUNCH": {"APPETIZER": 10, "MAIN": 15, "DESSERT": 8},
             "AFTERNOON": {"APPETIZER": 10, "MAIN": 16, "DESSERT": 8},
             "DINNER": {"APPETIZER": 12, "MAIN": 20, "DESSERT": 10}}
EXPO_BASE_S = 45
EXPO_PER_PORTION_S = 12
PICKUP_BUFFER_MIN = 3
COURIER_HANDOFF_MIN = 2
DELIVERY_GRACE_MIN = 3
PROMISE_ROUNDING_MIN = 5
LEGACY_PICKUP_QUOTE_MIN = {"LUNCH": 15, "AFTERNOON": 15, "DINNER": 20}
BATCH_WINDOW_S = 120
COURSE_LABEL = {1: "APPETIZER", 2: "MAIN", 3: "DESSERT"}
COURSE_OF = {"APPETIZER": 1, "MAIN": 2, "DESSERT": 3}

# station, name, unit, capacity by period, cross-contact allergens
STATIONS = [
    ("GRILL", "Grill and plancha", "positions", {"LUNCH": 18, "AFTERNOON": 6, "DINNER": 24}, []),
    ("FRY", "Fry station (shared oil)", "baskets", {"LUNCH": 8, "AFTERNOON": 4, "DINNER": 10},
     ["WHEAT", "MILK", "EGG", "FISH", "SHELLFISH"]),
    ("SAUTE", "Saute", "burners", {"LUNCH": 10, "AFTERNOON": 4, "DINNER": 14}, []),
    ("COLD", "Garde manger", "cooks", {"LUNCH": 4, "AFTERNOON": 2, "DINNER": 5}, []),
    ("PASTRY", "Pastry", "cooks", {"LUNCH": 2, "AFTERNOON": 1, "DINNER": 3}, []),
    ("EXPO", "Expo pass", "expediters", {"LUNCH": 3, "AFTERNOON": 2, "DINNER": 4}, []),
]
# (station, first slot, slots, local start, local end): the true kitchen loses capacity here
DISRUPTIONS = [("FRY", 0, 4, (12, 10), (12, 40)), ("GRILL", 0, 9, (18, 35), (19, 5))]

# code, label, kind, upcharge, added allergens, ingredients, true time factor
MODIFIERS = [
    ("RARE", "Rare", "TEMP", "0.00", [], [], 0.82),
    ("MEDIUM_RARE", "Medium rare", "TEMP", "0.00", [], [], 1.0),
    ("MEDIUM", "Medium", "TEMP", "0.00", [], [], 1.12),
    ("MEDIUM_WELL", "Medium well", "TEMP", "0.00", [], [], 1.28),
    ("WELL_DONE", "Well done", "TEMP", "0.00", [], [], 1.5),
    ("EXTRA_CRISPY", "Extra crispy", "PREP", "0.00", [], [], 1.22),
    ("SAUCE_ON_SIDE", "Sauce on the side", "PREP", "0.00", [], [], 1.0),
    ("GLUTEN_FREE_BUN", "Gluten-free, sesame-free bun", "PREP", "2.00", [], [("ING-GF-BUN", "1")], 1.06),
    ("GLUTEN_FREE_PASTA", "Gluten-free pasta in a separate pot", "PREP", "3.00", [], [("ING-GF-PASTA", "0.120")], 1.18),
    ("NO_BUTTER", "No butter (finished with oil)", "REMOVE", "0.00", [], [], 1.04),
    ("NO_CHEESE", "No cheese", "REMOVE", "0.00", [], [], 0.98),
    ("NO_NUTS", "No nuts", "REMOVE", "0.00", [], [], 1.0),
    ("NO_CROUTONS", "No croutons", "REMOVE", "0.00", [], [], 1.0),
    ("NO_SESAME", "No sesame", "REMOVE", "0.00", [], [], 1.0),
    ("NO_AIOLI", "No aioli or tartar sauce", "REMOVE", "0.00", [], [], 1.0),
    ("NO_BREAD", "No bread or crostini", "REMOVE", "0.00", [], [], 0.97),
    ("NO_SAUCE", "No sauce or glaze", "REMOVE", "0.00", [], [], 0.97),
    ("ADD_BACON", "Add bacon", "ADD", "3.00", [], [("ING-BACON", "0.040")], 1.08),
    ("ADD_EGG", "Add a fried egg", "ADD", "2.00", ["EGG"], [("ING-EGG", "1")], 1.07),
    ("ADD_CHICKEN", "Add grilled chicken", "ADD", "6.00", [], [("ING-CHICKEN-BREAST", "1")], 1.12),
    ("ADD_SHRIMP", "Add shrimp", "ADD", "8.00", ["SHELLFISH"], [("ING-SHRIMP", "0.100")], 1.10),
]
MOD_BY_CODE = {m[0]: m for m in MODIFIERS}
TEMPS_BEEF = ["RARE", "MEDIUM_RARE", "MEDIUM", "MEDIUM_WELL", "WELL_DONE"]
TEMPS_PORK = ["MEDIUM_RARE", "MEDIUM", "MEDIUM_WELL", "WELL_DONE"]
TEMP_WEIGHTS = {"RARE": 8, "MEDIUM_RARE": 35, "MEDIUM": 30, "MEDIUM_WELL": 17, "WELL_DONE": 10}

# id, name, station, course type, price, spec median min, spec p90 min, batchable, max batch, allergens,
# removable {allergen: modifier}, allowed modifiers, ingredients, popularity, history mode
MENU = [
    ("MI-RIBEYE", "14 oz Ribeye", "GRILL", "MAIN", "52.00", 14, 19, False, 1, ["MILK"], {"MILK": "NO_BUTTER"},
     TEMPS_BEEF + ["SAUCE_ON_SIDE", "NO_BUTTER"], [("ING-RIBEYE", "1"), ("ING-BUTTER", "0.030"), ("ING-POTATO", "0.250")], 7, "FULL"),
    ("MI-BURGER", "Brasserie Burger", "GRILL", "MAIN", "21.00", 10, 13, False, 1, ["WHEAT", "MILK", "EGG", "SESAME"],
     {"WHEAT": "GLUTEN_FREE_BUN", "SESAME": "GLUTEN_FREE_BUN", "MILK": "NO_CHEESE", "EGG": "NO_AIOLI"},
     TEMPS_BEEF + ["ADD_BACON", "ADD_EGG", "NO_CHEESE", "GLUTEN_FREE_BUN", "NO_AIOLI"],
     [("ING-BEEF-PATTY", "1"), ("ING-BUN", "1"), ("ING-CHEDDAR", "0.040")], 12, "FULL"),
    ("MI-SALMON", "Grilled Salmon", "GRILL", "MAIN", "34.00", 11, 14, False, 1, ["FISH", "MILK"], {"MILK": "NO_BUTTER"},
     ["SAUCE_ON_SIDE", "NO_BUTTER"], [("ING-SALMON", "0.180"), ("ING-BUTTER", "0.020")], 7, "FULL"),
    ("MI-CHICKEN", "Grilled Half Chicken", "GRILL", "MAIN", "28.00", 18, 23, False, 1, [], {},
     ["SAUCE_ON_SIDE"], [("ING-CHICKEN-HALF", "1")], 5, "FULL"),
    ("MI-PORK", "Double-Cut Pork Chop", "GRILL", "MAIN", "36.00", 15, 19, False, 1, [], {},
     TEMPS_PORK + ["SAUCE_ON_SIDE"], [("ING-PORK-CHOP", "1")], 4, "FULL"),
    ("MI-SHRIMP-SKEWER", "Grilled Shrimp Skewers", "GRILL", "APPETIZER", "17.00", 7, 9, False, 1, ["SHELLFISH"], {},
     ["SAUCE_ON_SIDE"], [("ING-SHRIMP", "0.150")], 6, "FULL"),
    ("MI-LAMB-KOFTA", "Lamb Kofta Skewers", "GRILL", "APPETIZER", "16.00", 8, 11, False, 1, ["MILK", "SESAME"],
     {"MILK": "NO_SAUCE", "SESAME": "NO_SAUCE"}, ["NO_SAUCE"], [("ING-LAMB", "0.150")], 5, "FULL"),
    ("MI-FRIES", "Hand-Cut Fries", "FRY", "MAIN", "7.00", 4, 5.5, True, 3, [], {},
     ["EXTRA_CRISPY"], [("ING-POTATO", "0.300"), ("ING-FRY-OIL", "0.020")], 9, "FULL"),
    ("MI-TRUFFLE-FRIES", "Truffle Parmesan Fries", "FRY", "APPETIZER", "11.00", 4.5, 6, True, 2, ["MILK"],
     {"MILK": "NO_CHEESE"}, ["EXTRA_CRISPY", "NO_CHEESE"],
     [("ING-POTATO", "0.300"), ("ING-PARMESAN", "0.030"), ("ING-TRUFFLE-OIL", "0.010")], 6, "FULL"),
    ("MI-WINGS", "Crispy Chicken Wings", "FRY", "APPETIZER", "16.00", 11, 14, True, 2, ["SOY", "SESAME"],
     {"SESAME": "NO_SESAME"}, ["EXTRA_CRISPY", "SAUCE_ON_SIDE", "NO_SESAME"], [("ING-WINGS", "0.450")], 7, "FULL"),
    ("MI-FISH-CHIPS", "Beer-Battered Fish & Chips", "FRY", "MAIN", "24.00", 9, 12, False, 1, ["FISH", "WHEAT", "EGG"],
     {"EGG": "NO_AIOLI"}, ["EXTRA_CRISPY", "NO_AIOLI"],
     [("ING-COD", "0.200"), ("ING-POTATO", "0.300"), ("ING-BATTER", "0.100")], 6, "FULL"),
    ("MI-CHICKEN-SANDWICH", "Buttermilk Fried Chicken Sandwich", "FRY", "MAIN", "19.00", 9, 12, False, 1,
     ["MILK", "WHEAT", "EGG", "SESAME"], {"SESAME": "GLUTEN_FREE_BUN", "EGG": "NO_AIOLI"},
     ["EXTRA_CRISPY", "NO_AIOLI", "GLUTEN_FREE_BUN", "ADD_BACON"],
     [("ING-CHICKEN-THIGH", "1"), ("ING-BUN", "1"), ("ING-BATTER", "0.080")], 7, "FULL"),
    ("MI-BRUSSELS", "Crispy Brussels Sprouts", "FRY", "APPETIZER", "12.00", 6, 8, True, 2, ["FISH"],
     {"FISH": "NO_SAUCE"}, ["NO_SAUCE", "EXTRA_CRISPY"], [("ING-BRUSSELS", "0.250")], 5, "FULL"),
    ("MI-RISOTTO", "Wild Mushroom Risotto", "SAUTE", "MAIN", "26.00", 18, 22, False, 1, ["MILK"], {},
     ["ADD_CHICKEN", "ADD_SHRIMP"], [("ING-ARBORIO", "0.100"), ("ING-MUSHROOM", "0.150"), ("ING-PARMESAN", "0.040")], 5, "FULL"),
    ("MI-LINGUINE", "Shrimp Linguine", "SAUTE", "MAIN", "29.00", 12, 15, False, 1, ["SHELLFISH", "WHEAT", "MILK"],
     {"WHEAT": "GLUTEN_FREE_PASTA", "MILK": "NO_BUTTER"}, ["GLUTEN_FREE_PASTA", "NO_BUTTER"],
     [("ING-SHRIMP", "0.150"), ("ING-PASTA", "0.120")], 7, "FULL"),
    ("MI-SCALLOPS", "Seared Diver Scallops", "SAUTE", "MAIN", "42.00", 9, 12, False, 1, ["MILK"], {"MILK": "NO_BUTTER"},
     ["NO_BUTTER"], [("ING-SCALLOP", "5"), ("ING-BUTTER", "0.020")], 5, "NEW"),
    ("MI-MARSALA", "Chicken Marsala", "SAUTE", "MAIN", "27.00", 15, 19, False, 1, ["WHEAT", "MILK"], {"MILK": "NO_BUTTER"},
     ["NO_BUTTER"], [("ING-CHICKEN-BREAST", "1"), ("ING-MUSHROOM", "0.100")], 5, "FULL"),
    ("MI-MUSSELS", "Steamed Mussels", "SAUTE", "APPETIZER", "18.00", 8, 10, False, 1, ["WHEAT", "MILK"],
     {"WHEAT": "NO_BREAD", "MILK": "NO_BUTTER"}, ["NO_BREAD", "NO_BUTTER"], [("ING-MUSSELS", "0.450")], 4, "FULL"),
    ("MI-GNOCCHI", "Ricotta Gnocchi Pomodoro", "SAUTE", "MAIN", "24.00", 10, 13, False, 1, ["WHEAT", "EGG", "MILK"], {},
     ["ADD_CHICKEN"], [("ING-GNOCCHI", "0.250")], 4, "FULL"),
    ("MI-CAESAR", "Caesar Salad", "COLD", "APPETIZER", "13.00", 5, 7, False, 1, ["FISH", "EGG", "MILK", "WHEAT"],
     {"WHEAT": "NO_CROUTONS", "MILK": "NO_CHEESE"}, ["NO_CROUTONS", "NO_CHEESE", "ADD_CHICKEN", "ADD_SHRIMP"],
     [("ING-ROMAINE", "0.200"), ("ING-PARMESAN", "0.020")], 9, "FULL"),
    ("MI-BEET-SALAD", "Roasted Beet & Walnut Salad", "COLD", "APPETIZER", "14.00", 5, 7, False, 1, ["TREE_NUT", "MILK"],
     {"TREE_NUT": "NO_NUTS", "MILK": "NO_CHEESE"}, ["NO_NUTS", "NO_CHEESE"],
     [("ING-BEETS", "0.200"), ("ING-WALNUT", "0.030"), ("ING-GOAT-CHEESE", "0.040")], 6, "FULL"),
    ("MI-TUNA-TARTARE", "Tuna Tartare", "COLD", "APPETIZER", "19.00", 7, 9, False, 1, ["FISH", "SOY", "SESAME"],
     {"SESAME": "NO_SESAME"}, ["NO_SESAME"], [("ING-TUNA", "0.120")], 5, "FULL"),
    ("MI-OYSTERS", "Half-Dozen Oysters", "COLD", "APPETIZER", "21.00", 6, 8, False, 1, [], {}, [],
     [("ING-OYSTER", "6")], 5, "FULL"),
    ("MI-BURRATA", "Burrata & Heirloom Tomato", "COLD", "APPETIZER", "16.00", 4, 6, False, 1, ["MILK", "WHEAT"],
     {"WHEAT": "NO_BREAD"}, ["NO_BREAD"], [("ING-BURRATA", "1")], 6, "FULL"),
    ("MI-LAVA-CAKE", "Chocolate Lava Cake", "PASTRY", "DESSERT", "12.00", 12, 15, True, 4, ["MILK", "EGG", "WHEAT"], {},
     [], [("ING-LAVA-BATTER", "1")], 7, "FULL"),
    ("MI-CREME-BRULEE", "Creme Brulee", "PASTRY", "DESSERT", "10.00", 4, 5, False, 1, ["MILK", "EGG"], {}, [],
     [("ING-CUSTARD", "1")], 6, "FULL"),
    ("MI-APPLE-TART", "Warm Apple Tart", "PASTRY", "DESSERT", "11.00", 7, 9, False, 1, ["WHEAT", "MILK"], {}, [],
     [("ING-TART-SHELL", "1")], 4, "FULL"),
    ("MI-SORBET", "Sorbet Trio", "PASTRY", "DESSERT", "9.00", 3, 4, False, 1, [], {}, [], [("ING-SORBET", "0.200")], 4, "FULL"),
    ("MI-PUMPKIN-TART", "Seasonal Pumpkin Tart", "PASTRY", "DESSERT", "11.00", 6, 8, False, 1,
     ["WHEAT", "MILK", "EGG", "TREE_NUT"], {"TREE_NUT": "NO_NUTS"}, ["NO_NUTS"], [("ING-PUMPKIN-TART", "1")], 4, "NONE"),
    ("MI-BREAD", "Bread & Cultured Butter", "EXPO", "APPETIZER", "6.00", 1.5, 2, False, 1, ["WHEAT", "MILK"],
     {"MILK": "NO_BUTTER"}, ["NO_BUTTER"], [("ING-BREAD", "0.250"), ("ING-BUTTER", "0.020")], 0, "FULL"),
]
ITEM = {m[0]: m for m in MENU}

INGREDIENTS = [
    ("ING-RIBEYE", "Ribeye steak, 14 oz", "each"), ("ING-BEEF-PATTY", "Beef patty, 7 oz", "each"),
    ("ING-BUN", "Brioche bun", "each"), ("ING-GF-BUN", "Gluten-free bun", "each"),
    ("ING-CHEDDAR", "Aged cheddar", "kg"), ("ING-BUTTER", "Cultured butter", "kg"),
    ("ING-POTATO", "Russet potatoes", "kg"), ("ING-SALMON", "Salmon fillet", "kg"),
    ("ING-CHICKEN-HALF", "Half chicken", "each"), ("ING-PORK-CHOP", "Double-cut pork chop", "each"),
    ("ING-SHRIMP", "Shrimp 16/20", "kg"), ("ING-LAMB", "Lamb kofta mix", "kg"),
    ("ING-FRY-OIL", "Fryer oil", "l"), ("ING-PARMESAN", "Parmesan", "kg"),
    ("ING-TRUFFLE-OIL", "Truffle oil", "l"), ("ING-WINGS", "Chicken wings", "kg"),
    ("ING-COD", "Cod fillet", "kg"), ("ING-BATTER", "Beer batter", "kg"),
    ("ING-CHICKEN-THIGH", "Buttermilk chicken thigh", "each"), ("ING-BRUSSELS", "Brussels sprouts", "kg"),
    ("ING-ARBORIO", "Arborio rice", "kg"), ("ING-MUSHROOM", "Wild mushrooms", "kg"),
    ("ING-PASTA", "Fresh linguine", "kg"), ("ING-GF-PASTA", "Gluten-free linguine", "kg"),
    ("ING-SCALLOP", "Diver scallops", "each"), ("ING-CHICKEN-BREAST", "Chicken breast", "each"),
    ("ING-MUSSELS", "Mussels", "kg"), ("ING-GNOCCHI", "Ricotta gnocchi", "kg"),
    ("ING-ROMAINE", "Romaine hearts", "kg"), ("ING-BEETS", "Roasted beets", "kg"),
    ("ING-WALNUT", "Candied walnuts", "kg"), ("ING-GOAT-CHEESE", "Goat cheese", "kg"),
    ("ING-TUNA", "Sushi-grade tuna", "kg"), ("ING-OYSTER", "Oysters", "each"),
    ("ING-BURRATA", "Burrata, 4 oz", "each"), ("ING-LAVA-BATTER", "Lava cake batter (portion)", "portion"),
    ("ING-CUSTARD", "Creme brulee custard (ramekin)", "portion"), ("ING-TART-SHELL", "Apple tart (unbaked)", "each"),
    ("ING-SORBET", "Sorbet", "kg"), ("ING-PUMPKIN-TART", "Pumpkin tart (slice)", "portion"),
    ("ING-BREAD", "Sourdough loaf", "kg"), ("ING-BACON", "Smoked bacon", "kg"), ("ING-EGG", "Eggs", "each"),
]
SCARCE = {"ING-RIBEYE": 0.72, "ING-SCALLOP": 0.68, "ING-LAVA-BATTER": 0.8, "ING-BURRATA": 1.08}
ALLERGY_WEIGHTS = {"TREE_NUT": 20, "PEANUT": 8, "SHELLFISH": 18, "MILK": 15, "WHEAT": 18, "FISH": 8, "EGG": 6,
                   "SESAME": 5, "SOY": 2}
PARTNERS = ["Courier Partner A", "Courier Partner B", "Courier Partner C"]


def hm(text: str) -> tuple[int, int]:
    h, m = text.split(":")
    return int(h), int(m)


def at_local(day: date, hour: int, minute: int, tz: ZoneInfo) -> float:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz).timestamp()


def iso_ts(value: float) -> str:
    return iso_utc(datetime.fromtimestamp(value, timezone.utc))


def period_at(value: float, tz: ZoneInfo) -> str | None:
    local = datetime.fromtimestamp(value, tz)
    minute = local.hour * 60 + local.minute
    for name, a, b in PERIODS:
        ah, am = hm(a)
        bh, bm = hm(b)
        if ah * 60 + am <= minute < bh * 60 + bm:
            return name
    return None


# --------------------------------------------------------------------------- #
# Ticket composition                                                          #
# --------------------------------------------------------------------------- #
class Stock:
    """Ingredient stock; None means unlimited (demand-estimation pass)."""

    def __init__(self, on_hand: dict[str, Decimal] | None) -> None:
        self.on_hand = on_hand
        self.used: dict[str, Decimal] = {}

    def needs(self, item_id: str, mods: list[str], qty: int) -> dict[str, Decimal]:
        out: dict[str, Decimal] = {}
        for ing, q in ITEM[item_id][12]:
            out[ing] = out.get(ing, Decimal("0")) + Decimal(q) * qty
        for code in mods:
            for ing, q in MOD_BY_CODE[code][5]:
                out[ing] = out.get(ing, Decimal("0")) + Decimal(q) * qty
        return out

    def take(self, item_id: str, mods: list[str], qty: int) -> bool:
        need = self.needs(item_id, mods, qty)
        if self.on_hand is not None and any(self.on_hand[i] < q for i, q in need.items()):
            return False
        for i, q in need.items():
            self.used[i] = self.used.get(i, Decimal("0")) + q
            if self.on_hand is not None:
                self.on_hand[i] -= q
        return True

    def give_back(self, item_id: str, mods: list[str], qty: int) -> None:
        for i, q in self.needs(item_id, mods, qty).items():
            self.used[i] -= q
            if self.on_hand is not None:
                self.on_hand[i] += q


def pick_mods(rng: random.Random, item_id: str) -> list[str]:
    allowed = ITEM[item_id][11]
    temps = [m for m in allowed if MOD_BY_CODE[m][2] == "TEMP"]
    others = [m for m in allowed if MOD_BY_CODE[m][2] != "TEMP"]
    mods = []
    if temps:
        mods.append(rng.choices(temps, weights=[TEMP_WEIGHTS[t] for t in temps], k=1)[0])
    if others and rng.random() < 0.22:
        mods.append(rng.choice(others))
        if len(others) > 1 and rng.random() < 0.12:
            extra = rng.choice([o for o in others if o not in mods])
            mods.append(extra)
    return mods


def draw_item(rng: random.Random, course_type: str, stock: Stock, mods_for: Any, exclude: set[str]) -> tuple[str, list[str]] | None:
    pool = [m for m in MENU if m[3] == course_type and m[13] > 0 and m[0] not in exclude and m[0] != "MI-FRIES"]
    while pool:
        item = rng.choices(pool, weights=[m[13] for m in pool], k=1)[0]
        mods = mods_for(item[0])
        if stock.take(item[0], mods, 1):
            return item[0], mods
        plain = [m for m in mods if MOD_BY_CODE[m][2] == "TEMP"]
        if plain != mods and stock.take(item[0], plain, 1):
            return item[0], plain
        pool = [m for m in pool if m[0] != item[0]]
    return None


def allergen_conflict(item_id: str, mods: list[str], allergy: str) -> bool:
    item = ITEM[item_id]
    if any(allergy in MOD_BY_CODE[m][4] for m in mods):
        return True
    if allergy not in item[9]:
        return False
    fix = item[10].get(allergy)
    return fix is None or fix not in mods


def compose(rng: random.Random, channel: str, period: str, stock: Stock) -> tuple[list[dict[str, Any]], int | None]:
    def mods_for(item_id: str) -> list[str]:
        return pick_mods(rng, item_id)

    units: list[tuple[str, list[str], int, int | None]] = []  # item, mods, course, seat

    def add(course_type: str, course: int, seat: int | None) -> None:
        got = draw_item(rng, course_type, stock, mods_for, set())
        if got:
            units.append((got[0], got[1], course, seat))

    covers = None
    if channel == "DINE_IN":
        covers = rng.choices([1, 2, 3, 4, 5, 6], weights=[8, 42, 14, 24, 6, 6], k=1)[0]
        app_p = {"LUNCH": 0.28, "AFTERNOON": 0.45, "DINNER": 0.42}[period]
        main_p = {"LUNCH": 0.95, "AFTERNOON": 0.7, "DINNER": 0.92}[period]
        dessert_p = {"LUNCH": 0.1, "AFTERNOON": 0.25, "DINNER": 0.28}[period]
        for seat in range(1, covers + 1):
            if rng.random() < main_p:
                add("MAIN", 2, seat)
        for _ in range(sum(1 for _ in range(covers) if rng.random() < app_p)):
            add("APPETIZER", 1, None)
        for _ in range(sum(1 for _ in range(covers) if rng.random() < 0.14)):
            if stock.take("MI-FRIES", [], 1):
                units.append(("MI-FRIES", pick_mods(rng, "MI-FRIES"), 2, None))
        for _ in range(sum(1 for _ in range(covers) if rng.random() < dessert_p)):
            add("DESSERT", 3, None)
        if period == "DINNER" and rng.random() < 0.5 and stock.take("MI-BREAD", [], 1):
            units.append(("MI-BREAD", [], 1, None))
        if not units:
            add("MAIN", 2, 1)
    else:
        k = rng.choice([1, 2, 2, 3, 3, 4] if channel == "PICKUP" else [1, 2, 2, 3, 3, 4, 5])
        for _ in range(k):
            r = rng.random()
            add("MAIN" if r < 0.62 else ("APPETIZER" if r < 0.9 else "DESSERT"), 1, None)
        if rng.random() < 0.3 and stock.take("MI-FRIES", [], 1):
            units.append(("MI-FRIES", pick_mods(rng, "MI-FRIES"), 1, None))
        if not units:
            add("APPETIZER", 1, None)
    return [{"item_id": u[0], "modifiers": u[1], "course": u[2], "seat": u[3]} for u in units], covers


def group_lines(units: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for u in units:
        if u["seat"] is None:
            match = next((l for l in lines if l["seat"] is None and l["item_id"] == u["item_id"]
                          and l["modifiers"] == u["modifiers"] and l["course"] == u["course"]), None)
            if match:
                match["qty"] += 1
                continue
        lines.append({"line_id": "", "item_id": u["item_id"], "qty": 1, "course": u["course"], "seat": u["seat"],
                      "modifiers": list(u["modifiers"])})
    lines.sort(key=lambda l: (l["course"], l["seat"] or 0, l["item_id"]))
    for n, l in enumerate(lines, 1):
        l["line_id"] = f"{prefix}-L{n}"
    return lines


def arrival_times(rng: random.Random, count: int, day: date, tz: ZoneInfo, end: float) -> list[float]:
    # (local start, local end, relative order intensity)
    shape = [((11, 0), (11, 30), 3), ((11, 30), (12, 0), 6), ((12, 0), (13, 0), 10), ((13, 0), (13, 30), 8),
             ((13, 30), (14, 30), 4), ((14, 30), (17, 0), 1.8), ((17, 0), (17, 30), 4), ((17, 30), (18, 0), 7),
             ((18, 0), (19, 0), 10), ((19, 0), (19, 45), 9.5)]
    spans = [(at_local(day, a[0], a[1], tz), min(end, at_local(day, b[0], b[1], tz)), w) for a, b, w in shape]
    weights = [(e - s) * w for s, e, w in spans]
    out = []
    for _ in range(count):
        s, e, _w = rng.choices(spans, weights=weights, k=1)[0]
        out.append(rng.uniform(s, e - 30))
    return sorted(out)


# --------------------------------------------------------------------------- #
# True kitchen simulation                                                     #
# --------------------------------------------------------------------------- #
class TrueKitchen:
    def __init__(self, rng: random.Random, day: date, tz: ZoneInfo, true_median: dict[str, float],
                 sigma: dict[str, float]) -> None:
        self.rng = rng
        self.tz = tz
        self.true_median = true_median
        self.sigma = sigma
        self.caps = {s[0]: s[3] for s in STATIONS}
        self.slots: dict[str, list[list[list[Any]]]] = {s[0]: [[] for _ in range(max(s[3].values()))] for s in STATIONS}
        for sid, cap in self.caps.items():
            for name, a, b in PERIODS:
                s = at_local(day, *hm(a), tz)
                e = at_local(day, *hm(b), tz)
                for k in range(cap[name], len(self.slots[sid])):
                    self.slots[sid][k].append([s, e, None, 0])
        self.disrupted: list[tuple[str, float, float]] = []
        for sid, first, n, a, b in DISRUPTIONS:
            s, e = at_local(day, a[0], a[1], tz), at_local(day, b[0], b[1], tz)
            self.disrupted.append((sid, s, e))
            for k in range(first, first + n):
                self.slots[sid][k].append([s, e, None, 0])
                self.slots[sid][k].sort(key=lambda t: t[0])

    @staticmethod
    def fit(tasks: list[list[Any]], t: float, dur: float) -> float:
        cand = t
        for task in tasks:
            if task[1] <= cand:
                continue
            if task[0] >= cand + dur:
                break
            cand = max(cand, task[1])
        return cand

    def book(self, sid: str, t: float, dur: float, item_id: str | None, n: int) -> list[Any]:
        best_k, best_s = 0, None
        for k, tasks in enumerate(self.slots[sid]):
            s = self.fit(tasks, t, dur)
            if best_s is None or s < best_s:
                best_k, best_s = k, s
        task = [best_s, best_s + dur, item_id, n]
        self.slots[sid][best_k].append(task)
        self.slots[sid][best_k].sort(key=lambda x: x[0])
        return task

    def busy_fraction(self, sid: str, t: float) -> float:
        period = period_at(t, self.tz) or "DINNER"
        cap = max(1, self.caps[sid][period])
        busy = sum(1 for tasks in self.slots[sid] for x in tasks if x[2] is not None and x[0] <= t < x[1])
        return min(1.0, busy / cap)

    def plan_minutes(self, item_id: str, mods: list[str]) -> float:
        f = 1.0
        for m in mods:
            f *= MOD_BY_CODE[m][6]
        return self.true_median[item_id] * f

    def cook_seconds(self, item_id: str, mods: list[str]) -> float:
        f = 1.0
        for m in mods:
            f *= MOD_BY_CODE[m][6] * self.rng.uniform(0.95, 1.05)
        return self.true_median[item_id] * f * self.rng.lognormvariate(0, self.sigma[item_id]) * 60

    def fire(self, lines: list[dict[str, Any]], t0: float, refire: bool) -> tuple[float, set[str]]:
        rng = self.rng
        units = []
        for l in lines:
            item = ITEM[l["item_id"]]
            if item[7]:
                left = l["qty"]
                while left > 0:
                    n = min(item[8], left)
                    units.append((l["item_id"], l["modifiers"], n))
                    left -= n
            else:
                units.extend((l["item_id"], l["modifiers"], 1) for _ in range(l["qty"]))
        plans = [(u, self.plan_minutes(u[0], u[1]) * 60) for u in units]
        target = t0 + max(p for _, p in plans)
        finishes = []
        stations = set()
        booked = []
        for (item_id, mods, n), plan in sorted(plans, key=lambda x: -x[1]):
            item = ITEM[item_id]
            sid = item[2]
            stations.add(sid)
            planned = target - plan
            if item[7]:
                joined = None
                for tasks in self.slots[sid]:
                    for x in tasks:
                        if x[2] == item_id and x[3] + n <= item[8] and x[0] >= t0 and abs(x[0] - planned) <= BATCH_WINDOW_S:
                            joined = x
                            break
                    if joined:
                        break
                if joined:
                    joined[3] += n
                    finishes.append(joined[1])
                    continue
            dur = self.cook_seconds(item_id, mods) * (1 + 0.10 * self.busy_fraction(sid, planned))
            task = self.book(sid, planned, dur, item_id, n)
            booked.append((task, item_id, mods, sid))
            finishes.append(task[1])
        if refire and booked:
            task, item_id, mods, sid = rng.choice(booked)
            again = self.book(sid, task[1] + rng.uniform(30, 120), self.cook_seconds(item_id, mods), item_id, 1)
            finishes.append(again[1])
        done = max(finishes)
        portions = sum(l["qty"] for l in lines)
        expo = self.book("EXPO", done, EXPO_BASE_S + EXPO_PER_PORTION_S * portions + rng.uniform(0, 40), "EXPO", portions)
        return expo[1], stations


# --------------------------------------------------------------------------- #
# Generation                                                                  #
# --------------------------------------------------------------------------- #
def due_time(channel: str, course: int, fired: float, promised: float | None, courier: float | None,
             tz: ZoneInfo) -> float:
    if channel == "PICKUP":
        return promised  # type: ignore[return-value]
    if channel == "DELIVERY":
        return courier + DELIVERY_GRACE_MIN * 60  # type: ignore[operator]
    period = period_at(fired, tz) or "DINNER"
    return fired + STANDARDS[period][COURSE_LABEL[course]] * 60


def ceil_minutes(value: float, step: int) -> float:
    return math.ceil(value / (step * 60)) * step * 60


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    tz = ZoneInfo(TZ_NAME)
    local_anchor = anchor.astimezone(tz)
    day = local_anchor.date()
    if (local_anchor.hour, local_anchor.minute) < SNAPSHOT_LOCAL:
        day -= timedelta(days=1)
    as_of = at_local(day, SNAPSHOT_LOCAL[0], SNAPSHOT_LOCAL[1], tz)

    true_median = {m[0]: m[5] * rng.uniform(0.95, 1.28) for m in MENU}
    sigma = {m[0]: rng.uniform(0.12, 0.22) for m in MENU}

    # Opening stock from a demand-estimation pass with its own random stream.
    est_rng = random.Random(seed + 7)
    est_stock = Stock(None)
    for t in arrival_times(est_rng, count, day, tz, as_of):
        period = period_at(t, tz) or "DINNER"
        channel = est_rng.choices(["DINE_IN", "PICKUP", "DELIVERY"], weights=[55, 25, 20], k=1)[0]
        compose(est_rng, channel, period, est_stock)
    opening: dict[str, Decimal] = {}
    for ing_id, _, unit in INGREDIENTS:
        demand = est_stock.used.get(ing_id, Decimal("0"))
        factor = SCARCE.get(ing_id, rng.uniform(1.5, 1.9))
        qty = demand * Decimal(str(factor))
        opening[ing_id] = Decimal(math.ceil(qty)) if unit in ("each", "portion") else dec(max(qty, Decimal("0.5")), "0.001")
        if unit in ("each", "portion") and opening[ing_id] < 6:
            opening[ing_id] = Decimal("6")
    stock = Stock(dict(opening))

    # Tickets.
    tickets: list[dict[str, Any]] = []
    for i, t in enumerate(arrival_times(rng, count, day, tz, as_of)):
        period = period_at(t, tz) or "DINNER"
        weights = {"LUNCH": [48, 34, 18], "AFTERNOON": [45, 35, 20], "DINNER": [60, 18, 22]}[period]
        channel = rng.choices(["DINE_IN", "PICKUP", "DELIVERY"], weights=weights, k=1)[0]
        tid = f"KT-{i + 1:04d}"
        units, covers = compose(rng, channel, period, stock)
        allergies: list[str] = []
        if rng.random() < 0.11:
            allergies = [rng.choices(list(ALLERGY_WEIGHTS), weights=list(ALLERGY_WEIGHTS.values()), k=1)[0]]
            if rng.random() < 0.15:
                second = rng.choices(list(ALLERGY_WEIGHTS), weights=list(ALLERGY_WEIGHTS.values()), k=1)[0]
                if second not in allergies:
                    allergies.append(second)
            leave_conflict = rng.random() < 0.3
            fixed_units = []
            for u in units:
                bad = [a for a in allergies if allergen_conflict(u["item_id"], u["modifiers"], a)]
                if not bad or leave_conflict:
                    fixed_units.append(u)
                    continue
                item = ITEM[u["item_id"]]
                fixes = [item[10].get(a) for a in bad]
                if all(fixes):
                    new_mods = [m for m in u["modifiers"] if not any(a in MOD_BY_CODE[m][4] for a in allergies)]
                    for f in fixes:
                        if f not in new_mods:
                            new_mods.append(f)
                    stock.give_back(u["item_id"], u["modifiers"], 1)
                    if stock.take(u["item_id"], new_mods, 1):
                        fixed_units.append(dict(u, modifiers=new_mods))
                    continue
                stock.give_back(u["item_id"], u["modifiers"], 1)
                safe = [m for m in MENU if m[3] == item[3] and m[13] > 0 and m[0] != "MI-FRIES"
                        and not any(allergen_conflict(m[0], [], a) for a in allergies)]
                rng.shuffle(safe)
                for cand in safe:
                    mods = [x for x in pick_mods(rng, cand[0]) if MOD_BY_CODE[x][2] == "TEMP"]
                    if stock.take(cand[0], mods, 1):
                        fixed_units.append(dict(u, item_id=cand[0], modifiers=mods))
                        break
            units = fixed_units or units
            if not units:
                continue
        lines = group_lines(units, tid)
        ticket: dict[str, Any] = {
            "ticket_id": tid, "channel": channel,
            "table": f"T{rng.randint(1, 64)}" if channel == "DINE_IN" else None,
            "covers": covers, "server": f"SRV-{rng.randint(1, 14):02d}" if channel == "DINE_IN" else None,
            "ordered_at": t, "allergies": allergies, "promised_at": None, "courier_eta": None,
            "delivery_partner": None, "lines": lines,
        }
        if channel == "PICKUP":
            ticket["promised_at"] = ceil_minutes(t + LEGACY_PICKUP_QUOTE_MIN[period] * 60, PROMISE_ROUNDING_MIN)
        elif channel == "DELIVERY":
            ticket["courier_eta"] = t + rng.uniform(10, 26) * 60
            ticket["delivery_partner"] = rng.choice(PARTNERS)
        ticket["synthetic_allergy_conflict"] = any(allergen_conflict(l["item_id"], l["modifiers"], a)
                                                   for l in lines for a in allergies)
        tickets.append(ticket)

    # Event-driven true kitchen: fire courses in time order up to the snapshot.
    kitchen = TrueKitchen(rng, day, tz, true_median, sigma)
    heap: list[tuple[float, int, int, int]] = []
    seq = 0
    course_state: dict[tuple[int, int], dict[str, Any]] = {}
    for idx, tk in enumerate(tickets):
        courses = sorted({l["course"] for l in tk["lines"]})
        tk["_courses"] = courses
        delay = rng.uniform(0, 60) if tk["channel"] == "DINE_IN" else rng.uniform(0, 30)
        heapq.heappush(heap, (tk["ordered_at"] + delay, seq, idx, courses[0]))
        seq += 1
    while heap:
        t, _, idx, course = heapq.heappop(heap)
        if t > as_of:
            continue
        tk = tickets[idx]
        lines = [l for l in tk["lines"] if l["course"] == course]
        refire = rng.random() < 0.035
        bump, stations = kitchen.fire(lines, t, refire)
        disrupted = any(sid in stations and s < bump and e > t for sid, s, e in kitchen.disrupted)
        course_state[(idx, course)] = {"fired": t, "bump": bump, "refire": refire, "disrupted": disrupted}
        later = [c for c in tk["_courses"] if c > course]
        if later:
            eat = rng.uniform(9, 18) if course == 1 else rng.uniform(18, 32)
            heapq.heappush(heap, (bump + eat * 60, seq, idx, later[0]))
            seq += 1

    out = []
    for idx, tk in enumerate(tickets):
        courses = []
        scenario = "NORMAL"
        for c in tk["_courses"]:
            st = course_state.get((idx, c))
            rec: dict[str, Any] = {"course": c, "fired_at": None, "bumped_at": None, "synthetic_completion_at": None,
                                   "synthetic_will_be_late": None}
            if st:
                rec["fired_at"] = iso_ts(st["fired"])
                if st["bump"] <= as_of:
                    rec["bumped_at"] = iso_ts(st["bump"])
                else:
                    due = due_time(tk["channel"], c, st["fired"], tk["promised_at"], tk["courier_eta"], tz)
                    rec["synthetic_completion_at"] = iso_ts(st["bump"])
                    rec["synthetic_will_be_late"] = st["bump"] > due
                if st["refire"]:
                    scenario = "REFIRE"
                elif st["disrupted"] and scenario == "NORMAL":
                    scenario = "STATION_DISRUPTION"
            courses.append(rec)
        if all(c["bumped_at"] for c in courses):
            status = "COMPLETED"
        elif any(c["fired_at"] and not c["bumped_at"] for c in courses):
            status = "IN_PROGRESS"
        else:
            status = "HOLD"
        out.append({
            "ticket_id": tk["ticket_id"], "channel": tk["channel"], "table": tk["table"], "covers": tk["covers"],
            "server": tk["server"], "ordered_at": iso_ts(tk["ordered_at"]), "allergies": tk["allergies"],
            "promised_at": iso_ts(tk["promised_at"]) if tk["promised_at"] else None,
            "courier_eta": iso_ts(tk["courier_eta"]) if tk["courier_eta"] else None,
            "delivery_partner": tk["delivery_partner"], "status": status, "lines": tk["lines"], "courses": courses,
            "completed_at": max(c["bumped_at"] for c in courses) if status == "COMPLETED" else None,
            "synthetic_scenario": scenario, "synthetic_allergy_conflict": tk["synthetic_allergy_conflict"],
        })

    # Prep history from the previous 28 services.
    history = []
    for back in range(28, 0, -1):
        past = day - timedelta(days=back)
        for m in MENU:
            if m[14] == "NONE" or (m[14] == "NEW" and back > 3):
                continue
            n = max(1, round(rng.gauss(m[13] * 0.95 + (6 if m[0] == "MI-BREAD" else 0), 1.5)))
            if m[14] == "NEW":
                n = 4
            for _ in range(n):
                mods = pick_mods(rng, m[0])
                if rng.random() < 0.6:
                    mods = []
                secs = true_median[m[0]] * 60 * rng.lognormvariate(0, sigma[m[0]])
                for code in mods:
                    secs *= MOD_BY_CODE[code][6] * rng.uniform(0.95, 1.05)
                history.append({"item_id": m[0], "modifiers": mods, "prep_seconds": int(round(secs)),
                                "service_date": past.isoformat()})

    restaurant = {
        "restaurant_id": "JA-01", "name": RESTAURANT_NAME, "timezone": TZ_NAME, "service_date": day.isoformat(),
        "as_of": iso_ts(as_of),
        "service_periods": [{"period": p, "start_local": a, "end_local": b} for p, a, b in PERIODS],
        "ticket_standards_minutes": STANDARDS, "expo_base_seconds": EXPO_BASE_S,
        "expo_per_portion_seconds": EXPO_PER_PORTION_S, "pickup_buffer_minutes": PICKUP_BUFFER_MIN,
        "courier_handoff_minutes": COURIER_HANDOFF_MIN, "delivery_grace_minutes": DELIVERY_GRACE_MIN,
        "promise_rounding_minutes": PROMISE_ROUNDING_MIN,
    }
    stations = [{"station_id": s[0], "name": s[1], "unit": s[2], "capacity_by_period": s[3],
                 "cross_contact_allergens": s[4]} for s in STATIONS]
    modifiers = [{"code": m[0], "label": m[1], "kind": m[2], "upcharge": m[3], "adds_allergens": m[4],
                  "ingredients": [{"ingredient_id": i, "qty": q} for i, q in m[5]]} for m in MODIFIERS]
    menu = [{"item_id": m[0], "name": m[1], "station": m[2], "course_type": m[3], "price": m[4],
             "prep_minutes_median": m[5], "prep_minutes_p90": m[6], "batchable": m[7], "max_batch": m[8],
             "allergens": m[9], "removable_allergens": m[10], "modifiers_allowed": m[11],
             "ingredients": [{"ingredient_id": i, "qty": q} for i, q in m[12]]} for m in MENU]
    ingredients = [{"ingredient_id": i, "name": n, "unit": u, "opening_on_hand": str(opening[i])} for i, n, u in INGREDIENTS]
    return {"restaurant": restaurant, "stations": stations, "modifiers": modifiers, "menu_items": menu,
            "ingredients": ingredients, "prep_history": history, "tickets": out}


def validate(body: dict[str, Any]) -> None:
    items = {m["item_id"]: m for m in body["menu_items"]}
    mods = {m["code"]: m for m in body["modifiers"]}
    ings = {i["ingredient_id"]: Decimal(i["opening_on_hand"]) for i in body["ingredients"]}
    seen = set()
    for t in body["tickets"]:
        if t["ticket_id"] in seen:
            raise AssertionError(f"duplicate ticket {t['ticket_id']}")
        seen.add(t["ticket_id"])
        if not t["lines"]:
            raise AssertionError(f"{t['ticket_id']}: no lines")
        for l in t["lines"]:
            item = items[l["item_id"]]
            for code in l["modifiers"]:
                if code not in item["modifiers_allowed"]:
                    raise AssertionError(f"{l['line_id']}: modifier {code} not allowed")
            for use in item["ingredients"]:
                ings[use["ingredient_id"]] -= Decimal(use["qty"]) * l["qty"]
            for code in l["modifiers"]:
                for use in mods[code]["ingredients"]:
                    ings[use["ingredient_id"]] -= Decimal(use["qty"]) * l["qty"]
        for c in t["courses"]:
            if c["bumped_at"] and (not c["fired_at"] or c["bumped_at"] < c["fired_at"]):
                raise AssertionError(f"{t['ticket_id']}: bump before fire")
    negative = [k for k, v in ings.items() if v < 0]
    if negative:
        raise AssertionError(f"stock went negative: {negative}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "kitchen_orders", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["tickets"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "service_date": body["restaurant"]["service_date"], "as_of": body["restaurant"]["as_of"],
                         "prep_observations": len(body["prep_history"]),
                         "notes": "Fictional restaurant, staff codes and couriers. Prep times, standards and stock "
                                  "levels are illustrative."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    st: dict[str, int] = {}
    ch: dict[str, int] = {}
    sc: dict[str, int] = {}
    times = []
    late_open = open_courses = 0
    for t in payload["tickets"]:
        st[t["status"]] = st.get(t["status"], 0) + 1
        ch[t["channel"]] = ch.get(t["channel"], 0) + 1
        sc[t["synthetic_scenario"]] = sc.get(t["synthetic_scenario"], 0) + 1
        for c in t["courses"]:
            if c["bumped_at"]:
                a = datetime.fromisoformat(c["fired_at"].replace("Z", "+00:00"))
                b = datetime.fromisoformat(c["bumped_at"].replace("Z", "+00:00"))
                times.append((b - a).total_seconds() / 60)
            elif c["synthetic_completion_at"]:
                open_courses += 1
                late_open += 1 if c["synthetic_will_be_late"] else 0
    conflicts = sum(1 for t in payload["tickets"] if t["synthetic_allergy_conflict"])
    return [f"service date {payload['restaurant']['service_date']} snapshot {payload['restaurant']['as_of']}",
            f"status: {dict(sorted(st.items()))}", f"channels: {dict(sorted(ch.items()))}",
            f"scenarios: {dict(sorted(sc.items()))}",
            f"bumped courses: {len(times)}, mean fire-to-bump {statistics.fmean(times):.1f} min" if times else "no bumps",
            f"open courses: {open_courses} ({late_open} will finish late)",
            f"allergy conflicts seeded: {conflicts}", f"prep observations: {len(payload['prep_history'])}"]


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
