#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``grocery_retail_catalog.json``: a deterministic, high-precision mock
catalog of grocery SKUs for the Grocery Budgeting & Receipt Parsing Assistant.

Design guarantees
-----------------
* Deterministic: the same ``--seed`` and ``--anchor-date`` always yield a
  byte-identical file, which makes the dataset safe to use in CI fixtures.
* High precision: every monetary amount and tax rate is serialised as a
  decimal *string* (e.g. ``"3.49"``, ``"0.08875"``) so no IEEE-754 float
  rounding error can leak into downstream tax arithmetic.
* Unique identity: SKU, UPC/PLU, and product name are unique per record and the
  generator verifies this before writing.
* Domain realism:
    - Packaged goods carry a valid 12-digit UPC-A with a correct check digit.
    - Loose produce carries a 4-digit IFPS PLU (5-digit ``9xxxx`` if organic)
      and is priced per kilogram.
    - Shelf prices use psychological price endings (.29/.49/.79/.99).
    - Each item has a tax class and a per-jurisdiction tax-rate map derived
      from that class, mirroring how US states treat staples, candy, soft
      drinks, prepared food, alcohol, and general merchandise differently.
    - Roughly a third of items carry a loyalty promotion (percent off, amount
      off, BOGO, or multi-buy); some are expired or not yet started so the
      API's date-window logic is exercised.
    - Aisle/shelf tokens follow ``Z{zone}-A{aisle}-S{shelf}-B{bay}`` and zones
      map to real store layouts (produce at the entrance, dairy on the back
      wall, frozen in its own run, etc.).

Usage
-----
    python dataset_generator.py
    python dataset_generator.py --count 500 --seed 20261004 --output grocery_retail_catalog.json
    python dataset_generator.py --anchor-date 2026-10-04

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from collections.abc import Sequence
from typing import Any

DATASET_FILENAME = "grocery_retail_catalog.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 20261004
SCHEMA_VERSION = "1.2.0"
CURRENCY = "USD"

CENT = Decimal("0.01")
RATE_QUANT = Decimal("0.00001")
MEASURE_QUANT = Decimal("0.001")

# --------------------------------------------------------------------------- #
# Tax model                                                                   #
# --------------------------------------------------------------------------- #
# Illustrative combined (state + county + city) rates per tax class. They are
# realistic in shape but are NOT authoritative tax data; production systems
# must source rates from a certified tax-content provider (see README).

TAX_CLASSES: Sequence[str] = (
    "GROCERY_STAPLE",
    "CANDY_CONFECTIONERY",
    "SOFT_DRINK",
    "PREPARED_FOOD",
    "ALCOHOL",
    "GENERAL_MERCHANDISE",
)

JURISDICTIONS: dict[str, dict[str, Any]] = {
    "US-CA-LAX": {
        "label": "Los Angeles, California",
        "rates": {
            "GROCERY_STAPLE": "0.00000",
            "CANDY_CONFECTIONERY": "0.00000",
            "SOFT_DRINK": "0.09750",
            "PREPARED_FOOD": "0.09750",
            "ALCOHOL": "0.09750",
            "GENERAL_MERCHANDISE": "0.09750",
        },
    },
    "US-NY-NYC": {
        "label": "New York City, New York",
        "rates": {
            "GROCERY_STAPLE": "0.00000",
            "CANDY_CONFECTIONERY": "0.08875",
            "SOFT_DRINK": "0.08875",
            "PREPARED_FOOD": "0.08875",
            "ALCOHOL": "0.08875",
            "GENERAL_MERCHANDISE": "0.08875",
        },
    },
    "US-IL-CHI": {
        "label": "Chicago, Illinois",
        "rates": {
            "GROCERY_STAPLE": "0.01000",
            "CANDY_CONFECTIONERY": "0.10250",
            "SOFT_DRINK": "0.10250",
            "PREPARED_FOOD": "0.11500",
            "ALCOHOL": "0.10250",
            "GENERAL_MERCHANDISE": "0.10250",
        },
    },
    "US-TX-AUS": {
        "label": "Austin, Texas",
        "rates": {
            "GROCERY_STAPLE": "0.00000",
            "CANDY_CONFECTIONERY": "0.08250",
            "SOFT_DRINK": "0.08250",
            "PREPARED_FOOD": "0.08250",
            "ALCOHOL": "0.08250",
            "GENERAL_MERCHANDISE": "0.08250",
        },
    },
    "US-TN-BNA": {
        "label": "Nashville, Tennessee",
        "rates": {
            "GROCERY_STAPLE": "0.06250",
            "CANDY_CONFECTIONERY": "0.09250",
            "SOFT_DRINK": "0.09250",
            "PREPARED_FOOD": "0.09250",
            "ALCOHOL": "0.09250",
            "GENERAL_MERCHANDISE": "0.09250",
        },
    },
    "US-WA-SEA": {
        "label": "Seattle, Washington",
        "rates": {
            "GROCERY_STAPLE": "0.00000",
            "CANDY_CONFECTIONERY": "0.10350",
            "SOFT_DRINK": "0.10350",
            "PREPARED_FOOD": "0.10350",
            "ALCOHOL": "0.10350",
            "GENERAL_MERCHANDISE": "0.10350",
        },
    },
    "US-OR-PDX": {
        "label": "Portland, Oregon (no sales tax)",
        "rates": {
            "GROCERY_STAPLE": "0.00000",
            "CANDY_CONFECTIONERY": "0.00000",
            "SOFT_DRINK": "0.00000",
            "PREPARED_FOOD": "0.00000",
            "ALCOHOL": "0.00000",
            "GENERAL_MERCHANDISE": "0.00000",
        },
    },
}

# --------------------------------------------------------------------------- #
# Store layout                                                                #
# --------------------------------------------------------------------------- #
# zone code, aisle range (inclusive), number of shelves, number of bays
ZONE_LAYOUT: dict[str, tuple[str, int, int, int, int]] = {
    "Produce": ("P", 1, 2, 3, 16),
    "Bakery": ("B", 3, 3, 5, 10),
    "Deli & Prepared": ("D", 4, 4, 4, 10),
    "Meat & Seafood": ("M", 5, 5, 3, 14),
    "Dairy & Eggs": ("R", 6, 7, 5, 18),
    "Frozen": ("F", 8, 10, 5, 20),
    "Pantry": ("G", 11, 16, 6, 24),
    "Snacks & Candy": ("S", 17, 18, 6, 20),
    "Beverages": ("V", 19, 20, 6, 20),
    "Beer & Wine": ("W", 21, 21, 5, 12),
    "Household": ("H", 22, 23, 6, 18),
    "Personal Care": ("C", 24, 25, 6, 18),
}

BRANDS_BY_CATEGORY: dict[str, list[tuple[str, str]]] = {
    # (brand name, tier) -- all brands are fictional.
    "Produce": [("Green Valley Farms", "NATIONAL"), ("Sunfield Organics", "PREMIUM"),
                ("Harvest Basket", "PRIVATE_LABEL"), ("Coastal Growers", "NATIONAL")],
    "Bakery": [("Hearthstone Bakehouse", "PREMIUM"), ("Golden Crust", "NATIONAL"),
               ("Harvest Basket", "PRIVATE_LABEL"), ("Rise & Shine", "NATIONAL")],
    "Deli & Prepared": [("Market Kitchen", "PRIVATE_LABEL"), ("Old Town Deli", "NATIONAL"),
                        ("Chef's Table", "PREMIUM")],
    "Meat & Seafood": [("Prairie Ridge", "NATIONAL"), ("Blue Harbor", "PREMIUM"),
                       ("Harvest Basket", "PRIVATE_LABEL"), ("Heritage Ranch", "PREMIUM")],
    "Dairy & Eggs": [("Morning Dew Dairy", "NATIONAL"), ("Alpine Meadow", "PREMIUM"),
                     ("Harvest Basket", "PRIVATE_LABEL"), ("Clover Hill", "NATIONAL")],
    "Frozen": [("Polar Pantry", "NATIONAL"), ("Frostline", "NATIONAL"),
               ("Harvest Basket", "PRIVATE_LABEL"), ("Glacier Gourmet", "PREMIUM")],
    "Pantry": [("Hillside Provisions", "NATIONAL"), ("Pantry Pride", "PRIVATE_LABEL"),
               ("Mediterra", "PREMIUM"), ("Homestead", "NATIONAL")],
    "Snacks & Candy": [("Crunchworks", "NATIONAL"), ("Sweet Orchard", "NATIONAL"),
                       ("Pantry Pride", "PRIVATE_LABEL"), ("Cocoa Atelier", "PREMIUM")],
    "Beverages": [("Clearspring", "NATIONAL"), ("Fizz Co.", "NATIONAL"),
                  ("Pantry Pride", "PRIVATE_LABEL"), ("Highland Roasters", "PREMIUM")],
    "Beer & Wine": [("Riverbend Brewing", "NATIONAL"), ("Stonegate Cellars", "PREMIUM"),
                    ("Copper Kettle", "NATIONAL")],
    "Household": [("BrightHome", "NATIONAL"), ("EcoNest", "PREMIUM"),
                  ("Pantry Pride", "PRIVATE_LABEL")],
    "Personal Care": [("PureLeaf Botanicals", "PREMIUM"), ("DailyCare", "NATIONAL"),
                      ("Pantry Pride", "PRIVATE_LABEL")],
}

# Subcategory-specific brand pools take precedence over the category pool
# (a brewery does not bottle wine, a winery does not brew lager).
BRANDS_BY_SUBCATEGORY: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("Beer & Wine", "Beer"): [("Riverbend Brewing", "NATIONAL"), ("Copper Kettle", "NATIONAL"),
                              ("Ironwood Ales", "PREMIUM")],
    ("Beer & Wine", "Wine"): [("Stonegate Cellars", "PREMIUM"), ("Sunridge Vineyards", "NATIONAL"),
                              ("Pantry Pride Cellar Select", "PRIVATE_LABEL")],
    ("Beverages", "Coffee & Tea"): [("Highland Roasters", "PREMIUM"), ("Morning Ritual", "NATIONAL"),
                                    ("Pantry Pride", "PRIVATE_LABEL")],
}

TIER_MULTIPLIER: dict[str, Decimal] = {
    "PRIVATE_LABEL": Decimal("0.82"),
    "NATIONAL": Decimal("1.00"),
    "PREMIUM": Decimal("1.34"),
}


@dataclass(frozen=True)
class ProductTemplate:
    """A base product that is expanded into concrete SKUs."""

    subcategory: str
    base_name: str
    variants: Sequence[str]
    pricing_unit: str  # "EACH" or "PER_KG"
    sizes: Sequence[tuple[str, str]]  # (value, unit) where unit in g, kg, ml, l, ct
    base_price_per_measure: str  # USD per base measure (kg, l, ct) before tier multiplier
    tax_class: str
    perishable: bool
    shelf_life_days: tuple[int, int]
    plu_base: int | None = None  # IFPS PLU for loose produce


CATALOG_TEMPLATES: dict[str, Sequence[ProductTemplate]] = {
    "Produce": (
        ProductTemplate("Fruit", "Bananas", ("Cavendish", "Organic Cavendish", "Baby"), "PER_KG",
                        (("1", "kg"),), "1.52", "GROCERY_STAPLE", True, (4, 7), 4011),
        ProductTemplate("Fruit", "Apples", ("Gala", "Honeycrisp", "Granny Smith", "Fuji", "Pink Lady"), "PER_KG",
                        (("1", "kg"),), "4.40", "GROCERY_STAPLE", True, (14, 30), 4133),
        ProductTemplate("Fruit", "Avocados", ("Hass", "Organic Hass"), "EACH",
                        (("1", "ct"), ("4", "ct")), "1.45", "GROCERY_STAPLE", True, (3, 6)),
        ProductTemplate("Fruit", "Berries", ("Strawberries", "Blueberries", "Raspberries", "Blackberries"), "EACH",
                        (("340", "g"), ("170", "g")), "14.50", "GROCERY_STAPLE", True, (3, 6)),
        ProductTemplate("Vegetables", "Tomatoes", ("Roma", "Vine-Ripened", "Heirloom"), "PER_KG",
                        (("1", "kg"),), "5.25", "GROCERY_STAPLE", True, (5, 9), 4087),
        ProductTemplate("Vegetables", "Onions", ("Yellow", "Red", "Sweet Vidalia-Style"), "PER_KG",
                        (("1", "kg"),), "2.40", "GROCERY_STAPLE", True, (21, 45), 4093),
        ProductTemplate("Vegetables", "Potatoes", ("Russet", "Yukon Gold", "Red"), "EACH",
                        (("2.27", "kg"), ("1.36", "kg")), "1.75", "GROCERY_STAPLE", True, (21, 40)),
        ProductTemplate("Vegetables", "Leafy Greens", ("Baby Spinach", "Spring Mix", "Chopped Kale", "Romaine Hearts"),
                        "EACH", (("142", "g"), ("312", "g")), "17.50", "GROCERY_STAPLE", True, (4, 8)),
        ProductTemplate("Vegetables", "Bell Peppers", ("Red", "Yellow", "Green", "Tri-Color"), "PER_KG",
                        (("1", "kg"),), "6.60", "GROCERY_STAPLE", True, (7, 12), 4680),
    ),
    "Bakery": (
        ProductTemplate("Bread", "Sandwich Bread", ("Whole Wheat", "White", "Multigrain", "Honey Oat"), "EACH",
                        (("567", "g"), ("680", "g")), "5.60", "GROCERY_STAPLE", True, (5, 9)),
        ProductTemplate("Bread", "Artisan Loaf", ("Sourdough", "Ciabatta", "Rye", "Olive"), "EACH",
                        (("454", "g"), ("680", "g")), "9.80", "GROCERY_STAPLE", True, (3, 5)),
        ProductTemplate("Pastry", "Croissants", ("Butter", "Chocolate", "Almond"), "EACH",
                        (("4", "ct"), ("6", "ct")), "1.30", "GROCERY_STAPLE", True, (2, 4)),
        ProductTemplate("Pastry", "Muffins", ("Blueberry", "Banana Nut", "Double Chocolate", "Bran"), "EACH",
                        (("4", "ct"), ("6", "ct")), "1.15", "GROCERY_STAPLE", True, (3, 5)),
        ProductTemplate("Bread", "Tortillas", ("Flour", "Corn", "Whole Wheat"), "EACH",
                        (("10", "ct"), ("20", "ct")), "0.36", "GROCERY_STAPLE", True, (14, 30)),
    ),
    "Deli & Prepared": (
        ProductTemplate("Hot Food", "Rotisserie Chicken", ("Classic", "Lemon Pepper", "BBQ"), "EACH",
                        (("1", "ct"),), "7.99", "PREPARED_FOOD", True, (1, 2)),
        ProductTemplate("Ready Meals", "Ready Meal", ("Chicken Tikka Masala", "Vegetable Lasagna",
                                                      "Beef Burrito Bowl", "Pad Thai"), "EACH",
                        (("400", "g"), ("680", "g")), "16.50", "PREPARED_FOOD", True, (2, 4)),
        ProductTemplate("Sliced Meats", "Sliced Deli Meat", ("Smoked Turkey", "Black Forest Ham",
                                                             "Genoa Salami", "Roast Beef"), "EACH",
                        (("198", "g"), ("340", "g")), "29.00", "GROCERY_STAPLE", True, (5, 10)),
        ProductTemplate("Salads", "Fresh Salad", ("Caesar", "Greek", "Quinoa", "Cobb"), "EACH",
                        (("255", "g"), ("454", "g")), "19.00", "PREPARED_FOOD", True, (1, 3)),
    ),
    "Meat & Seafood": (
        ProductTemplate("Poultry", "Chicken", ("Boneless Breasts", "Thighs", "Drumsticks", "Ground"), "EACH",
                        (("454", "g"), ("1.13", "kg")), "9.40", "GROCERY_STAPLE", True, (2, 4)),
        ProductTemplate("Beef", "Beef", ("Ground 85/15", "Ribeye Steak", "Sirloin Steak", "Stew Cubes"), "EACH",
                        (("454", "g"), ("680", "g")), "17.60", "GROCERY_STAPLE", True, (2, 4)),
        ProductTemplate("Seafood", "Fish Fillets", ("Atlantic Salmon", "Cod", "Tilapia", "Rainbow Trout"), "EACH",
                        (("340", "g"), ("454", "g")), "24.20", "GROCERY_STAPLE", True, (1, 3)),
        ProductTemplate("Pork", "Pork", ("Center-Cut Chops", "Tenderloin", "Thick-Cut Bacon"), "EACH",
                        (("454", "g"), ("680", "g")), "12.10", "GROCERY_STAPLE", True, (3, 7)),
    ),
    "Dairy & Eggs": (
        ProductTemplate("Milk", "Milk", ("Whole", "2% Reduced Fat", "Skim", "Lactose-Free 2%"), "EACH",
                        (("1.89", "l"), ("3.78", "l")), "1.20", "GROCERY_STAPLE", True, (10, 16)),
        ProductTemplate("Eggs", "Large Eggs", ("Grade A White", "Cage-Free Brown", "Pasture-Raised"), "EACH",
                        (("12", "ct"), ("18", "ct")), "0.36", "GROCERY_STAPLE", True, (21, 35)),
        ProductTemplate("Cheese", "Cheese", ("Sharp Cheddar Block", "Shredded Mozzarella", "Swiss Slices",
                                             "Parmesan Wedge", "Pepper Jack"), "EACH",
                        (("227", "g"), ("454", "g")), "17.60", "GROCERY_STAPLE", True, (30, 90)),
        ProductTemplate("Yogurt", "Greek Yogurt", ("Plain", "Vanilla", "Strawberry", "Honey"), "EACH",
                        (("907", "g"), ("150", "g")), "6.20", "GROCERY_STAPLE", True, (18, 30)),
        ProductTemplate("Butter", "Butter", ("Salted", "Unsalted", "European-Style Cultured"), "EACH",
                        (("454", "g"), ("227", "g")), "11.00", "GROCERY_STAPLE", True, (60, 120)),
    ),
    "Frozen": (
        ProductTemplate("Frozen Meals", "Frozen Pizza", ("Margherita", "Pepperoni", "Supreme", "Four Cheese"),
                        "EACH", (("425", "g"), ("765", "g")), "10.40", "GROCERY_STAPLE", True, (180, 365)),
        ProductTemplate("Frozen Produce", "Frozen Vegetables", ("Broccoli Florets", "Sweet Peas",
                                                                 "Mixed Stir-Fry", "Sweet Corn"), "EACH",
                        (("340", "g"), ("907", "g")), "5.30", "GROCERY_STAPLE", True, (240, 540)),
        ProductTemplate("Desserts", "Ice Cream", ("Vanilla Bean", "Chocolate Fudge", "Mint Chip",
                                                  "Salted Caramel"), "EACH",
                        (("1.42", "l"), ("473", "ml")), "4.10", "GROCERY_STAPLE", True, (120, 240)),
        ProductTemplate("Frozen Meals", "Frozen Breakfast", ("Waffles", "Breakfast Burritos",
                                                             "Pancakes"), "EACH",
                        (("8", "ct"), ("12", "ct")), "0.48", "GROCERY_STAPLE", True, (180, 365)),
    ),
    "Pantry": (
        ProductTemplate("Grains", "Rice", ("Long Grain White", "Jasmine", "Basmati", "Brown"), "EACH",
                        (("907", "g"), ("2.27", "kg")), "3.10", "GROCERY_STAPLE", False, (540, 900)),
        ProductTemplate("Pasta", "Dry Pasta", ("Spaghetti", "Penne Rigate", "Fusilli", "Rigatoni",
                                               "Whole Wheat Linguine"), "EACH",
                        (("454", "g"), ("907", "g")), "3.30", "GROCERY_STAPLE", False, (540, 730)),
        ProductTemplate("Canned Goods", "Canned Beans", ("Black", "Kidney", "Garbanzo", "Pinto"), "EACH",
                        (("439", "g"), ("822", "g")), "2.60", "GROCERY_STAPLE", False, (540, 1095)),
        ProductTemplate("Canned Goods", "Canned Tomatoes", ("Crushed", "Diced", "Whole Peeled", "Paste"), "EACH",
                        (("794", "g"), ("411", "g")), "3.20", "GROCERY_STAPLE", False, (540, 1095)),
        ProductTemplate("Breakfast", "Cereal", ("Honey Oat Clusters", "Bran Flakes", "Corn Flakes",
                                                "Frosted Squares"), "EACH",
                        (("340", "g"), ("510", "g")), "11.20", "GROCERY_STAPLE", False, (240, 365)),
        ProductTemplate("Condiments", "Olive Oil", ("Extra Virgin", "Light Tasting", "Organic Extra Virgin"),
                        "EACH", (("500", "ml"), ("1", "l")), "15.80", "GROCERY_STAPLE", False, (540, 730)),
        ProductTemplate("Condiments", "Peanut Butter", ("Creamy", "Crunchy", "Natural Creamy"), "EACH",
                        (("454", "g"), ("794", "g")), "7.60", "GROCERY_STAPLE", False, (270, 365)),
    ),
    "Snacks & Candy": (
        ProductTemplate("Chips", "Potato Chips", ("Sea Salt", "Salt & Vinegar", "BBQ", "Sour Cream & Onion"),
                        "EACH", (("227", "g"), ("78", "g")), "17.40", "GROCERY_STAPLE", False, (60, 120)),
        ProductTemplate("Candy", "Chocolate Bar", ("Milk Chocolate", "70% Dark", "Sea Salt Almond",
                                                   "Caramel Filled"), "EACH",
                        (("100", "g"), ("45", "g")), "32.00", "CANDY_CONFECTIONERY", False, (270, 540)),
        ProductTemplate("Candy", "Gummy Candy", ("Bears", "Sour Worms", "Fruit Rings"), "EACH",
                        (("142", "g"), ("312", "g")), "19.00", "CANDY_CONFECTIONERY", False, (270, 540)),
        ProductTemplate("Crackers", "Crackers", ("Whole Grain", "Water", "Cheddar", "Rosemary Sea Salt"), "EACH",
                        (("198", "g"), ("340", "g")), "16.50", "GROCERY_STAPLE", False, (180, 270)),
        ProductTemplate("Nuts", "Mixed Nuts", ("Lightly Salted", "Unsalted", "Honey Roasted"), "EACH",
                        (("283", "g"), ("567", "g")), "26.00", "GROCERY_STAPLE", False, (180, 365)),
    ),
    "Beverages": (
        ProductTemplate("Soft Drinks", "Sparkling Soda", ("Cola", "Lemon-Lime", "Root Beer", "Ginger Ale"), "EACH",
                        (("2", "l"), ("12", "ct")), "1.05", "SOFT_DRINK", False, (180, 270)),
        ProductTemplate("Water", "Spring Water", ("Still", "Sparkling", "Lemon Sparkling"), "EACH",
                        (("24", "ct"), ("1.5", "l")), "0.22", "GROCERY_STAPLE", False, (365, 730)),
        ProductTemplate("Juice", "Juice", ("Orange No Pulp", "Apple", "Cranberry Blend", "Grape"), "EACH",
                        (("1.54", "l"), ("2.63", "l")), "2.90", "GROCERY_STAPLE", True, (21, 60)),
        ProductTemplate("Coffee & Tea", "Ground Coffee", ("Medium Roast", "Dark Roast", "Decaf",
                                                          "Breakfast Blend"), "EACH",
                        (("340", "g"), ("680", "g")), "26.50", "GROCERY_STAPLE", False, (180, 365)),
        ProductTemplate("Energy", "Energy Drink", ("Original", "Sugar-Free", "Tropical"), "EACH",
                        (("4", "ct"), ("1", "ct")), "2.30", "SOFT_DRINK", False, (270, 365)),
    ),
    "Beer & Wine": (
        ProductTemplate("Beer", "Craft Beer", ("IPA", "Pale Ale", "Lager", "Stout", "Hefeweizen"), "EACH",
                        (("6", "ct"), ("12", "ct")), "1.85", "ALCOHOL", False, (120, 180)),
        ProductTemplate("Wine", "Wine", ("Cabernet Sauvignon", "Pinot Noir", "Chardonnay", "Sauvignon Blanc",
                                         "Rose"), "EACH",
                        (("750", "ml"), ("1.5", "l")), "18.60", "ALCOHOL", False, (365, 1095)),
    ),
    "Household": (
        ProductTemplate("Paper", "Paper Towels", ("Select-A-Size", "Ultra Absorbent"), "EACH",
                        (("6", "ct"), ("12", "ct")), "1.95", "GENERAL_MERCHANDISE", False, (1095, 1825)),
        ProductTemplate("Cleaning", "Dish Soap", ("Original", "Lemon", "Free & Clear"), "EACH",
                        (("562", "ml"), ("1.1", "l")), "6.40", "GENERAL_MERCHANDISE", False, (730, 1095)),
        ProductTemplate("Laundry", "Laundry Detergent", ("Fresh Scent", "Free & Clear", "Lavender"), "EACH",
                        (("2.72", "l"), ("4.43", "l")), "4.30", "GENERAL_MERCHANDISE", False, (730, 1095)),
        ProductTemplate("Storage", "Trash Bags", ("13 Gallon Kitchen", "30 Gallon Outdoor"), "EACH",
                        (("40", "ct"), ("80", "ct")), "0.25", "GENERAL_MERCHANDISE", False, (1825, 3650)),
    ),
    "Personal Care": (
        ProductTemplate("Oral Care", "Toothpaste", ("Whitening", "Sensitive", "Cavity Protection"), "EACH",
                        (("119", "g"), ("170", "g")), "34.00", "GENERAL_MERCHANDISE", False, (540, 900)),
        ProductTemplate("Hair Care", "Shampoo", ("Moisturizing", "Clarifying", "2-in-1"), "EACH",
                        (("355", "ml"), ("750", "ml")), "18.50", "GENERAL_MERCHANDISE", False, (730, 1095)),
        ProductTemplate("Bath", "Body Wash", ("Oatmeal", "Eucalyptus Mint", "Unscented"), "EACH",
                        (("532", "ml"), ("946", "ml")), "13.00", "GENERAL_MERCHANDISE", False, (730, 1095)),
    ),
}

CATEGORY_CODE: dict[str, str] = {
    "Produce": "PRD", "Bakery": "BAK", "Deli & Prepared": "DEL", "Meat & Seafood": "MSF",
    "Dairy & Eggs": "DRY", "Frozen": "FRZ", "Pantry": "PAN", "Snacks & Candy": "SNK",
    "Beverages": "BEV", "Beer & Wine": "ALC", "Household": "HHD", "Personal Care": "PCR",
}

# Category weights reflect typical assortment share in a mid-size supermarket.
CATEGORY_WEIGHTS: dict[str, int] = {
    "Produce": 12, "Bakery": 7, "Deli & Prepared": 6, "Meat & Seafood": 8, "Dairy & Eggs": 10,
    "Frozen": 9, "Pantry": 14, "Snacks & Candy": 9, "Beverages": 9, "Beer & Wine": 5,
    "Household": 6, "Personal Care": 5,
}

PRICE_ENDINGS: Sequence[Decimal] = (Decimal("0.29"), Decimal("0.49"), Decimal("0.79"), Decimal("0.99"))


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def upc_check_digit(eleven_digits: str) -> str:
    """Return the UPC-A check digit for an 11-digit payload (GS1 mod-10)."""
    if len(eleven_digits) != 11 or not eleven_digits.isdigit():
        raise ValueError(f"UPC payload must be 11 digits, got {eleven_digits!r}")
    odd_sum = sum(int(d) for d in eleven_digits[0::2])
    even_sum = sum(int(d) for d in eleven_digits[1::2])
    total = odd_sum * 3 + even_sum
    return str((10 - (total % 10)) % 10)


def make_upc(rng: random.Random, manufacturer_prefix: str, used: set[str]) -> str:
    """Create a unique 12-digit UPC-A for a manufacturer prefix (6 digits)."""
    for _ in range(10_000):
        item_ref = f"{rng.randint(0, 99_999):05d}"
        payload = f"0{manufacturer_prefix}{item_ref}"[:11]
        upc = payload + upc_check_digit(payload)
        if upc not in used:
            used.add(upc)
            return upc
    raise RuntimeError("Unable to allocate a unique UPC after 10,000 attempts")


def psychological_price(raw: Decimal) -> Decimal:
    """Snap a raw price to the closest .29/.49/.79/.99 ending (minimum 0.49)."""
    raw = max(raw, Decimal("0.49"))
    whole = raw.to_integral_value(rounding=ROUND_FLOOR)
    candidates = [whole - 1 + e for e in PRICE_ENDINGS] + [whole + e for e in PRICE_ENDINGS]
    candidates = [c for c in candidates if c >= Decimal("0.49")]
    best = min(candidates, key=lambda c: (abs(c - raw), c))
    return best.quantize(CENT, rounding=ROUND_HALF_UP)


def measure_in_base(value: Decimal, unit: str) -> tuple[Decimal, str]:
    """Convert a net-content measure into its base unit (kg, l, or ct)."""
    if unit == "g":
        return value / Decimal(1000), "kg"
    if unit == "kg":
        return value, "kg"
    if unit == "ml":
        return value / Decimal(1000), "l"
    if unit == "l":
        return value, "l"
    if unit == "ct":
        return value, "ct"
    raise ValueError(f"Unsupported unit: {unit}")


def build_tax_map(tax_class: str) -> dict[str, str]:
    """Return {jurisdiction_code: rate_string} for a tax class."""
    if tax_class not in TAX_CLASSES:
        raise ValueError(f"Unknown tax class {tax_class}")
    return {code: str(Decimal(j["rates"][tax_class]).quantize(RATE_QUANT))
            for code, j in JURISDICTIONS.items()}


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_promotion(rng: random.Random, unit_price: Decimal, pricing_unit: str, anchor: date,
                    promo_seq: int) -> dict[str, Any] | None:
    """Return a loyalty promotion or None. ~34% of items get one."""
    if rng.random() > 0.34:
        return None

    if pricing_unit == "PER_KG":
        promo_types = ["PERCENT_OFF", "AMOUNT_OFF"]
    else:
        promo_types = ["PERCENT_OFF", "AMOUNT_OFF", "BOGO", "MULTI_BUY"]
    promo_type = rng.choices(promo_types, weights=[40, 25, 15, 20][: len(promo_types)], k=1)[0]

    # Date window: 80% active today, 10% expired, 10% upcoming.
    roll = rng.random()
    if roll < 0.80:
        start = anchor - timedelta(days=rng.randint(0, 10))
        end = anchor + timedelta(days=rng.randint(1, 21))
    elif roll < 0.90:
        end = anchor - timedelta(days=rng.randint(1, 14))
        start = end - timedelta(days=rng.randint(7, 21))
    else:
        start = anchor + timedelta(days=rng.randint(1, 10))
        end = start + timedelta(days=rng.randint(7, 21))

    funded_by = "MANUFACTURER" if rng.random() < 0.20 else "STORE"
    promo: dict[str, Any] = {
        "promo_id": f"LOY-{anchor.year}-{promo_seq:05d}",
        "type": promo_type,
        "funded_by": funded_by,
        "member_only": rng.random() < 0.75,
        "valid_from": iso_utc(datetime.combine(start, time(0, 0), tzinfo=timezone.utc)),
        "valid_until": iso_utc(datetime.combine(end, time(23, 59, 59), tzinfo=timezone.utc)),
        "stackable": False,
        "max_redemptions_per_transaction": rng.choice([None, 2, 4, 6]),
    }

    if promo_type == "PERCENT_OFF":
        pct = Decimal(rng.choice([5, 10, 15, 20, 25, 30]))
        promo.update({"percent_off": str(pct.quantize(Decimal("0.01"))), "min_quantity": 1,
                      "description": f"{pct}% off with loyalty card"})
    elif promo_type == "AMOUNT_OFF":
        cap = (unit_price * Decimal("0.35")).quantize(CENT, rounding=ROUND_HALF_UP)
        choices = [a for a in (Decimal("0.25"), Decimal("0.50"), Decimal("0.75"), Decimal("1.00"),
                               Decimal("1.50"), Decimal("2.00")) if a <= cap]
        amount = choices[-1] if choices else max(Decimal("0.10"), cap)
        unit_label = "per kg" if pricing_unit == "PER_KG" else "each"
        promo.update({"amount_off": str(amount.quantize(CENT)), "min_quantity": 1,
                      "description": f"${amount.quantize(CENT)} off {unit_label}"})
    elif promo_type == "BOGO":
        get_pct = Decimal(rng.choice([50, 100]))
        promo.update({"buy_quantity": 1, "get_quantity": 1, "get_percent_off": str(get_pct.quantize(Decimal("0.01"))),
                      "min_quantity": 2,
                      "description": "Buy 1 get 1 free" if get_pct == 100 else "Buy 1 get 1 50% off"})
    else:  # MULTI_BUY
        bundle_qty = rng.choice([2, 3, 4])
        bundle_price = psychological_price(unit_price * bundle_qty * Decimal("0.85"))
        if bundle_price >= unit_price * bundle_qty:
            bundle_price = (unit_price * bundle_qty - Decimal("0.50")).quantize(CENT)
        promo.update({"bundle_quantity": bundle_qty, "bundle_price": str(bundle_price), "min_quantity": bundle_qty,
                      "description": f"{bundle_qty} for ${bundle_price}"})
    return promo


def build_location(rng: random.Random, category: str, used_tokens: set[str]) -> dict[str, Any]:
    zone, aisle_lo, aisle_hi, shelves, bays = ZONE_LAYOUT[category]
    for _ in range(5_000):
        aisle = rng.randint(aisle_lo, aisle_hi)
        shelf = rng.randint(1, shelves)
        bay = rng.randint(1, bays)
        token = f"Z{zone}-A{aisle:02d}-S{shelf}-B{bay:02d}"
        if token not in used_tokens:
            used_tokens.add(token)
            return {"aisle_token": token, "zone": zone, "aisle": aisle, "shelf": shelf, "bay": bay,
                    "side": "L" if bay % 2 else "R"}
    raise RuntimeError(f"Out of shelf locations for category {category}")


# --------------------------------------------------------------------------- #
# Generator                                                                   #
# --------------------------------------------------------------------------- #
def generate_catalog(count: int, seed: int, anchor: date) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)

    categories = list(CATEGORY_WEIGHTS.keys())
    weights = [CATEGORY_WEIGHTS[c] for c in categories]

    used_skus: set[str] = set()
    used_names: set[str] = set()
    used_upcs: set[str] = set()
    used_plus: set[str] = set()
    used_tokens: set[str] = set()
    manufacturer_prefixes: dict[str, str] = {}
    sku_counters: dict[str, int] = {}

    records: list[dict[str, Any]] = []
    promo_seq = 0
    attempts = 0
    max_attempts = count * 200

    while len(records) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could only build {len(records)} unique records after {max_attempts} attempts; "
                "extend CATALOG_TEMPLATES to support a larger --count."
            )

        category = rng.choices(categories, weights=weights, k=1)[0]
        template = rng.choice(CATALOG_TEMPLATES[category])
        variant = rng.choice(template.variants)
        brand_pool = BRANDS_BY_SUBCATEGORY.get((category, template.subcategory), BRANDS_BY_CATEGORY[category])
        brand, tier = rng.choice(brand_pool)
        size_value_str, size_unit = rng.choice(template.sizes)
        size_value = Decimal(size_value_str)

        if template.pricing_unit == "PER_KG":
            display_size = "per kg"
        elif size_unit == "ct":
            display_size = f"{size_value.normalize():f} ct"
        else:
            display_size = f"{size_value.normalize():f} {size_unit}"

        product_name = f"{brand} {variant} {template.base_name} {display_size}".replace("  ", " ")
        if product_name in used_names:
            continue

        base_measure, base_unit = measure_in_base(size_value, size_unit)
        jitter = Decimal(str(round(rng.uniform(0.92, 1.12), 4)))
        raw_price = Decimal(template.base_price_per_measure) * base_measure * TIER_MULTIPLIER[tier] * jitter
        if "Organic" in variant or "Pasture" in variant or "Heirloom" in variant:
            raw_price *= Decimal("1.28")
        unit_price = psychological_price(raw_price)

        # Identity: PLU for loose produce, UPC for packaged goods.
        upc: str | None = None
        plu: str | None = None
        if template.plu_base is not None and template.pricing_unit == "PER_KG":
            base_plu = template.plu_base + template.variants.index(variant)
            plu_candidate = f"9{base_plu}" if "Organic" in variant else f"{base_plu}"
            # A PLU identifies a commodity, so the store maps each PLU to exactly
            # one SKU; a second brand of the same commodity is skipped.
            if plu_candidate in used_plus:
                continue
            plu = plu_candidate
            used_plus.add(plu)
        else:
            if brand not in manufacturer_prefixes:
                manufacturer_prefixes[brand] = f"{rng.randint(10_000, 99_999):05d}"
            upc = make_upc(rng, manufacturer_prefixes[brand], used_upcs)

        sku_prefix = f"{CATEGORY_CODE[category]}-{template.subcategory[:3].upper()}"
        sku_counters[sku_prefix] = sku_counters.get(sku_prefix, 0) + 1
        sku = f"{sku_prefix}-{sku_counters[sku_prefix]:05d}"
        if sku in used_skus:
            continue

        price_per_measure = (unit_price / base_measure).quantize(CENT, rounding=ROUND_HALF_UP) \
            if template.pricing_unit == "EACH" else unit_price

        promo_candidate = build_promotion(rng, unit_price, template.pricing_unit, anchor, promo_seq + 1)
        if promo_candidate is not None:
            promo_seq += 1

        location = build_location(rng, category, used_tokens)
        shelf_life = rng.randint(*template.shelf_life_days)
        last_update = datetime.combine(anchor - timedelta(days=rng.randint(0, 45)),
                                       time(rng.randint(3, 6), rng.choice([0, 15, 30, 45])),
                                       tzinfo=timezone.utc)

        deposit_fee = "0.00"
        if category in ("Beverages", "Beer & Wine") and template.subcategory in ("Soft Drinks", "Water", "Energy", "Beer", "Wine"):
            deposit_fee = "0.05" if size_unit in ("ml", "g") and size_value < Decimal("710") else "0.10"

        dietary_flags: list[str] = []
        is_organic = "Organic" in variant or "Sunfield Organics" in brand
        if is_organic:
            dietary_flags.append("ORGANIC")

        if category == "Produce":
            dietary_flags.extend(["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE", "NUT_FREE"])
        elif category == "Dairy & Eggs":
            if "Almond" in variant or "Oat" in variant or "Soy" in variant:
                dietary_flags.extend(["VEGAN", "VEGETARIAN", "DAIRY_FREE", "GLUTEN_FREE"])
            elif template.subcategory == "Eggs":
                dietary_flags.extend(["VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE", "NUT_FREE"])
            else:
                dietary_flags.extend(["VEGETARIAN", "GLUTEN_FREE", "NUT_FREE"])
        elif category == "Meat & Seafood":
            dietary_flags.extend(["GLUTEN_FREE", "DAIRY_FREE", "NUT_FREE"])
        elif category == "Bakery":
            if "Gluten-Free" in variant or "Gluten Free" in variant:
                dietary_flags.extend(["GLUTEN_FREE", "VEGETARIAN", "DAIRY_FREE"])
            else:
                dietary_flags.extend(["VEGETARIAN"])
        elif category == "Beverages":
            dietary_flags.extend(["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE", "NUT_FREE"])
        elif category == "Snacks & Candy":
            if "Nut" in template.base_name or "Nut" in variant:
                dietary_flags.extend(["VEGETARIAN", "GLUTEN_FREE"])
            elif "Chocolate" in template.base_name or "Candy" in template.base_name:
                dietary_flags.extend(["VEGETARIAN", "GLUTEN_FREE"])
            else:
                dietary_flags.extend(["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"])
        elif category == "Pantry":
            if "Pasta" in template.base_name:
                if "Gluten-Free" in variant:
                    dietary_flags.extend(["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE"])
                else:
                    dietary_flags.extend(["VEGAN", "VEGETARIAN", "DAIRY_FREE"])
            elif "Beans" in template.base_name or "Rice" in template.base_name:
                dietary_flags.extend(["VEGAN", "VEGETARIAN", "GLUTEN_FREE", "DAIRY_FREE", "NUT_FREE"])
            else:
                dietary_flags.extend(["VEGETARIAN", "DAIRY_FREE"])

        if rng.random() < 0.25:
            dietary_flags.append("KOSHER")
        dietary_flags = sorted(set(dietary_flags))

        record: dict[str, Any] = {
            "sku": sku,
            "upc": upc,
            "plu_code": plu,
            "product_name": product_name,
            "brand": brand,
            "brand_tier": tier,
            "category": category,
            "subcategory": template.subcategory,
            "product_family": template.base_name,
            "variant": variant,
            "unit_price": str(unit_price),
            "currency": CURRENCY,
            "pricing_unit": template.pricing_unit,
            "net_content": {
                "value": str(size_value.quantize(MEASURE_QUANT)),
                "unit": "kg" if template.pricing_unit == "PER_KG" else size_unit,
            },
            "comparison_price": {
                "value": str(price_per_measure),
                "per": base_unit if template.pricing_unit == "EACH" else "kg",
            },
            "tax_class": template.tax_class,
            "localized_tax_rates": build_tax_map(template.tax_class),
            "tax_rates_effective_date": anchor.replace(day=1).isoformat(),
            "loyalty_discount": promo_candidate,
            "bottle_deposit_fee": deposit_fee,
            "dietary_flags": dietary_flags,
            "aisle_token": location["aisle_token"],
            "shelf_location": location,
            "perishable": template.perishable,
            "shelf_life_days": shelf_life,
            "age_restricted": template.tax_class == "ALCOHOL",
            "is_active": rng.random() > 0.02,
            "last_price_update": iso_utc(last_update),
        }
        used_skus.add(sku)
        used_names.add(product_name)
        records.append(record)

    records.sort(key=lambda r: r["sku"])
    return records


def validate_catalog(records: list[dict[str, Any]]) -> None:
    """Defensive self-check executed before the file is written."""
    seen_sku: set[str] = set()
    seen_name: set[str] = set()
    seen_code: set[str] = set()
    for rec in records:
        if rec["sku"] in seen_sku:
            raise AssertionError(f"Duplicate SKU {rec['sku']}")
        if rec["product_name"] in seen_name:
            raise AssertionError(f"Duplicate product name {rec['product_name']}")
        code = rec["upc"] or rec["plu_code"]
        if not code or code in seen_code:
            raise AssertionError(f"Missing or duplicate UPC/PLU for {rec['sku']}")
        if rec["upc"] is not None:
            upc = rec["upc"]
            if len(upc) != 12 or upc_check_digit(upc[:11]) != upc[11]:
                raise AssertionError(f"Invalid UPC check digit for {rec['sku']}: {upc}")
        price = Decimal(rec["unit_price"])
        if price <= 0:
            raise AssertionError(f"Non-positive price for {rec['sku']}")
        if set(rec["localized_tax_rates"]) != set(JURISDICTIONS):
            raise AssertionError(f"Incomplete tax map for {rec['sku']}")
        for rate in rec["localized_tax_rates"].values():
            if not (Decimal("0") <= Decimal(rate) < Decimal("0.25")):
                raise AssertionError(f"Implausible tax rate {rate} on {rec['sku']}")
        seen_sku.add(rec["sku"])
        seen_name.add(rec["product_name"])
        seen_code.add(code)


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    """Write JSON atomically so a crash never leaves a half-written catalog."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".catalog-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def build_payload(count: int, seed: int, anchor: date) -> dict[str, Any]:
    records = generate_catalog(count, seed, anchor)
    validate_catalog(records)
    return {
        "metadata": {
            "dataset": "grocery_retail_catalog",
            "schema_version": SCHEMA_VERSION,
            "record_count": len(records),
            "seed": seed,
            "anchor_date": anchor.isoformat(),
            "currency": CURRENCY,
            "generated_by": "dataset_generator.py",
            "tax_disclaimer": "Illustrative combined sales-tax rates; not authoritative tax content.",
            "jurisdictions": {code: {"label": j["label"], "rates": j["rates"]} for code, j in JURISDICTIONS.items()},
        },
        "items": records,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the grocery retail catalog dataset.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of SKUs (default 500)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for reproducibility")
    parser.add_argument("--output", default=DATASET_FILENAME, help="Output JSON path")
    parser.add_argument("--anchor-date", default=None,
                        help="ISO date promotions are centred on (default: today, UTC)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    anchor = date.fromisoformat(args.anchor_date) if args.anchor_date else datetime.now(timezone.utc).date()
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    items = payload["items"]
    promo_count = sum(1 for i in items if i["loyalty_discount"])
    by_cat: dict[str, int] = {}
    for item in items:
        by_cat[item["category"]] = by_cat.get(item["category"], 0) + 1
    print(f"Wrote {len(items)} SKUs to {args.output} (seed={args.seed}, anchor={anchor.isoformat()})")
    print(f"  items with loyalty promotions: {promo_count}")
    for cat in sorted(by_cat):
        print(f"  {cat:<18} {by_cat[cat]:>4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
