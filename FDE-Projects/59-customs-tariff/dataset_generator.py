"""
dataset_generator.py -- Customs Tariff, Valuation, Origin and Quota
===================================================================

Builds six months of import declarations into a European-style customs territory:
6,500 entries from 380 importers buying from 320 suppliers in 24 origins, against
a tariff of 28 commodity codes, eight preferential agreements with their own
product-specific rules of origin, twelve tariff-rate quotas run first come first
served, three anti-dumping measures and a steel safeguard.

A duty figure is the end of a chain, not a lookup. The customs value has to be
built up from the invoice through the additions the valuation agreement requires
and the deductions it allows. The code has to exist and match the goods. The
preference, if one is claimed, has to survive an agreement that is in force, a
product-specific rule, a tolerance, and a proof that is of an accepted type and
still valid. The quota, if one is claimed, has to still have a balance on the day
the entry was accepted -- which depends on every entry accepted before it. Only
then is there a rate to multiply by.

Scenarios seeded into the period
--------------------------------
CLEAN                     an entry that assesses cleanly at the third-country rate
UNKNOWN_CODE              a commodity code that is not in the tariff
MISCLASSIFIED             a code whose chapter does not match the goods
NO_SUPPLEMENTARY_UNIT     a specific duty with nothing to multiply
LOW_VALUE                 a declared value under the benchmark for the goods
ROYALTY_OMITTED           a royalty that is a condition of sale and was left out
DEDUCTION                 a deduction the valuation agreement does allow
ODD_FREIGHT               freight per kilogram outside any plausible band
NO_AGREEMENT              a preference claimed from an origin with no agreement
NOT_IN_FORCE              a preference claimed before the agreement applied
RULE_FAILED               a product-specific rule the goods do not meet
TOLERANCE                 a rule failed but saved by the de minimis
NO_PROOF                  a preference claimed with no proof at all
EXPIRED_PROOF             a proof outside its validity
WRONG_PROOF               a proof of a type the agreement does not accept
PREFERENCE                a preference that holds
QUOTA_WRONG               a quota claimed that does not cover the goods
QUOTA_RUN                 a claim on a quota that runs out during the period
ANTI_DUMPING              goods subject to a definitive anti-dumping duty
UNKNOWN_EXPORTER          an exporter not named in the measure, so the residual
SAFEGUARD                 steel beyond the safeguard quota
UNDERPAID                 less duty tendered than the assessment comes to

Every record carries ``synthetic_scenario`` and ``synthetic_expected_flags``. The
expected flags are derived by running the published rules over each record's own
numbers and over the quota position on its own date -- never copied from the label.
"""

from collections import defaultdict

import argparse
import json
import math
import os
import random
import sys
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "customs_declarations.json"
DEFAULT_COUNT = 6500
DEFAULT_SEED = 592026
SCHEMA_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Policy constants, single-sourced into the dataset                           #
# --------------------------------------------------------------------------- #
PERIOD_DAYS = 182
IMPORTER_COUNT = 380
EXPORTER_COUNT = 320
# The de minimis tolerance in the pan-Euro-Mediterranean rules: a product can
# still qualify when a small share of its materials fail the rule, and textiles
# get a wider allowance than everything else.
GENERAL_TOLERANCE_PCT = 10.0
TEXTILE_TOLERANCE_PCT = 15.0
TEXTILE_CHAPTERS = ("50", "51", "52", "53", "54", "55", "56", "57", "58", "59",
                    "60", "61", "62", "63")
ORIGIN_PROOF_VALIDITY_DAYS = 365
QUOTA_CRITICAL_SHARE = 0.10
QUOTA_CRITICAL_SECURITY_PCT = 100.0
SAFEGUARD_OUT_OF_QUOTA_PCT = 25.0
FREIGHT_LOW_PER_KG = 0.01
FREIGHT_HIGH_PER_KG = 9.0
VALUE_BENCHMARK_TOLERANCE = 0.55
DUTY_UNDERPAYMENT_TOLERANCE_EUR = 1.0
STANDARD_VAT_PCT = 20.0

# --------------------------------------------------------------------------- #
# Reference data                                                              #
# --------------------------------------------------------------------------- #
# Commodity code, description, chapter, goods category, duty type, ad valorem
# rate, specific amount, specific unit, excise code, benchmark value in euros a
# kilogram.
TARIFF_LINES = [
    ("02071410", "Frozen boneless cuts of fowls of the species Gallus domesticus",
     "02", "MEAT", "SPECIFIC", 0.0, 102.4, "EUR_PER_100KG", None, 2.4),
    ("04069069", "Cheese, other, of a fat content not exceeding 40 percent",
     "04", "DAIRY", "SPECIFIC", 0.0, 185.2, "EUR_PER_100KG", None, 5.1),
    ("08039010", "Bananas, fresh, other than plantains", "08", "FRUIT",
     "SPECIFIC", 0.0, 114.0, "EUR_PER_1000KG", None, 0.75),
    ("10059000", "Maize, other than seed", "10", "CEREALS", "SPECIFIC", 0.0, 94.0,
     "EUR_PER_1000KG", None, 0.26),
    ("16041319", "Sardines, prepared or preserved, other", "16", "FISH",
     "AD_VALOREM", 12.5, 0.0, None, None, 3.8),
    ("17011410", "Raw cane sugar for refining", "17", "SUGAR", "SPECIFIC", 0.0,
     33.9, "EUR_PER_100KG", None, 0.46),
    ("20098999", "Juice of any other single fruit or vegetable", "20",
     "FOOD_PREP", "COMPOUND", 33.6, 20.6, "EUR_PER_100KG", None, 1.9),
    ("22042176", "Wine of fresh grapes in containers holding 2 litres or less",
     "22", "WINE", "SPECIFIC", 0.0, 15.4, "EUR_PER_HL", "WINE", 4.6),
    ("22071000", "Undenatured ethyl alcohol of an alcoholic strength of 80 "
     "percent volume or higher", "22", "SPIRITS", "SPECIFIC", 0.0, 19.2,
     "EUR_PER_HL", "SPIRITS", 2.2),
    ("24022090", "Cigarettes containing tobacco, other", "24", "TOBACCO",
     "AD_VALOREM", 57.6, 0.0, None, "CIGARETTES", 38.0),
    ("27101245", "Light oils, motor spirit, unleaded", "27", "FUEL",
     "AD_VALOREM", 4.7, 0.0, None, "PETROL", 0.72),
    ("30049000", "Medicaments put up in measured doses, other", "30", "PHARMA",
     "AD_VALOREM", 0.0, 0.0, None, None, 94.0),
    ("39269097", "Articles of plastics, other", "39", "PLASTICS", "AD_VALOREM",
     6.5, 0.0, None, None, 4.2),
    ("42022210", "Handbags with outer surface of plastic sheeting", "42",
     "LEATHER_GOODS", "AD_VALOREM", 9.7, 0.0, None, None, 17.0),
    ("61091000", "T-shirts and singlets of cotton, knitted or crocheted", "61",
     "TEXTILES", "AD_VALOREM", 12.0, 0.0, None, None, 9.5),
    ("62034231", "Men's or boys' trousers of cotton denim", "62", "TEXTILES",
     "AD_VALOREM", 12.0, 0.0, None, None, 13.0),
    ("64039911", "Footwear with outer soles of rubber and uppers of leather",
     "64", "FOOTWEAR", "AD_VALOREM", 8.0, 0.0, None, None, 21.0),
    ("72085190", "Flat-rolled products of iron, hot-rolled, thickness over 10 "
     "millimetres", "72", "STEEL", "AD_VALOREM", 0.0, 0.0, None, None, 0.68),
    ("73181590", "Threaded screws and bolts of iron or steel, other", "73",
     "FASTENERS", "AD_VALOREM", 3.7, 0.0, None, None, 3.4),
    ("76061192", "Aluminium plates, sheets and strip of non-alloy aluminium",
     "76", "ALUMINIUM", "AD_VALOREM", 7.5, 0.0, None, None, 2.9),
    ("84713000", "Portable automatic data-processing machines", "84",
     "ELECTRONICS", "AD_VALOREM", 0.0, 0.0, None, None, 420.0),
    ("85171300", "Smartphones", "85", "ELECTRONICS", "AD_VALOREM", 0.0, 0.0,
     None, None, 230.0),
    ("85414300", "Photovoltaic cells assembled in modules", "85", "ELECTRONICS",
     "AD_VALOREM", 0.0, 0.0, None, None, 0.24),
    ("87032319", "Motor cars with spark-ignition engines of 1500 to 3000 cubic "
     "centimetres, new", "87", "VEHICLES", "AD_VALOREM", 10.0, 0.0, None, None,
     14.0),
    ("87089935", "Parts and accessories of motor vehicles, other", "87",
     "VEHICLE_PARTS", "AD_VALOREM", 3.0, 0.0, None, None, 7.3),
    ("94036010", "Wooden furniture for dining rooms and living rooms", "94",
     "FURNITURE", "AD_VALOREM", 0.0, 0.0, None, None, 6.4),
    ("95030075", "Toys, plastic scale models and similar recreational models",
     "95", "TOYS", "AD_VALOREM", 4.7, 0.0, None, None, 5.6),
    ("90183900", "Needles, catheters, cannulae and the like", "90", "MEDICAL",
     "AD_VALOREM", 0.0, 0.0, None, None, 38.0),
]

# Excise code, basis, rate in euros per unit.
EXCISE_RATES = [
    ("WINE", "EUR_PER_HL", 0.0), ("SPIRITS", "EUR_PER_HL_PURE_ALCOHOL", 1_550.0),
    ("CIGARETTES", "EUR_PER_1000_ITEMS", 119.0),
    ("PETROL", "EUR_PER_1000_LITRES", 421.0),
]

# Goods category to value added tax treatment.
VAT_TREATMENTS = [
    ("STANDARD", 20.0, "The standard rate."),
    ("REDUCED", 5.0, "A reduced rate for a listed category."),
    ("ZERO", 0.0, "Zero rated on importation."),
]
VAT_BY_CATEGORY = {
    "MEAT": "REDUCED", "DAIRY": "REDUCED", "FRUIT": "ZERO", "CEREALS": "ZERO",
    "FISH": "REDUCED", "SUGAR": "ZERO", "FOOD_PREP": "REDUCED",
    "PHARMA": "ZERO", "MEDICAL": "ZERO",
}

COUNTRIES = [
    ("GB", "United Kingdom"), ("CA", "Canada"), ("JP", "Japan"),
    ("KR", "Korea, Republic of"), ("VN", "Viet Nam"), ("CH", "Switzerland"),
    ("TR", "Turkey"), ("BD", "Bangladesh"), ("KH", "Cambodia"),
    ("PK", "Pakistan"), ("NO", "Norway"), ("SG", "Singapore"),
    ("CN", "China"), ("US", "United States"), ("IN", "India"),
    ("BR", "Brazil"), ("TH", "Thailand"), ("MY", "Malaysia"),
    ("ID", "Indonesia"), ("TW", "Taiwan"), ("MX", "Mexico"),
    ("ZA", "South Africa"), ("AU", "Australia"), ("UA", "Ukraine"),
    ("NZ", "New Zealand"), ("MA", "Morocco"),
]

# Agreement, name, origins it covers, the date it began to apply, the proofs it
# accepts.
AGREEMENTS = [
    ("TCA", "Trade and Cooperation Agreement", ["GB"], "2021-01-01",
     ["STATEMENT_ON_ORIGIN", "IMPORTERS_KNOWLEDGE"]),
    ("CETA", "Comprehensive Economic and Trade Agreement", ["CA"], "2017-09-21",
     ["ORIGIN_DECLARATION"]),
    ("EPA_JP", "Economic Partnership Agreement with Japan", ["JP"], "2019-02-01",
     ["STATEMENT_ON_ORIGIN", "IMPORTERS_KNOWLEDGE"]),
    ("FTA_KR", "Free Trade Agreement with Korea", ["KR"], "2011-07-01",
     ["ORIGIN_DECLARATION"]),
    ("FTA_VN", "Free Trade Agreement with Viet Nam", ["VN"], "2020-08-01",
     ["EUR1", "ORIGIN_DECLARATION"]),
    ("EFTA", "Agreement with the European Free Trade Association", ["CH", "NO"],
     "1973-01-01", ["EUR1", "INVOICE_DECLARATION"]),
    ("CUSTOMS_UNION_TR", "Customs union with Turkey", ["TR"], "1996-01-01",
     ["ATR", "EUR1"]),
    ("GSP", "Generalised Scheme of Preferences", ["BD", "KH", "PK"],
     "2014-01-01", ["REX_STATEMENT"]),
]

# Agreement, chapter, rule type, the largest share of non-originating material
# the rule allows. A null chapter is the agreement's default rule.
ORIGIN_RULES = [
    ("TCA", None, "CTH", None), ("TCA", "87", "MAXNOM", 45.0),
    ("TCA", "61", "CTH", None), ("TCA", "62", "CTH", None),
    ("CETA", None, "CTH", None), ("CETA", "87", "MAXNOM", 50.0),
    ("EPA_JP", None, "MAXNOM", 45.0), ("EPA_JP", "85", "CTSH", None),
    ("FTA_KR", None, "MAXNOM", 45.0), ("FTA_KR", "87", "MAXNOM", 45.0),
    ("FTA_VN", None, "CTH", None), ("FTA_VN", "61", "WO", None),
    ("FTA_VN", "62", "WO", None),
    ("EFTA", None, "CTH", None), ("EFTA", "22", "WO", None),
    ("CUSTOMS_UNION_TR", None, "CTSH", None),
    ("GSP", None, "MAXNOM", 50.0), ("GSP", "61", "CTH", None),
    ("GSP", "62", "CTH", None),
]

# Preferential rates: agreement, commodity code or null for every code, the ad
# valorem rate and the specific amount the preference gives.
PREFERENTIAL_RATES = [
    ("TCA", None, 0.0, 0.0), ("CETA", None, 0.0, 0.0),
    ("EPA_JP", None, 0.0, 0.0), ("FTA_KR", None, 0.0, 0.0),
    ("FTA_VN", None, 0.0, 0.0), ("EFTA", None, 0.0, 0.0),
    ("CUSTOMS_UNION_TR", None, 0.0, 0.0),
    ("GSP", None, None, None),
]
# The Generalised Scheme of Preferences reduces rather than removes: ad valorem
# rates drop by 3.5 percentage points and specific rates by thirty per cent.
GSP_AD_VALOREM_REDUCTION_POINTS = 3.5
GSP_SPECIFIC_REDUCTION_SHARE = 0.30

# Order number, description, the codes and origins it covers, the volume and its
# unit, the in-quota ad valorem rate and specific amount.
QUOTAS = [
    ("09.4001", "Frozen poultry cuts", ["02071410"], ["BR", "TH"], 42_000.0,
     "KG", 0.0, 0.0),
    ("09.4015", "Cheese, other", ["04069069"], ["NZ", "CH", "US"], 18_000.0,
     "KG", 0.0, 0.0),
    ("09.4102", "Raw cane sugar for refining", ["17011410"], ["BR", "ZA", "IN"],
     95_000.0, "KG", 0.0, 9.8),
    ("09.4120", "Maize", ["10059000"], ["UA", "US", "BR"], 240_000.0, "KG", 0.0,
     0.0),
    ("09.4211", "Prepared sardines", ["16041319"], ["TH", "MA", "ID"], 9_500.0,
     "KG", 6.0, 0.0),
    ("09.4305", "Fruit and vegetable juices", ["20098999"], ["BR", "TR", "ZA"],
     14_000.0, "KG", 12.0, 0.0),
    ("09.4420", "Hot-rolled flat steel", ["72085190"], ["IN", "TR", "KR", "TW"],
     620_000.0, "KG", 0.0, 0.0),
    ("09.4512", "Aluminium plates and sheets", ["76061192"], ["CN", "TR"],
     150_000.0, "KG", 0.0, 0.0),
    ("09.4631", "Cotton t-shirts", ["61091000"], ["BD", "PK", "KH"], 36_000.0,
     "KG", 4.0, 0.0),
    ("09.4702", "Wooden furniture", ["94036010"], ["VN", "MY", "ID"], 85_000.0,
     "KG", 0.0, 0.0),
    ("09.4808", "Photovoltaic modules", ["85414300"], ["CN", "MY", "TW"],
     310_000.0, "KG", 0.0, 0.0),
    ("09.4915", "Bananas", ["08039010"], ["BR", "ZA"], 120_000.0, "KG", 0.0,
     0.0),
]

# Measure, commodity code, origin, the rates named exporters pay, the residual
# rate for everybody else, and the date the measure took effect.
ANTI_DUMPING_MEASURES = [
    ("ADD-2023-0481", "73181590", "CN", {"EXP-CN-0001": 22.1, "EXP-CN-0002": 27.4,
                                         "EXP-CN-0003": 31.6}, 74.1,
     "2023-02-17"),
    ("ADD-2021-1134", "76061192", "CN", {"EXP-CN-0004": 14.3, "EXP-CN-0005": 19.3},
     28.5, "2021-10-12"),
    ("ADD-2022-0907", "85414300", "MY", {"EXP-MY-0001": 11.8}, 41.7,
     "2022-06-30"),
]
SAFEGUARD_CODES = ("72085190",)
SAFEGUARD_QUOTA_ORDER = "09.4420"

CURRENCIES = [("EUR", 1.0), ("USD", 0.924), ("GBP", 1.172), ("JPY", 0.00617),
              ("CNY", 0.1278), ("KRW", 0.000684), ("CHF", 1.045),
              ("VND", 0.0000366), ("INR", 0.01104), ("BRL", 0.1695)]

IMPORTER_FIRST = ["Aldworth", "Bramhope", "Caldecott", "Durnford", "Eastmoor",
                  "Fairhaven", "Grindley", "Hollowbrook", "Ilsington",
                  "Jennersfield", "Kirtlington", "Linfold", "Marchbank",
                  "Northwick", "Oswaldene", "Pentrich", "Quenby", "Rowbarton",
                  "Stourfield", "Tarnbury"]
IMPORTER_KIND = [("Imports", "IMPORTER"), ("Trading", "TRADER"),
                 ("Distribution", "DISTRIBUTOR"), ("Group", "MANUFACTURER")]

SCENARIO_WEIGHTS = [
    ("CLEAN", 1700), ("UNKNOWN_CODE", 180), ("MISCLASSIFIED", 230),
    ("NO_SUPPLEMENTARY_UNIT", 210), ("LOW_VALUE", 250), ("ROYALTY_OMITTED", 220),
    ("DEDUCTION", 230), ("ODD_FREIGHT", 230), ("NO_AGREEMENT", 240),
    ("NOT_IN_FORCE", 200), ("RULE_FAILED", 290), ("TOLERANCE", 230),
    ("NO_PROOF", 220), ("EXPIRED_PROOF", 210), ("WRONG_PROOF", 210),
    ("PREFERENCE", 420), ("QUOTA_WRONG", 210), ("QUOTA_RUN", 460),
    ("ANTI_DUMPING", 280), ("UNKNOWN_EXPORTER", 220), ("SAFEGUARD", 240),
    ("UNDERPAID", 240),
]

EXPECTED_FLAG_CODES = (
    "COMMODITY_CODE_NOT_IN_TARIFF", "MISCLASSIFICATION_SUSPECTED",
    "SUPPLEMENTARY_UNIT_MISSING", "CUSTOMS_VALUE_BELOW_BENCHMARK",
    "ROYALTY_NOT_ADDED_TO_VALUE", "NON_DUTIABLE_DEDUCTION_CLAIMED",
    "FREIGHT_IMPLAUSIBLE", "PREFERENCE_CLAIMED_WITHOUT_AGREEMENT",
    "PREFERENCE_AGREEMENT_NOT_IN_FORCE", "ORIGIN_RULE_NOT_MET",
    "TOLERANCE_RULE_APPLIED", "ORIGIN_PROOF_MISSING", "ORIGIN_PROOF_EXPIRED",
    "ORIGIN_PROOF_TYPE_NOT_ACCEPTED", "PREFERENCE_GRANTED",
    "QUOTA_NOT_APPLICABLE", "QUOTA_EXHAUSTED", "QUOTA_CRITICAL",
    "ANTI_DUMPING_DUTY_APPLIES", "RESIDUAL_ANTI_DUMPING_RATE_APPLIED",
    "SAFEGUARD_OUT_OF_QUOTA_DUTY", "DUTY_UNDERPAID",
)


# --------------------------------------------------------------------------- #
# The assessment rules (identical to the service's)                           #
# --------------------------------------------------------------------------- #
def customs_value_eur(record: dict[str, Any], rate: float) -> dict[str, float]:
    """Build the customs value up from the invoice, the way Article 8 says.

    The transaction value is the price actually paid, but the price is not the
    value. Whatever the buyer supplied free of charge, whatever royalty is a
    condition of the sale, whatever proceeds flow back, the packing and the cost
    of getting the goods to the frontier all go on. What is taken off is what the
    price includes but the value does not: carriage after the frontier, a buying
    commission, and any duty already in the price.
    """
    transaction = record["invoice_value"] * rate
    additions = (record["assists_value"] + record["royalties_value"]
                 + record["proceeds_value"] + record["packing_value"]
                 + record["freight_to_border"] + record["insurance_value"])
    deductions = (record["post_import_transport"] + record["buying_commission"]
                  + record["duties_included_in_price"])
    return {"transaction_value_eur": transaction,
            "additions_eur": additions,
            "deductions_eur": deductions,
            "customs_value_eur": transaction + additions - deductions}


def specific_duty_eur(unit: str | None, amount: float, net_mass_kg: float,
                      supplementary_units: float | None) -> float | None:
    """A specific duty needs the measure the rate is quoted in.

    Nothing comes back when the declaration does not carry the unit the rate is
    expressed in. Falling back to the mass would be an assessment, and it would
    be wrong by whatever the relationship between litres and kilograms happens to
    be for these goods.
    """
    if unit is None:
        return 0.0
    if unit == "EUR_PER_100KG":
        return net_mass_kg / 100.0 * amount
    if unit == "EUR_PER_1000KG":
        return net_mass_kg / 1000.0 * amount
    if supplementary_units is None:
        return None
    if unit == "EUR_PER_HL":
        return supplementary_units / 100.0 * amount
    if unit == "EUR_PER_1000_ITEMS":
        return supplementary_units / 1000.0 * amount
    return supplementary_units * amount


def duty_from_rate(line: dict[str, Any], value: float, net_mass_kg: float,
                   supplementary_units: float | None, ad_valorem: float,
                   specific: float) -> float | None:
    """What a given pair of rates comes to on these goods."""
    total = value * ad_valorem / 100.0
    if line["duty_type"] in ("SPECIFIC", "COMPOUND") and specific > 0.0:
        part = specific_duty_eur(line["specific_unit"], specific, net_mass_kg,
                                 supplementary_units)
        if part is None:
            return None
        total += part
    return total


def excise_eur(code: str | None, rates: dict[str, dict[str, Any]],
               net_mass_kg: float,
               supplementary_units: float | None) -> float | None:
    if code is None:
        return 0.0
    row = rates[code]
    if row["basis"] == "EUR_PER_HL":
        if supplementary_units is None:
            return None
        return supplementary_units / 100.0 * row["rate_eur"]
    if row["basis"] == "EUR_PER_HL_PURE_ALCOHOL":
        if supplementary_units is None:
            return None
        return supplementary_units / 100.0 * row["rate_eur"]
    if row["basis"] == "EUR_PER_1000_ITEMS":
        if supplementary_units is None:
            return None
        return supplementary_units / 1000.0 * row["rate_eur"]
    if row["basis"] == "EUR_PER_1000_LITRES":
        if supplementary_units is None:
            return None
        return supplementary_units / 1000.0 * row["rate_eur"]
    return net_mass_kg / 1000.0 * row["rate_eur"]


def tolerance_for(chapter: str) -> float:
    return (TEXTILE_TOLERANCE_PCT if chapter in TEXTILE_CHAPTERS
            else GENERAL_TOLERANCE_PCT)


def origin_rule_met(rule: dict[str, Any], record: dict[str, Any],
                    line: dict[str, Any], ex_works: float) -> tuple[bool, bool]:
    """Whether the goods meet the rule, and whether the tolerance saved them.

    The three rules in the agreements work on different things. A change of
    heading asks what the non-originating materials were classified as before the
    processing; a value rule asks how much of the ex-works price they account for;
    wholly obtained asks whether there were any at all. Only the first and the
    last can be rescued by the tolerance -- a value rule that has already been
    tested against a percentage cannot be given a second percentage.
    """
    share = (record["non_originating_value"] / ex_works * 100.0
             if ex_works > 0 else 100.0)
    kind = rule["rule_type"]
    if kind == "MAXNOM":
        return share <= (rule["max_non_originating_pct"] or 0.0) + 1e-9, False
    if kind == "WO":
        met = record["non_originating_value"] <= 1e-9
    elif kind == "CTSH":
        met = (record["non_originating_input_code"] is None
               or record["non_originating_input_code"][:6]
               != line["commodity_code"][:6])
    else:
        met = (record["non_originating_input_code"] is None
               or record["non_originating_input_code"][:4]
               != line["commodity_code"][:4])
    if met:
        return True, False
    if share <= tolerance_for(line["chapter"]) + 1e-9:
        return True, True
    return False, False


def quota_covers(quota: dict[str, Any], record: dict[str, Any]) -> bool:
    return (record["commodity_code"] in quota["commodity_codes"]
            and record["country_of_origin"] in quota["origins"])


# --------------------------------------------------------------------------- #
# Reference section builders                                                  #
# --------------------------------------------------------------------------- #
def build_tariff_lines() -> list[dict[str, Any]]:
    out = []
    for (code, description, chapter, category, duty_type, ad_valorem, specific,
         unit, excise, benchmark) in TARIFF_LINES:
        out.append({
            "commodity_code": code, "description": description,
            "chapter": chapter, "heading": code[:4], "subheading": code[:6],
            "goods_category": category, "duty_type": duty_type,
            "third_country_ad_valorem_pct": ad_valorem,
            "third_country_specific_amount": specific,
            "specific_unit": unit, "excise_code": excise,
            "benchmark_value_eur_per_kg": benchmark,
            "vat_treatment": VAT_BY_CATEGORY.get(category, "STANDARD"),
            "note": f"{code}: {description}. "
                    + ("Duty free." if duty_type == "AD_VALOREM"
                       and ad_valorem == 0.0 else
                       (f"{ad_valorem} per cent" if duty_type == "AD_VALOREM"
                        else (f"{specific} euros per "
                              f"{(unit or '').lower().replace('eur_per_', '')}"
                              if duty_type == "SPECIFIC"
                              else f"{ad_valorem} per cent plus {specific} euros"
                                   f" per "
                                   f"{(unit or '').lower().replace('eur_per_', '')}"
                              ))) + " at the third country rate.",
        })
    return out


def build_excise_rates() -> list[dict[str, Any]]:
    return [{"excise_code": code, "basis": basis, "rate_eur": rate,
             "note": f"{code}: {rate} euros per "
                     f"{basis.lower().replace('eur_per_', '').replace('_', ' ')}."}
            for code, basis, rate in EXCISE_RATES]


def build_vat_treatments() -> list[dict[str, Any]]:
    return [{"treatment": name, "rate_pct": rate, "note": note}
            for name, rate, note in VAT_TREATMENTS]


def build_countries() -> list[dict[str, Any]]:
    return [{"country_code": code, "name": name,
             "note": f"{name} ({code})."} for code, name in COUNTRIES]


def build_currencies() -> list[dict[str, Any]]:
    return [{"currency": code, "rate_to_eur": rate,
             "note": f"One {code} is {rate} euros for the period."}
            for code, rate in CURRENCIES]


def build_agreements() -> list[dict[str, Any]]:
    out = []
    for code, name, origins, start, proofs in AGREEMENTS:
        out.append({
            "agreement": code, "name": name, "origins": list(origins),
            "applies_from": start, "accepted_proofs": list(proofs),
            "general_tolerance_pct": GENERAL_TOLERANCE_PCT,
            "textile_tolerance_pct": TEXTILE_TOLERANCE_PCT,
            "note": f"{name}: covers {', '.join(origins)} from {start}; proofs "
                    f"accepted are {', '.join(proofs).lower()}.",
        })
    return out


def build_origin_rules() -> list[dict[str, Any]]:
    out = []
    for agreement, chapter, kind, maximum in ORIGIN_RULES:
        out.append({
            "agreement": agreement, "chapter": chapter, "rule_type": kind,
            "max_non_originating_pct": maximum,
            "note": f"{agreement}, "
                    + (f"chapter {chapter}" if chapter else "every chapter")
                    + ": "
                    + {"CTH": "a change of tariff heading",
                       "CTSH": "a change of tariff subheading",
                       "WO": "wholly obtained",
                       "MAXNOM": f"non-originating material up to {maximum} per "
                                 "cent of the ex-works price"}[kind] + ".",
        })
    return out


def build_preferential_rates() -> list[dict[str, Any]]:
    return [{"agreement": agreement, "commodity_code": code,
             "ad_valorem_pct": ad_valorem, "specific_amount": specific,
             "note": f"{agreement}: "
                     + ("the scheme reduces rather than removes"
                        if ad_valorem is None
                        else f"{ad_valorem} per cent")
                     + (" on every code." if code is None
                        else f" on {code}.")}
            for agreement, code, ad_valorem, specific in PREFERENTIAL_RATES]


def build_quotas(anchor: datetime) -> list[dict[str, Any]]:
    start = datetime.combine(anchor.date(), time(0, 0), tzinfo=timezone.utc)
    out = []
    for (order, description, codes, origins, volume, unit, ad_valorem,
         specific) in QUOTAS:
        out.append({
            "order_number": order, "description": description,
            "commodity_codes": list(codes), "origins": list(origins),
            "volume": volume, "unit": unit,
            "period_start": start.date().isoformat(),
            "period_end": (start + timedelta(days=PERIOD_DAYS - 1)).date()
            .isoformat(),
            "in_quota_ad_valorem_pct": ad_valorem,
            "in_quota_specific_amount": specific,
            "critical_share": QUOTA_CRITICAL_SHARE,
            "note": f"{order}: {volume:,.0f} {unit.lower()} of {description} "
                    f"from {', '.join(origins)}, first come first served.",
        })
    return out


def build_anti_dumping(anchor: datetime) -> list[dict[str, Any]]:
    return [{"measure_id": measure, "commodity_code": code, "origin": origin,
             "exporter_rates_pct": dict(rates), "residual_rate_pct": residual,
             "applies_from": start,
             "note": f"{measure}: definitive duty on {code} from {origin}, "
                     f"{min(rates.values())} to {max(rates.values())} per cent "
                     f"for named exporters and {residual} per cent for the rest."}
            for measure, code, origin, rates, residual, start
            in ANTI_DUMPING_MEASURES]


def build_parties(rng: random.Random) -> tuple[list[dict[str, Any]],
                                               list[dict[str, Any]]]:
    importers = []
    used: set[str] = set()
    for index in range(IMPORTER_COUNT):
        first = IMPORTER_FIRST[index % len(IMPORTER_FIRST)]
        suffix, kind = IMPORTER_KIND[(index // len(IMPORTER_FIRST))
                                     % len(IMPORTER_KIND)]
        eori = f"EORI{index + 100001:09d}"
        used.add(eori)
        importers.append({
            "importer_id": f"IMP-{index + 20001}",
            "name": f"{first} {suffix}", "eori": eori, "trader_type": kind,
            "authorised_economic_operator": rng.random() < 0.22,
            "note": f"{first} {suffix}: invented {kind.lower()}.",
        })
    exporters = []
    named = [identifier for _, _, _, rates, _, _ in ANTI_DUMPING_MEASURES
             for identifier in rates]
    for identifier in named:
        country = identifier.split("-")[1]
        exporters.append({
            "exporter_id": identifier,
            "name": f"Supplier {identifier[-4:]} of {country}",
            "country_code": country, "named_in_measure": True,
            "note": f"{identifier}: named in an anti-dumping measure.",
        })
    index = 0
    while len(exporters) < EXPORTER_COUNT:
        country = rng.choice(COUNTRIES)[0]
        identifier = f"EXP-{country}-{9000 + index}"
        index += 1
        exporters.append({
            "exporter_id": identifier,
            "name": f"Supplier {identifier[-4:]} of {country}",
            "country_code": country, "named_in_measure": False,
            "note": f"{identifier}: invented supplier in {country}.",
        })
    return importers, exporters


def parse_day(text: str) -> date:
    return date.fromisoformat(text)


# --------------------------------------------------------------------------- #
# The record set: six months of entries                                       #
# --------------------------------------------------------------------------- #
LINE_WEIGHTS = {"85171300": 9, "84713000": 7, "61091000": 8, "62034231": 7,
                "87032319": 6, "87089935": 7, "94036010": 6, "39269097": 7,
                "95030075": 5, "64039911": 5, "42022210": 4, "30049000": 5,
                "90183900": 4, "73181590": 5, "76061192": 4, "85414300": 4,
                "72085190": 5, "16041319": 3, "20098999": 3, "22042176": 4,
                "22071000": 2, "24022090": 2, "27101245": 3, "02071410": 3,
                "04069069": 3, "08039010": 3, "10059000": 3, "17011410": 3}
SUPPLEMENTARY_UNIT_KG = {"EUR_PER_HL": 100.0, "EUR_PER_1000_ITEMS": 0.001}
PROOF_TYPES = ["STATEMENT_ON_ORIGIN", "IMPORTERS_KNOWLEDGE", "ORIGIN_DECLARATION",
               "EUR1", "INVOICE_DECLARATION", "ATR", "REX_STATEMENT",
               "CERTIFICATE_OF_ORIGIN"]


def scenario_queue(count: int, rng: random.Random) -> list[str]:
    total = sum(weight for _, weight in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        if name == "CLEAN":
            continue
        out.extend([name] * int(round(count * weight / total)))
    while len(out) > count:
        out.pop()
    out.extend(["CLEAN"] * (count - len(out)))
    rng.shuffle(out)
    return out


def supplementary_for(line: dict[str, Any], net_mass_kg: float,
                      rng: random.Random) -> float | None:
    """The measure a specific rate is quoted in, derived from the consignment.

    Two different rates can want it: the customs duty where it is specific, and
    the excise where the goods bear any. A line whose duty is ad valorem can
    still need a supplementary unit for the excise, which is why this looks at
    both and not only at the tariff rate.
    """
    if line["excise_code"] == "PETROL":
        return round(net_mass_kg / 0.74, 2)
    if line["excise_code"] == "CIGARETTES":
        return round(net_mass_kg / 0.001, 0)
    if line["excise_code"] == "SPIRITS":
        return round(net_mass_kg / 100.0 * 0.4, 2)
    unit = line["specific_unit"]
    if unit is None or unit in ("EUR_PER_100KG", "EUR_PER_1000KG"):
        return None
    divisor = SUPPLEMENTARY_UNIT_KG.get(unit)
    if divisor is None:
        return round(net_mass_kg, 2)
    return round(net_mass_kg / divisor * rng.uniform(0.97, 1.03), 2)


def build_declarations(rng: random.Random, lines: list[dict[str, Any]],
                       importers: list[dict[str, Any]],
                       exporters: list[dict[str, Any]],
                       agreements: list[dict[str, Any]],
                       quotas: list[dict[str, Any]],
                       measures: list[dict[str, Any]],
                       currencies: list[dict[str, Any]], count: int,
                       anchor: datetime) -> list[dict[str, Any]]:
    """Six months of entries, each shaped by the scenario it is there to carry."""
    by_code = {line["commodity_code"]: line for line in lines}
    weights = [LINE_WEIGHTS.get(line["commodity_code"], 3) for line in lines]
    by_country: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for exporter in exporters:
        by_country[exporter["country_code"]].append(exporter)
    agreement_by_origin: dict[str, dict[str, Any]] = {}
    for agreement in agreements:
        for origin in agreement["origins"]:
            agreement_by_origin.setdefault(origin, agreement)
    preferential_origins = sorted(agreement_by_origin)
    plain_origins = [code for code, _ in COUNTRIES
                     if code not in agreement_by_origin]
    quota_by_order = {quota["order_number"]: quota for quota in quotas}
    start = datetime.combine(anchor.date(), time(0, 0), tzinfo=timezone.utc)
    queue = scenario_queue(count, rng)
    out: list[dict[str, Any]] = []

    for index in range(count):
        scenario = queue[index]
        day = (start + timedelta(days=rng.randrange(PERIOD_DAYS))).date()

        quota = None
        measure = None
        if scenario in ("QUOTA_RUN", "QUOTA_WRONG"):
            quota = rng.choice(quotas)
            line = by_code[rng.choice(quota["commodity_codes"])]
            origin = rng.choice(quota["origins"])
        elif scenario in ("ANTI_DUMPING", "UNKNOWN_EXPORTER"):
            measure = rng.choice(measures)
            line = by_code[measure["commodity_code"]]
            origin = measure["origin"]
        elif scenario == "SAFEGUARD":
            line = by_code[SAFEGUARD_CODES[0]]
            origin = rng.choice(quota_by_order[SAFEGUARD_QUOTA_ORDER]["origins"])
        elif scenario in ("PREFERENCE", "RULE_FAILED", "TOLERANCE", "NO_PROOF",
                          "EXPIRED_PROOF", "WRONG_PROOF", "NOT_IN_FORCE"):
            origin = rng.choice(preferential_origins)
            line = rng.choices(lines, weights=weights, k=1)[0]
        elif scenario == "NO_AGREEMENT":
            origin = rng.choice(plain_origins)
            line = rng.choices(lines, weights=weights, k=1)[0]
        else:
            origin = rng.choice([code for code, _ in COUNTRIES])
            line = rng.choices(lines, weights=weights, k=1)[0]

        agreement = agreement_by_origin.get(origin)
        pool = by_country.get(origin) or exporters
        exporter = rng.choice(pool)
        if scenario == "ANTI_DUMPING" and measure is not None:
            exporter = next(e for e in exporters
                            if e["exporter_id"] in measure["exporter_rates_pct"])
        if scenario == "UNKNOWN_EXPORTER" and measure is not None:
            pool = [e for e in exporters
                    if e["country_code"] == measure["origin"]
                    and e["exporter_id"] not in measure["exporter_rates_pct"]]
            exporter = rng.choice(pool or exporters)

        net_mass = round(rng.uniform(150.0, 38_000.0), 2)
        if scenario == "QUOTA_RUN" and quota is not None:
            # Size the consignments against the quota so it actually runs out
            # part way through the period, with a tail of small claims arriving
            # while the balance is critical.
            net_mass = round(quota["volume"]
                             / rng.choice([10, 18, 30, 60, 110, 180]), 2)
        currency = rng.choice(currencies)
        benchmark = line["benchmark_value_eur_per_kg"]
        value_eur = benchmark * net_mass * rng.uniform(0.9, 1.7)
        if scenario == "LOW_VALUE":
            value_eur = benchmark * net_mass * rng.uniform(0.15, 0.45)
        invoice = round(value_eur / currency["rate_to_eur"], 2)

        freight_rate = rng.uniform(0.06, 1.1)
        if scenario == "ODD_FREIGHT":
            freight_rate = rng.choice([rng.uniform(0.0001, 0.008),
                                       rng.uniform(9.5, 40.0)])
        freight = round(net_mass * freight_rate, 2)
        insurance = round(value_eur * rng.uniform(0.001, 0.006), 2)
        assists = round(value_eur * rng.uniform(0.0, 0.03), 2)
        condition = rng.random() < 0.18 or scenario == "ROYALTY_OMITTED"
        royalties = (0.0 if scenario == "ROYALTY_OMITTED"
                     else round(value_eur * rng.uniform(0.01, 0.05), 2)
                     if condition else 0.0)
        proceeds = round(value_eur * rng.uniform(0.0, 0.02), 2)
        packing = round(value_eur * rng.uniform(0.001, 0.012), 2)
        post_import = 0.0
        commission = 0.0
        duties_in_price = 0.0
        if scenario == "DEDUCTION":
            post_import = round(value_eur * rng.uniform(0.01, 0.05), 2)
            commission = round(value_eur * rng.uniform(0.005, 0.03), 2)

        supplementary = supplementary_for(line, net_mass, rng)
        if scenario == "NO_SUPPLEMENTARY_UNIT":
            needs = (line["specific_unit"] in ("EUR_PER_HL", "EUR_PER_1000_ITEMS")
                     or line["excise_code"] is not None)
            if not needs:
                line = by_code["22042176"]
                supplementary = supplementary_for(line, net_mass, rng)
            supplementary = None

        code = line["commodity_code"]
        if scenario == "UNKNOWN_CODE":
            code = f"{rng.randint(10, 97):02d}{rng.randint(100000, 999999)}"
        category = line["goods_category"]
        if scenario == "MISCLASSIFIED":
            others = [row["goods_category"] for row in lines
                      if row["goods_category"] != category]
            category = rng.choice(others)

        claims = scenario in ("PREFERENCE", "RULE_FAILED", "TOLERANCE",
                              "NO_PROOF", "EXPIRED_PROOF", "WRONG_PROOF",
                              "NOT_IN_FORCE", "NO_AGREEMENT")
        proof_type = None
        proof_date = None
        if claims:
            accepted = (agreement["accepted_proofs"] if agreement
                        else ["CERTIFICATE_OF_ORIGIN"])
            proof_type = rng.choice(accepted)
            proof_date = day - timedelta(days=rng.randint(1, 240))
            if scenario == "NO_PROOF":
                proof_type = None
                proof_date = None
            elif scenario == "WRONG_PROOF":
                wrong = [p for p in PROOF_TYPES if p not in accepted]
                proof_type = rng.choice(wrong or PROOF_TYPES)
            elif scenario == "EXPIRED_PROOF":
                proof_date = day - timedelta(
                    days=ORIGIN_PROOF_VALIDITY_DAYS + rng.randint(5, 400))
            if scenario == "NOT_IN_FORCE" and agreement is not None:
                applies = parse_day(agreement["applies_from"])
                day = applies - timedelta(days=rng.randint(30, 900))
                proof_date = day - timedelta(days=rng.randint(1, 120))

        ex_works_guess = value_eur + assists + royalties + proceeds + packing
        chapter = line["chapter"]
        rule_share = rng.uniform(0.0, 0.3)
        if scenario == "RULE_FAILED":
            rule_share = rng.uniform(0.25, 0.75)
        elif scenario == "TOLERANCE":
            rule_share = rng.uniform(0.01,
                                     tolerance_for(chapter) / 100.0 * 0.9)
        non_originating = round(ex_works_guess * rule_share, 2)
        input_code = None
        if non_originating > 0.0:
            if scenario in ("RULE_FAILED", "TOLERANCE"):
                input_code = code
            else:
                other = rng.choice([row["commodity_code"] for row in lines
                                    if row["heading"] != line["heading"]])
                input_code = other
        if scenario == "PREFERENCE":
            non_originating = 0.0
            input_code = None

        quota_claim = None
        if scenario == "QUOTA_RUN" and quota is not None:
            quota_claim = quota["order_number"]
        elif scenario == "QUOTA_WRONG":
            wrong = [q["order_number"] for q in quotas
                     if code not in q["commodity_codes"]]
            quota_claim = rng.choice(wrong or [quotas[0]["order_number"]])
        elif scenario == "SAFEGUARD":
            quota_claim = None

        out.append({
            "declaration_id": f"DEC-{index + 700001}",
            "declaration_date": day.isoformat(),
            "importer_id": rng.choice(importers)["importer_id"],
            "exporter_id": exporter["exporter_id"],
            "commodity_code": code,
            "declared_goods_category": category,
            "country_of_origin": origin,
            "country_of_dispatch": origin if rng.random() < 0.82
            else rng.choice([c for c, _ in COUNTRIES]),
            "invoice_value": invoice,
            "invoice_currency": currency["currency"],
            "assists_value": assists,
            "royalties_value": royalties,
            "royalties_condition_of_sale": condition,
            "proceeds_value": proceeds,
            "packing_value": packing,
            "freight_to_border": freight,
            "insurance_value": insurance,
            "post_import_transport": post_import,
            "buying_commission": commission,
            "duties_included_in_price": duties_in_price,
            "net_mass_kg": net_mass,
            "supplementary_units": supplementary,
            "claims_preference": claims,
            "origin_proof_type": proof_type,
            "origin_proof_date": proof_date.isoformat() if proof_date else None,
            "non_originating_value": non_originating,
            "non_originating_input_code": input_code,
            "quota_order_claimed": quota_claim,
            "duty_tendered_eur": 0.0,
            "synthetic_scenario": scenario,
            "synthetic_expected_flags": [],
        })
    return out


# --------------------------------------------------------------------------- #
# Derived truth: the same assessment the service makes                        #
# --------------------------------------------------------------------------- #
def build_context(lines, agreements, rules, preferential, quotas, measures,
                  excise, vat, currencies) -> dict[str, Any]:
    agreement_by_origin: dict[str, dict[str, Any]] = {}
    for agreement in agreements:
        for origin in agreement["origins"]:
            agreement_by_origin.setdefault(origin, agreement)
    rule_map: dict[tuple[str, str | None], dict[str, Any]] = {}
    for rule in rules:
        rule_map[(rule["agreement"], rule["chapter"])] = rule
    return {
        "lines": {line["commodity_code"]: line for line in lines},
        "agreement_by_origin": agreement_by_origin,
        "rules": rule_map,
        "preferential": {row["agreement"]: row for row in preferential},
        "quotas": {quota["order_number"]: quota for quota in quotas},
        "balances": {quota["order_number"]: quota["volume"] for quota in quotas},
        "measures": measures,
        "excise": {row["excise_code"]: row for row in excise},
        "vat": {row["treatment"]: row for row in vat},
        "currencies": {row["currency"]: row["rate_to_eur"] for row in currencies},
    }


def assess(record: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Assess one entry, drawing on the quota balance as it stands today.

    The order matters and is not an implementation detail: a tariff-rate quota is
    first come first served, so what an entry pays depends on every entry accepted
    before it. Assessing the file in any other order gives a different and wrong
    answer for everybody near the point at which a quota runs out.
    """
    line = context["lines"].get(record["commodity_code"])
    rate = context["currencies"][record["invoice_currency"]]
    value = customs_value_eur(record, rate)
    day = parse_day(record["declaration_date"])
    net_mass = record["net_mass_kg"]
    supplementary = record["supplementary_units"]
    view: dict[str, Any] = {
        "exchange_rate": rate,
        "line_known": line is not None,
        "goods_category": line["goods_category"] if line else None,
        "benchmark_value_eur_per_kg": (line["benchmark_value_eur_per_kg"]
                                       if line else None),
        "freight_per_kg": (record["freight_to_border"] / net_mass
                           if net_mass > 0 else 0.0),
        "value_per_kg": (value["customs_value_eur"] / net_mass
                         if net_mass > 0 else 0.0),
        "agreement": None, "agreement_applies": False, "rule": None,
        "rule_met": None, "tolerance_applied": False, "proof_problem": None,
        "preference_granted": False, "non_originating_share_pct": None,
        "ex_works_eur": (value["transaction_value_eur"] + record["assists_value"]
                         + record["royalties_value"] + record["proceeds_value"]
                         + record["packing_value"]),
        "quota": None, "quota_applicable": False, "quota_granted": False,
        "quota_balance_before": None, "quota_balance_after": None,
        "quota_critical": False,
        "measure": None, "anti_dumping_rate_pct": None,
        "anti_dumping_residual": False,
        "safeguard_applies": False,
        "needs_supplementary_unit": False,
        "duty_basis": "THIRD_COUNTRY",
        "ad_valorem_pct": None, "specific_amount": None,
        "customs_duty_eur": None, "anti_dumping_duty_eur": 0.0,
        "safeguard_duty_eur": 0.0, "excise_duty_eur": 0.0,
        "vat_treatment": None, "vat_rate_pct": None, "vat_eur": None,
        "total_payable_eur": None,
    }
    view.update(value)
    if line is None:
        return view

    # ---- preference ----------------------------------------------------- #
    agreement = context["agreement_by_origin"].get(record["country_of_origin"])
    view["agreement"] = agreement["agreement"] if agreement else None
    if agreement is not None:
        view["agreement_applies"] = day >= parse_day(agreement["applies_from"])
    if record["claims_preference"] and agreement is not None \
            and view["agreement_applies"]:
        rule = (context["rules"].get((agreement["agreement"], line["chapter"]))
                or context["rules"].get((agreement["agreement"], None)))
        view["rule"] = rule
        met, by_tolerance = origin_rule_met(rule, record, line,
                                            view["ex_works_eur"])
        view["rule_met"] = met
        view["tolerance_applied"] = by_tolerance
        view["non_originating_share_pct"] = (
            record["non_originating_value"] / view["ex_works_eur"] * 100.0
            if view["ex_works_eur"] > 0 else 100.0)
        if record["origin_proof_type"] is None:
            view["proof_problem"] = "MISSING"
        elif record["origin_proof_type"] not in agreement["accepted_proofs"]:
            view["proof_problem"] = "TYPE"
        elif record["origin_proof_date"] is None or (
                day - parse_day(record["origin_proof_date"])).days \
                > ORIGIN_PROOF_VALIDITY_DAYS:
            view["proof_problem"] = "EXPIRED"
        view["preference_granted"] = met and view["proof_problem"] is None

    # ---- quota ------------------------------------------------------------ #
    claimed = record["quota_order_claimed"]
    if claimed is not None:
        quota = context["quotas"].get(claimed)
        view["quota"] = claimed
        if quota is not None and quota_covers(quota, record) \
                and parse_day(quota["period_start"]) <= day \
                <= parse_day(quota["period_end"]):
            view["quota_applicable"] = True
            balance = context["balances"][claimed]
            view["quota_balance_before"] = balance
            if balance >= net_mass:
                context["balances"][claimed] = balance - net_mass
                view["quota_granted"] = True
            view["quota_balance_after"] = context["balances"][claimed]
            view["quota_critical"] = (view["quota_granted"]
                                      and context["balances"][claimed]
                                      < quota["volume"] * quota["critical_share"])

    # ---- the rate that applies -------------------------------------------- #
    ad_valorem = line["third_country_ad_valorem_pct"]
    specific = line["third_country_specific_amount"]
    if view["preference_granted"]:
        preferential = context["preferential"][agreement["agreement"]]
        if preferential["ad_valorem_pct"] is None:
            ad_valorem = max(0.0, ad_valorem - GSP_AD_VALOREM_REDUCTION_POINTS)
            specific = specific * (1.0 - GSP_SPECIFIC_REDUCTION_SHARE)
        else:
            ad_valorem = preferential["ad_valorem_pct"]
            specific = preferential["specific_amount"]
        view["duty_basis"] = "PREFERENTIAL"
    elif view["quota_granted"]:
        quota = context["quotas"][claimed]
        ad_valorem = quota["in_quota_ad_valorem_pct"]
        specific = quota["in_quota_specific_amount"]
        view["duty_basis"] = "IN_QUOTA"
    view["ad_valorem_pct"] = ad_valorem
    view["specific_amount"] = specific

    needs = ((line["duty_type"] in ("SPECIFIC", "COMPOUND")
              and line["specific_unit"] in ("EUR_PER_HL", "EUR_PER_1000_ITEMS"))
             or line["excise_code"] is not None)
    view["needs_supplementary_unit"] = needs and supplementary is None
    duty = duty_from_rate(line, view["customs_value_eur"], net_mass,
                          supplementary, ad_valorem, specific)
    view["customs_duty_eur"] = duty

    # ---- trade defence ----------------------------------------------------- #
    for measure in context["measures"]:
        if measure["commodity_code"] != record["commodity_code"]:
            continue
        if measure["origin"] != record["country_of_origin"]:
            continue
        if day < parse_day(measure["applies_from"]):
            continue
        view["measure"] = measure["measure_id"]
        named = measure["exporter_rates_pct"].get(record["exporter_id"])
        if named is None:
            view["anti_dumping_rate_pct"] = measure["residual_rate_pct"]
            view["anti_dumping_residual"] = True
        else:
            view["anti_dumping_rate_pct"] = named
        view["anti_dumping_duty_eur"] = (view["customs_value_eur"]
                                         * view["anti_dumping_rate_pct"] / 100.0)
        break
    if record["commodity_code"] in SAFEGUARD_CODES and not view["quota_granted"]:
        view["safeguard_applies"] = True
        view["safeguard_duty_eur"] = (view["customs_value_eur"]
                                      * SAFEGUARD_OUT_OF_QUOTA_PCT / 100.0)

    # ---- excise and value added tax ---------------------------------------- #
    excise = excise_eur(line["excise_code"], context["excise"], net_mass,
                        supplementary)
    view["excise_duty_eur"] = excise
    treatment = context["vat"][line["vat_treatment"]]
    view["vat_treatment"] = treatment["treatment"]
    view["vat_rate_pct"] = treatment["rate_pct"]
    if duty is None or excise is None:
        return view
    base = (view["customs_value_eur"] + duty + view["anti_dumping_duty_eur"]
            + view["safeguard_duty_eur"] + excise)
    view["vat_eur"] = base * treatment["rate_pct"] / 100.0
    view["total_payable_eur"] = (duty + view["anti_dumping_duty_eur"]
                                 + view["safeguard_duty_eur"] + excise
                                 + view["vat_eur"])
    return view


def derive_flags(record: dict[str, Any], view: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if not view["line_known"]:
        flags.append("COMMODITY_CODE_NOT_IN_TARIFF")
    else:
        if record["declared_goods_category"] != view["goods_category"]:
            flags.append("MISCLASSIFICATION_SUSPECTED")
        if view["needs_supplementary_unit"]:
            flags.append("SUPPLEMENTARY_UNIT_MISSING")
        if view["value_per_kg"] < view["benchmark_value_eur_per_kg"] \
                * VALUE_BENCHMARK_TOLERANCE:
            flags.append("CUSTOMS_VALUE_BELOW_BENCHMARK")
    if record["royalties_condition_of_sale"] and record["royalties_value"] <= 0.0:
        flags.append("ROYALTY_NOT_ADDED_TO_VALUE")
    if view["deductions_eur"] > 0.0:
        flags.append("NON_DUTIABLE_DEDUCTION_CLAIMED")
    if not (FREIGHT_LOW_PER_KG <= view["freight_per_kg"] <= FREIGHT_HIGH_PER_KG):
        flags.append("FREIGHT_IMPLAUSIBLE")
    if record["claims_preference"]:
        if view["agreement"] is None:
            flags.append("PREFERENCE_CLAIMED_WITHOUT_AGREEMENT")
        elif not view["agreement_applies"]:
            flags.append("PREFERENCE_AGREEMENT_NOT_IN_FORCE")
        else:
            if view["rule_met"] is False:
                flags.append("ORIGIN_RULE_NOT_MET")
            if view["tolerance_applied"]:
                flags.append("TOLERANCE_RULE_APPLIED")
            if view["proof_problem"] == "MISSING":
                flags.append("ORIGIN_PROOF_MISSING")
            elif view["proof_problem"] == "TYPE":
                flags.append("ORIGIN_PROOF_TYPE_NOT_ACCEPTED")
            elif view["proof_problem"] == "EXPIRED":
                flags.append("ORIGIN_PROOF_EXPIRED")
            if view["preference_granted"]:
                flags.append("PREFERENCE_GRANTED")
    if record["quota_order_claimed"] is not None:
        if not view["quota_applicable"]:
            flags.append("QUOTA_NOT_APPLICABLE")
        elif not view["quota_granted"]:
            flags.append("QUOTA_EXHAUSTED")
        elif view["quota_critical"]:
            flags.append("QUOTA_CRITICAL")
    if view["measure"] is not None:
        flags.append("ANTI_DUMPING_DUTY_APPLIES")
        if view["anti_dumping_residual"]:
            flags.append("RESIDUAL_ANTI_DUMPING_RATE_APPLIED")
    if view["safeguard_applies"]:
        flags.append("SAFEGUARD_OUT_OF_QUOTA_DUTY")
    if view["total_payable_eur"] is not None \
            and record["duty_tendered_eur"] \
            < view["total_payable_eur"] - DUTY_UNDERPAYMENT_TOLERANCE_EUR:
        flags.append("DUTY_UNDERPAID")
    return sorted(set(flags))


# --------------------------------------------------------------------------- #
# Assembly                                                                    #
# --------------------------------------------------------------------------- #
def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    line_rows = build_tariff_lines()
    excise_rows = build_excise_rates()
    vat_rows = build_vat_treatments()
    country_rows = build_countries()
    currency_rows = build_currencies()
    agreement_rows = build_agreements()
    rule_rows = build_origin_rules()
    preferential_rows = build_preferential_rates()
    quota_rows = build_quotas(anchor)
    measure_rows = build_anti_dumping(anchor)
    importer_rows, exporter_rows = build_parties(rng)
    declaration_rows = build_declarations(rng, line_rows, importer_rows,
                                          exporter_rows, agreement_rows,
                                          quota_rows, measure_rows,
                                          currency_rows, count, anchor)

    context = build_context(line_rows, agreement_rows, rule_rows,
                            preferential_rows, quota_rows, measure_rows,
                            excise_rows, vat_rows, currency_rows)
    ordered = sorted(declaration_rows,
                     key=lambda r: (r["declaration_date"], r["declaration_id"]))
    for record in ordered:
        view = assess(record, context)
        total = view["total_payable_eur"]
        if total is None:
            record["duty_tendered_eur"] = 0.0
        elif record["synthetic_scenario"] == "UNDERPAID":
            record["duty_tendered_eur"] = round(total * rng.uniform(0.3, 0.85), 2)
        else:
            record["duty_tendered_eur"] = round(total, 2)
        record["synthetic_expected_flags"] = derive_flags(record, view)

    policy = {
        "name": "Customs valuation, preferential origin, tariff-rate quotas and "
                "duty assessment",
        "standard": "The World Trade Organization Valuation Agreement for the "
                    "customs value, the Harmonized System for classification, "
                    "pan-Euro-Mediterranean style product-specific rules of "
                    "origin with a de minimis tolerance, first come first served "
                    "tariff-rate quotas with a critical threshold, and definitive "
                    "anti-dumping and safeguard measures.",
        "as_of_utc": iso_utc(anchor),
        "period_start": quota_rows[0]["period_start"],
        "period_end": quota_rows[0]["period_end"],
        "general_tolerance_pct": GENERAL_TOLERANCE_PCT,
        "textile_tolerance_pct": TEXTILE_TOLERANCE_PCT,
        "textile_chapters": list(TEXTILE_CHAPTERS),
        "origin_proof_validity_days": ORIGIN_PROOF_VALIDITY_DAYS,
        "quota_critical_share": QUOTA_CRITICAL_SHARE,
        "quota_critical_security_pct": QUOTA_CRITICAL_SECURITY_PCT,
        "safeguard_out_of_quota_pct": SAFEGUARD_OUT_OF_QUOTA_PCT,
        "safeguard_commodity_codes": list(SAFEGUARD_CODES),
        "safeguard_quota_order": SAFEGUARD_QUOTA_ORDER,
        "freight_low_per_kg": FREIGHT_LOW_PER_KG,
        "freight_high_per_kg": FREIGHT_HIGH_PER_KG,
        "value_benchmark_tolerance": VALUE_BENCHMARK_TOLERANCE,
        "duty_underpayment_tolerance_eur": DUTY_UNDERPAYMENT_TOLERANCE_EUR,
        "gsp_ad_valorem_reduction_points": GSP_AD_VALOREM_REDUCTION_POINTS,
        "gsp_specific_reduction_share": GSP_SPECIFIC_REDUCTION_SHARE,
        "standard_vat_pct": STANDARD_VAT_PCT,
        "notes": "The tariff structure, the duty types, the valuation additions "
                 "and deductions, the origin rule types and their tolerance, the "
                 "quota mechanics and the trade defence instruments are the "
                 "published ones, and the rates are representative of published "
                 "tariff lines. The traders, the suppliers, the quota order "
                 "numbers' volumes and every declaration are invented.",
    }

    return {
        "policy": policy,
        "tariff_lines": line_rows,
        "excise_rates": excise_rows,
        "vat_treatments": vat_rows,
        "countries": country_rows,
        "currencies": currency_rows,
        "agreements": agreement_rows,
        "origin_rules": rule_rows,
        "preferential_rates": preferential_rows,
        "quotas": quota_rows,
        "anti_dumping_measures": measure_rows,
        "importers": importer_rows,
        "exporters": exporter_rows,
        "declarations": declaration_rows,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, foreign keys, a usable tariff."""
    lines = {line["commodity_code"]: line for line in body["tariff_lines"]}
    importers = {row["importer_id"] for row in body["importers"]}
    exporters = {row["exporter_id"] for row in body["exporters"]}
    countries = {row["country_code"] for row in body["countries"]}
    currencies = {row["currency"] for row in body["currencies"]}
    quotas = {row["order_number"]: row for row in body["quotas"]}
    agreements = {row["agreement"]: row for row in body["agreements"]}
    excise = {row["excise_code"] for row in body["excise_rates"]}
    treatments = {row["treatment"] for row in body["vat_treatments"]}
    if len(lines) != len(body["tariff_lines"]):
        raise AssertionError("duplicate tariff line")
    if len(quotas) != len(body["quotas"]):
        raise AssertionError("duplicate quota")
    for line in body["tariff_lines"]:
        if len(line["commodity_code"]) != 8 \
                or not line["commodity_code"].isdigit():
            raise AssertionError(f"{line['commodity_code']}: not an eight digit "
                                 "code")
        if line["chapter"] != line["commodity_code"][:2]:
            raise AssertionError(f"{line['commodity_code']}: the chapter does not "
                                 "match the code")
        if line["duty_type"] not in ("AD_VALOREM", "SPECIFIC", "COMPOUND"):
            raise AssertionError(f"{line['commodity_code']}: unknown duty type")
        if line["duty_type"] in ("SPECIFIC", "COMPOUND") \
                and line["specific_unit"] is None:
            raise AssertionError(f"{line['commodity_code']}: a specific duty with "
                                 "no unit")
        if line["excise_code"] is not None and line["excise_code"] not in excise:
            raise AssertionError(f"{line['commodity_code']}: unknown excise code")
        if line["vat_treatment"] not in treatments:
            raise AssertionError(f"{line['commodity_code']}: unknown treatment")
        if line["benchmark_value_eur_per_kg"] <= 0:
            raise AssertionError(f"{line['commodity_code']}: no benchmark")
    for rule in body["origin_rules"]:
        if rule["agreement"] not in agreements:
            raise AssertionError(f"{rule['agreement']}: unknown agreement")
        if rule["rule_type"] == "MAXNOM" \
                and rule["max_non_originating_pct"] is None:
            raise AssertionError(f"{rule['agreement']}: a value rule with no "
                                 "ceiling")
    for agreement in body["agreements"]:
        if (agreement["agreement"], None) not in {
                (r["agreement"], r["chapter"]) for r in body["origin_rules"]}:
            raise AssertionError(f"{agreement['agreement']}: no default rule")
        for origin in agreement["origins"]:
            if origin not in countries:
                raise AssertionError(f"{agreement['agreement']}: unknown origin")
    for quota in body["quotas"]:
        for code in quota["commodity_codes"]:
            if code not in lines:
                raise AssertionError(f"{quota['order_number']}: unknown code")
        if quota["volume"] <= 0:
            raise AssertionError(f"{quota['order_number']}: an empty quota")
    for measure in body["anti_dumping_measures"]:
        if measure["commodity_code"] not in lines:
            raise AssertionError(f"{measure['measure_id']}: unknown code")
        if measure["origin"] not in countries:
            raise AssertionError(f"{measure['measure_id']}: unknown origin")
        for identifier in measure["exporter_rates_pct"]:
            if identifier not in exporters:
                raise AssertionError(f"{measure['measure_id']}: unknown exporter")
    seen = set()
    for record in body["declarations"]:
        identifier = record["declaration_id"]
        if identifier in seen:
            raise AssertionError(f"duplicate declaration {identifier}")
        seen.add(identifier)
        if record["importer_id"] not in importers:
            raise AssertionError(f"{identifier}: unknown importer")
        if record["exporter_id"] not in exporters:
            raise AssertionError(f"{identifier}: unknown exporter")
        if record["country_of_origin"] not in countries:
            raise AssertionError(f"{identifier}: unknown origin")
        if record["invoice_currency"] not in currencies:
            raise AssertionError(f"{identifier}: unknown currency")
        if record["net_mass_kg"] <= 0 or record["invoice_value"] <= 0:
            raise AssertionError(f"{identifier}: an impossible consignment")
        if record["quota_order_claimed"] is not None \
                and record["quota_order_claimed"] not in quotas:
            raise AssertionError(f"{identifier}: unknown quota order")
        if not record["claims_preference"] \
                and record["origin_proof_type"] is not None:
            raise AssertionError(f"{identifier}: a proof with no claim")
        for flag in record["synthetic_expected_flags"]:
            if flag not in EXPECTED_FLAG_CODES:
                raise AssertionError(f"{identifier}: {flag} is not declared")
    fired = {flag for record in body["declarations"]
             for flag in record["synthetic_expected_flags"]}
    unreachable = sorted(set(EXPECTED_FLAG_CODES) - fired)
    if unreachable:
        raise AssertionError(f"findings that never fire: {unreachable}")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "customs_declarations",
                         "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["declarations"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "notes": "Values are euros unless the invoice currency "
                                  "says otherwise, masses are kilograms and "
                                  "rates are percentages. Published tariff "
                                  "structures and rules; invented traders and "
                                  "declarations."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    rows = payload["declarations"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for record in rows:
        scenarios[record["synthetic_scenario"]] = \
            scenarios.get(record["synthetic_scenario"], 0) + 1
        for flag in record["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    return [
        f"  scenarios: {dict(sorted(scenarios.items()))}",
        f"  expected flags: {dict(sorted(flags.items()))}",
        f"  {len(rows):,} declarations from {len(payload['importers'])} importers "
        f"and {len(payload['exporters'])} suppliers, against "
        f"{len(payload['tariff_lines'])} tariff lines, "
        f"{len(payload['agreements'])} agreements and "
        f"{len(payload['quotas'])} quotas",
    ]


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
