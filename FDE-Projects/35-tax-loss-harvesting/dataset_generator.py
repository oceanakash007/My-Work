#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``brokerage_tax_lots.json`` for the Tax-Loss Harvesting &
Wash-Sale Compliance service.

Sections
--------
* ``securities``: 27 fictional funds, ETFs and single stocks, each with asset
  class, the index it tracks, expense ratio, 30-day correlation to the peers in
  its asset class, next declared dividend date and its substantially-identical
  group.
* ``substantially_identical_groups``: share classes of one and the same fund.
  This is the grouping IRC 1091 keys off: buying any member blocks a loss on
  any other member.
* ``similar_not_identical_groups``: different funds tracking the same index.
  Similar, but *not* substantially identical under current guidance, so these
  are reported as a policy flag and never treated as a wash sale.
* ``accounts``: the five household accounts -- two taxable accounts, a
  traditional IRA, a Roth IRA and the spouse's taxable account -- each with its
  do-not-sell list, concentrated employer stock, dividend-reinvestment setting
  and automatic-investment plan.
* ``transactions``: every booking in the last 90 days across all five accounts
  -- purchases, sales, dividend reinvestments, cash dividends, IRA purchases and
  IRA cash contributions -- so the 61-day window can be tested from source data.
* ``scheduled_purchases``: known forward purchases (automatic investment plans
  and declared dividends that will be reinvested) covering the next 45 days, so
  the 30 days *after* a sale can be tested too.
* ``tax_profile``: filing status, illustrative ordinary-income and long-term
  capital-gains brackets, net investment income tax, state rate, year-to-date
  realised short- and long-term gains and the prior-year loss carryforward.
* ``target_allocation``: target weight and drift tolerance per asset class.
* ``tax_lots``: the 500 records -- one open tax lot each, with security,
  account, acquisition date, quantity, cost basis, whether the basis is
  broker-reported (covered) and the current price.

Seeded scenarios (``synthetic_scenario``): CLEAN_HARVEST, WASH_RECENT_BUY,
WASH_FUTURE_WINDOW, WASH_IRA_PURCHASE, WASH_DIVIDEND_REINVEST,
WASH_SPOUSE_ACCOUNT, SHORT_TERM_LOSS, LONG_TERM_LOSS,
TINY_LOSS_NOT_WORTH_IT, DO_NOT_SELL, NO_LOSS (ground truth for tests).
``synthetic_same_index_purchase`` marks lots whose index was bought in the
window by a *different* fund -- similar but not substantially identical.

Every rate, bracket and threshold here is illustrative synthetic data for a
fictional household. Not tax advice.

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

DATASET_FILENAME = "brokerage_tax_lots.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 35_2026
SCHEMA_VERSION = "1.0.0"

WASH_WINDOW_DAYS = 30          # IRC 1091: 30 days before through 30 days after
TRANSACTION_WINDOW_DAYS = 90   # history kept in the dataset
SCHEDULE_HORIZON_DAYS = 45     # forward purchases kept in the dataset
SETTLEMENT_BUSINESS_DAYS = 1   # T+1, SEC Rule 15c6-1 as amended 2024
COVERED_FUNDS_FROM = date(2012, 1, 1)   # mutual-fund/ETF basis-reporting start
COVERED_STOCKS_FROM = date(2011, 1, 1)  # equity basis-reporting start

# symbol, name, asset class, index id, index name, substantially-identical group, expense ratio, price
SECURITIES = [
    ("HVTSX", "Harborview Total Market Index Fund Investor Class", "US_EQUITY",
     "IDX-US-TOTAL", "Harborview US Total Market Index", "SIG-HV-TOTAL", 0.0014, 118.42),
    ("HVTAX", "Harborview Total Market Index Fund Admiral Class", "US_EQUITY",
     "IDX-US-TOTAL", "Harborview US Total Market Index", "SIG-HV-TOTAL", 0.0004, 63.18),
    ("HVTET", "Harborview Total Market Index ETF Class", "US_EQUITY",
     "IDX-US-TOTAL", "Harborview US Total Market Index", "SIG-HV-TOTAL", 0.0003, 241.55),
    ("NSTMK", "Northstar Total Market Index Fund", "US_EQUITY",
     "IDX-US-TOTAL", "Harborview US Total Market Index", "SIG-NS-TOTAL", 0.0015, 94.07),
    ("HVFHX", "Harborview 500 Index Fund", "US_EQUITY",
     "IDX-US-500", "Meridian Large Cap 500 Index", "SIG-HV-500", 0.0004, 172.33),
    ("MRFVE", "Meridian 500 Index ETF", "US_EQUITY",
     "IDX-US-500", "Meridian Large Cap 500 Index", "SIG-MR-500", 0.0003, 386.91),
    ("HVIDX", "Harborview Developed International Index Fund Investor Class", "INTL_EQUITY",
     "IDX-DEV-INTL", "Northstar Developed Markets Index", "SIG-HV-INTL", 0.0017, 32.86),
    ("HVIDA", "Harborview Developed International Index Fund Admiral Class", "INTL_EQUITY",
     "IDX-DEV-INTL", "Northstar Developed Markets Index", "SIG-HV-INTL", 0.0007, 41.22),
    ("NSIDE", "Northstar Developed International Index Fund", "INTL_EQUITY",
     "IDX-DEV-INTL", "Northstar Developed Markets Index", "SIG-NS-INTL", 0.0018, 26.74),
    ("MRIWD", "Meridian International Core Equity ETF", "INTL_EQUITY",
     "IDX-INTL-CORE", "Meridian International Core Equity Index", "SIG-MR-INTL", 0.0009, 58.31),
    ("HVEMG", "Harborview Emerging Markets Index Fund", "EM_EQUITY",
     "IDX-EM", "Harborview Emerging Markets Index", "SIG-HV-EM", 0.0020, 41.08),
    ("MREMK", "Meridian Emerging Markets Broad ETF", "EM_EQUITY",
     "IDX-EM-BROAD", "Meridian Emerging Markets Broad Index", "SIG-MR-EM", 0.0011, 49.63),
    ("HVSML", "Harborview Small-Cap 2000 Index Fund", "SMALL_CAP",
     "IDX-SMALL-2000", "Harborview Small-Cap 2000 Index", "SIG-HV-SMALL", 0.0017, 78.95),
    ("MRSML", "Meridian Small-Cap Completion ETF", "SMALL_CAP",
     "IDX-SMALL-COMP", "Meridian Small-Cap Completion Index", "SIG-MR-SMALL", 0.0007, 112.44),
    ("HVBND", "Harborview Aggregate Bond Index Fund Investor Class", "BOND",
     "IDX-US-AGG", "Harborview US Aggregate Bond Index", "SIG-HV-AGG", 0.0015, 9.86),
    ("HVBNA", "Harborview Aggregate Bond Index Fund Admiral Class", "BOND",
     "IDX-US-AGG", "Harborview US Aggregate Bond Index", "SIG-HV-AGG", 0.0005, 24.71),
    ("NSBND", "Northstar Aggregate Bond Index Fund", "BOND",
     "IDX-US-AGG", "Harborview US Aggregate Bond Index", "SIG-NS-AGG", 0.0016, 9.42),
    ("MRCRB", "Meridian Intermediate Corporate Bond ETF", "BOND",
     "IDX-CORP-INT", "Meridian Intermediate Corporate Bond Index", "SIG-MR-CORP", 0.0008, 51.77),
    ("HVSTT", "Harborview Short-Term Treasury Index Fund", "SHORT_TERM_BOND",
     "IDX-ST-TREASURY", "Harborview Short Treasury Index", "SIG-HV-STT", 0.0007, 10.18),
    ("MRSTB", "Meridian Short-Term Corporate Bond ETF", "SHORT_TERM_BOND",
     "IDX-ST-CORP", "Meridian Short Corporate Bond Index", "SIG-MR-STB", 0.0006, 49.34),
    ("HVREI", "Harborview REIT Index Fund", "REIT",
     "IDX-REIT", "Harborview Equity REIT Index", "SIG-HV-REIT", 0.0012, 24.91),
    ("NSREI", "Northstar Real Estate Broad Index Fund", "REIT",
     "IDX-REIT-BROAD", "Northstar Real Estate Broad Index", "SIG-NS-REIT", 0.0013, 19.37),
    ("NVLT", "Novalite Systems Incorporated", "SINGLE_STOCK",
     None, None, "SIG-NVLT", 0.0, 87.26),
    ("CRSB", "Crestbridge Industrials Incorporated", "SINGLE_STOCK",
     None, None, "SIG-CRSB", 0.0, 45.80),
    ("ARDM", "Arden Materials Corporation", "SINGLE_STOCK",
     None, None, "SIG-ARDM", 0.0, 31.44),
    ("BLWV", "Bluewave Energy Corporation", "SINGLE_STOCK",
     None, None, "SIG-BLWV", 0.0, 19.05),
    ("HVMMF", "Harborview Government Money Market Fund", "CASH",
     None, None, "SIG-HV-MMF", 0.0011, 1.00),
]

# account id, name, type, owner, dividend reinvestment, do-not-sell, employer stock,
# automatic investment (symbol, amount, days from anchor to the next purchase)
ACCOUNTS = [
    ("ACCT-TAX-1", "Harborview Brokerage -- Individual Taxable", "TAXABLE", "PRIMARY",
     True, ["NVLT"], "NVLT", ("HVSML", 1500.00, 11)),
    ("ACCT-TAX-2", "Meridian Brokerage -- Joint Taxable", "TAXABLE", "PRIMARY",
     True, ["ARDM"], None, None),
    ("ACCT-TRAD-IRA", "Harborview Traditional IRA", "TRADITIONAL_IRA", "PRIMARY",
     True, [], None, ("MRFVE", 650.00, 5)),
    ("ACCT-ROTH-IRA", "Harborview Roth IRA", "ROTH_IRA", "PRIMARY",
     True, [], None, ("MRFVE", 583.00, 9)),
    ("ACCT-TAX-SP", "Meridian Brokerage -- Spouse Taxable", "TAXABLE", "SPOUSE",
     False, ["CRSB"], None, ("MRSML", 800.00, 31)),
]
TAXABLE_ACCOUNTS = ["ACCT-TAX-1", "ACCT-TAX-2", "ACCT-TAX-SP"]
IRA_ACCOUNTS = ["ACCT-TRAD-IRA", "ACCT-ROTH-IRA"]

# Securities whose substantially-identical group is deliberately purchased inside the
# 61-day window. Every loss lot in these groups is a seeded wash-sale scenario.
# scenario, account, symbol, days before the anchor, booking type
WINDOW_DRIVERS = [
    ("WASH_RECENT_BUY", "ACCT-TAX-1", "HVTAX", 30, "BUY"),            # boundary: day -30 is inside
    ("WASH_RECENT_BUY", "ACCT-TAX-2", "HVTSX", 7, "BUY"),
    ("WASH_RECENT_BUY", "ACCT-TAX-1", "HVTET", 19, "BUY"),
    ("WASH_RECENT_BUY", "ACCT-TAX-2", "HVTAX", 3, "BUY"),
    ("WASH_DIVIDEND_REINVEST", "ACCT-TAX-1", "HVIDX", 12, "DIVIDEND_REINVEST"),
    ("WASH_DIVIDEND_REINVEST", "ACCT-TAX-2", "HVIDA", 26, "DIVIDEND_REINVEST"),
    ("WASH_SPOUSE_ACCOUNT", "ACCT-TAX-SP", "HVBNA", 9, "BUY"),
    ("WASH_SPOUSE_ACCOUNT", "ACCT-TAX-SP", "HVBND", 21, "BUY"),
    ("WASH_IRA_PURCHASE", "ACCT-TRAD-IRA", "HVEMG", 14, "BUY"),
    ("WASH_IRA_PURCHASE", "ACCT-ROTH-IRA", "HVEMG", 24, "BUY"),
    ("OUTSIDE_WINDOW", "ACCT-TAX-2", "NSBND", 31, "BUY"),             # boundary: day -31 is outside
    ("OUTSIDE_WINDOW", "ACCT-TAX-1", "HVSTT", 45, "BUY"),
    ("OUTSIDE_WINDOW", "ACCT-TAX-SP", "MRSML", 62, "BUY"),
    ("OUTSIDE_WINDOW", "ACCT-TAX-2", "NSREI", 88, "BUY"),
    ("BENIGN_IRA", "ACCT-TRAD-IRA", "MRFVE", 5, "BUY"),
    ("BENIGN_IRA", "ACCT-ROTH-IRA", "MRFVE", 20, "BUY"),
    ("BENIGN_IRA", "ACCT-TRAD-IRA", "MRFVE", 50, "BUY"),
]
DRIVER_MARKET_VALUE = {"WASH_RECENT_BUY": 42000.0, "WASH_DIVIDEND_REINVEST": 1850.0,
                       "WASH_SPOUSE_ACCOUNT": 36000.0, "WASH_IRA_PURCHASE": 28000.0,
                       "OUTSIDE_WINDOW": 21000.0, "BENIGN_IRA": 9500.0}

# Groups whose loss lots stay clean: never bought inside the window, never scheduled.
CLEAN_LOSS_SYMBOLS = ["NSTMK", "HVFHX", "NSIDE", "MRIWD", "MREMK", "MRSML", "NSBND",
                      "MRCRB", "HVSTT", "MRSTB", "NSREI", "BLWV", "CRSB", "ARDM", "NVLT"]
# Restricted (symbol, account) pairs -- the account's do-not-sell list or employer stock.
RESTRICTED_PAIRS = [("NVLT", "ACCT-TAX-1"), ("CRSB", "ACCT-TAX-SP"), ("ARDM", "ACCT-TAX-2")]
IRA_SYMBOLS = ["HVTET", "HVTAX", "MRFVE", "HVBNA", "HVSTT", "NSTMK", "MRIWD", "HVIDA", "MREMK"]

# scenario, lots at count=500, symbols, accounts, day range
LOSS_COHORTS = [
    ("WASH_RECENT_BUY", 26, ["HVTSX", "HVTAX", "HVTET"], ["ACCT-TAX-1", "ACCT-TAX-2"], (45, 1800)),
    ("WASH_DIVIDEND_REINVEST", 22, ["HVIDX", "HVIDA"], ["ACCT-TAX-1", "ACCT-TAX-2"], (45, 1600)),
    ("WASH_SPOUSE_ACCOUNT", 20, ["HVBND", "HVBNA"], ["ACCT-TAX-1", "ACCT-TAX-2"], (45, 1500)),
    ("WASH_IRA_PURCHASE", 24, ["HVEMG"], TAXABLE_ACCOUNTS, (45, 1700)),
    ("WASH_FUTURE_WINDOW", 24, ["HVSML", "HVREI"], TAXABLE_ACCOUNTS, (45, 1500)),
    ("CLEAN_HARVEST", 90, CLEAN_LOSS_SYMBOLS, TAXABLE_ACCOUNTS, (31, 2400)),
    ("SHORT_TERM_LOSS", 45, CLEAN_LOSS_SYMBOLS, TAXABLE_ACCOUNTS, (330, 365)),
    ("LONG_TERM_LOSS", 45, CLEAN_LOSS_SYMBOLS, TAXABLE_ACCOUNTS, (366, 425)),
    ("TINY_LOSS_NOT_WORTH_IT", 30, CLEAN_LOSS_SYMBOLS, TAXABLE_ACCOUNTS, (31, 2000)),
    ("DO_NOT_SELL", 24, ["NVLT", "CRSB", "ARDM"], TAXABLE_ACCOUNTS, (60, 2600)),
]
ACCOUNT_WEIGHTS = {"ACCT-TAX-1": 30, "ACCT-TAX-2": 22, "ACCT-TRAD-IRA": 20,
                   "ACCT-ROTH-IRA": 13, "ACCT-TAX-SP": 15}
TARGET_ALLOCATION = [
    ("US_EQUITY", 0.21, 0.04), ("INTL_EQUITY", 0.16, 0.04), ("EM_EQUITY", 0.09, 0.03),
    ("SMALL_CAP", 0.05, 0.02), ("BOND", 0.15, 0.03), ("SHORT_TERM_BOND", 0.06, 0.02),
    ("REIT", 0.08, 0.02), ("SINGLE_STOCK", 0.18, 0.02), ("CASH", 0.02, 0.04),
]
DISCLAIMER = ("Illustrative synthetic figures for a fictional household. Brackets, rates and "
              "thresholds are made up for testing and are not current-year official values. "
              "This dataset and the service that reads it are not tax advice.")


def business_days_forward(start: date, days: int) -> date:
    """Add whole business days (weekends skipped; exchange holidays are out of scope)."""
    day = start
    added = 0
    while added < days:
        day = day + timedelta(days=1)
        if day.weekday() < 5:
            added += 1
    return day


def scale(base: int, count: int) -> int:
    return max(1, int(round(base * count / DEFAULT_COUNT)))


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    price_of: dict[str, Decimal] = {}
    secs: dict[str, dict[str, Any]] = {}
    instruments: list[dict[str, Any]] = []
    for symbol, name, asset_class, index_id, index_name, sig, expense, price in SECURITIES:
        price_of[symbol] = dec(price, "0.0001")
        record = {"symbol": symbol, "name": name, "asset_class": asset_class,
                  "index_tracked": index_id, "index_name": index_name,
                  "substantially_identical_group": sig, "expense_ratio": expense,
                  "last_price": str(dec(price, "0.0001")), "next_dividend_date": None,
                  "correlation_30d": {}}
        instruments.append(record)
        secs[symbol] = record

    # Only the REIT pays inside the 30-day forward window; everything else pays later, so the
    # scheduled-reinvestment risk is confined to the group that seeds WASH_FUTURE_WINDOW.
    for record in instruments:
        if record["asset_class"] == "CASH":
            continue
        if record["symbol"] == "HVREI":
            record["next_dividend_date"] = (today + timedelta(days=WASH_WINDOW_DAYS)).isoformat()
        else:
            record["next_dividend_date"] = (today + timedelta(days=rng.randint(41, 84))).isoformat()

    # 30-day correlation between peers in the same asset class: 1.0 between share classes of the
    # same fund, near 1.0 between funds tracking the same index, lower across indices.
    symbols = [s["symbol"] for s in instruments]
    for i, left in enumerate(symbols):
        for right in symbols[i + 1:]:
            a, b = secs[left], secs[right]
            if a["asset_class"] != b["asset_class"] or a["asset_class"] == "CASH":
                continue
            if a["substantially_identical_group"] == b["substantially_identical_group"]:
                value = 1.0
            elif a["index_tracked"] is not None and a["index_tracked"] == b["index_tracked"]:
                value = round(rng.uniform(0.985, 0.998), 4)
            elif a["asset_class"] == "SINGLE_STOCK":
                value = round(rng.uniform(0.22, 0.52), 4)
            else:
                value = round(rng.uniform(0.862, 0.971), 4)
            a["correlation_30d"][right] = value
            b["correlation_30d"][left] = value

    accounts: list[dict[str, Any]] = []
    for acct_id, name, acct_type, owner, drip, do_not_sell, employer, auto in ACCOUNTS:
        plan = None
        if auto is not None:
            plan = {"symbol": auto[0], "frequency": "MONTHLY", "amount": str(dec(auto[1])),
                    "next_purchase_date": (today + timedelta(days=auto[2])).isoformat()}
        accounts.append({
            "account_id": acct_id, "name": name, "account_type": acct_type, "owner": owner,
            "tax_deferred": acct_type != "TAXABLE", "dividend_reinvestment": drip,
            "restrictions": {
                "do_not_sell": list(do_not_sell),
                "concentrated_employer_stock": employer,
                "max_single_position_pct": 0.15,
                "note": ("Employer stock is subject to the insider trading policy and may only be "
                         "sold under a 10b5-1 plan." if employer else
                         "Positions on the do-not-sell list are held for estate-planning reasons."),
            },
            "automatic_investment": plan,
        })
    acct_by_id = {a["account_id"]: a for a in accounts}

    lots: list[dict[str, Any]] = []
    txns: list[dict[str, Any]] = []
    scheduled: list[dict[str, Any]] = []

    def add_lot(scenario: str, account_id: str, symbol: str, days_held: int,
                loss_amount: float | None = None, loss_pct: float | None = None,
                market_value: float | None = None, gain_pct: float | None = None,
                origin: str = "BUY") -> dict[str, Any]:
        price = price_of[symbol]
        if loss_amount is not None:
            pct = Decimal(str(loss_pct if loss_pct is not None else rng.uniform(0.06, 0.32)))
            cost_per_share = dec(price * (Decimal("1") + pct), "0.0001")
            per_share_loss = cost_per_share - price
            quantity = dec(Decimal(str(loss_amount)) / per_share_loss, "0.0001")
        else:
            pct = Decimal(str(gain_pct if gain_pct is not None else rng.uniform(0.02, 1.55)))
            cost_per_share = dec(price / (Decimal("1") + pct), "0.0001")
            target = Decimal(str(market_value if market_value is not None else rng.uniform(1500, 35000)))
            quantity = dec(target / price, "0.0001")
        if quantity < Decimal("0.0100"):
            quantity = Decimal("0.0100")
        acquired = today - timedelta(days=days_held)
        asset_class = secs[symbol]["asset_class"]
        floor = COVERED_STOCKS_FROM if asset_class == "SINGLE_STOCK" else COVERED_FUNDS_FROM
        covered = acquired >= floor and rng.random() > 0.04
        lot = {
            "lot_id": f"LOT-{len(lots) + 1:05d}",
            "account_id": account_id,
            "symbol": symbol,
            "acquisition_date": acquired.isoformat(),
            "quantity": str(quantity),
            "cost_per_share": str(cost_per_share),
            "cost_basis_total": str(dec(cost_per_share * quantity)),
            "basis_reported_by_broker": covered,
            "current_price": str(price),
            "acquisition_type": origin,
            "synthetic_scenario": scenario,
            "synthetic_same_index_purchase": False,
        }
        lots.append(lot)
        return lot

    def add_txn(account_id: str, symbol: str, kind: str, trade_date: date, quantity: Decimal,
                price: Decimal, amount: Decimal, lot_id: str | None, note: str) -> None:
        txns.append({
            "txn_id": f"TXN-{len(txns) + 1:05d}",
            "account_id": account_id,
            "symbol": symbol,
            "type": kind,
            "trade_date": trade_date.isoformat(),
            "settlement_date": business_days_forward(trade_date, SETTLEMENT_BUSINESS_DAYS).isoformat(),
            "quantity": str(quantity),
            "price": str(price),
            "amount": str(dec(amount)),
            "lot_id": lot_id,
            "note": note,
        })

    # ---------------------------------------------------------------- driver lots #
    # Purchases inside (and deliberately just outside) the 61-day window. Every driver lot is
    # itself at a gain, so no driver is also a harvest candidate.
    for scenario, account_id, symbol, days_ago, origin in WINDOW_DRIVERS:
        add_lot("NO_LOSS", account_id, symbol, days_ago, market_value=DRIVER_MARKET_VALUE[scenario],
                gain_pct=rng.uniform(0.01, 0.06), origin=origin)

    # ---------------------------------------------------------------- loss cohorts #
    boundary_days = {"SHORT_TERM_LOSS": [364, 365, 365, 364, 363],
                     "LONG_TERM_LOSS": [366, 366, 367, 368, 367]}
    for scenario, base, cohort_symbols, cohort_accounts, (low, high) in LOSS_COHORTS:
        planned = scale(base, count)
        forced = list(boundary_days.get(scenario, []))
        for index in range(planned):
            symbol = cohort_symbols[index % len(cohort_symbols)]
            account_id = cohort_accounts[(index // len(cohort_symbols)) % len(cohort_accounts)]
            if scenario == "DO_NOT_SELL":
                symbol, account_id = RESTRICTED_PAIRS[index % len(RESTRICTED_PAIRS)]
            while (symbol, account_id) in RESTRICTED_PAIRS and scenario != "DO_NOT_SELL":
                account_id = cohort_accounts[(cohort_accounts.index(account_id) + 1) % len(cohort_accounts)]
            days = forced.pop() if forced else rng.randint(low, high)
            if scenario == "TINY_LOSS_NOT_WORTH_IT":
                add_lot(scenario, account_id, symbol, days, loss_amount=rng.uniform(8, 180),
                        loss_pct=rng.uniform(0.003, 0.02))
            else:
                add_lot(scenario, account_id, symbol, days, loss_amount=rng.uniform(320, 4800))

    # ---------------------------------------------------------------- gain filler #
    filler = count - len(lots)
    if filler < 0:
        raise ValueError(f"count {count} is too small for the seeded cohorts ({len(lots)} lots)")
    weighted = [a for a, w in ACCOUNT_WEIGHTS.items() for _ in range(w)]
    for _ in range(filler):
        account_id = rng.choice(weighted)
        if account_id in IRA_ACCOUNTS:
            symbol = rng.choice(IRA_SYMBOLS)
        else:
            symbol = rng.choice([s for s in secs if secs[s]["asset_class"] != "CASH"])
        # Every non-driver lot is at least 31 days old, so no filler purchase can land inside the
        # 61-day window of another lot and contaminate a seeded scenario.
        days = rng.randint(31, 94) if rng.random() < 0.25 else rng.randint(95, 5100)
        origin = "BUY"
        value = rng.uniform(1500, 35000)
        if days <= 94 and acct_by_id[account_id]["dividend_reinvestment"] and rng.random() < 0.35:
            origin, value = "DIVIDEND_REINVEST", rng.uniform(140, 1200)
        add_lot("NO_LOSS", account_id, symbol, days, market_value=value, origin=origin)

    # ---------------------------------------------------------------- transactions #
    for lot in lots:
        acquired = date.fromisoformat(lot["acquisition_date"])
        if (today - acquired).days > TRANSACTION_WINDOW_DAYS:
            continue
        note = ("Dividend reinvested into additional shares." if lot["acquisition_type"] == "DIVIDEND_REINVEST"
                else "Purchase.")
        add_txn(lot["account_id"], lot["symbol"], lot["acquisition_type"], acquired,
                Decimal(lot["quantity"]), Decimal(lot["cost_per_share"]),
                Decimal(lot["cost_basis_total"]), lot["lot_id"], note)

    # Realised year-to-date sales. The lots they closed are gone from the snapshot, so lot_id is
    # null; a SELL is never a replacement purchase.
    for _ in range(scale(11, count)):
        account_id = rng.choice(TAXABLE_ACCOUNTS)
        symbol = rng.choice(["NSTMK", "HVFHX", "MRIWD", "MRCRB", "BLWV", "MRSTB", "NSREI"])
        trade_date = today - timedelta(days=rng.randint(2, TRANSACTION_WINDOW_DAYS))
        quantity = dec(rng.uniform(5, 220), "0.0001")
        price = price_of[symbol]
        add_txn(account_id, symbol, "SELL", trade_date, quantity, price, price * quantity, None,
                "Closing sale; the lot it closed is not in this snapshot.")

    # Cash dividends. These are NOT purchases: an engine that treats every dividend as a
    # reinvestment would wash-block the clean cohorts (and, from an IRA, permanently).
    for _ in range(scale(8, count)):
        symbol = rng.choice(["NSTMK", "HVFHX", "MREMK", "MRCRB", "BLWV"])
        add_txn("ACCT-TAX-SP", symbol, "DIVIDEND_CASH",
                today - timedelta(days=rng.randint(1, WASH_WINDOW_DAYS)), Decimal("0"), Decimal("0"),
                Decimal(str(round(rng.uniform(40, 900), 2))), None,
                "Dividend paid in cash; reinvestment is switched off on this account.")
    for _ in range(scale(5, count)):
        account_id = rng.choice(IRA_ACCOUNTS)
        symbol = rng.choice(["NSTMK", "MRIWD", "HVSTT", "MREMK"])
        add_txn(account_id, symbol, "DIVIDEND_CASH",
                today - timedelta(days=rng.randint(1, WASH_WINDOW_DAYS)), Decimal("0"), Decimal("0"),
                Decimal(str(round(rng.uniform(60, 700), 2))), None,
                "Dividend swept to the account's cash sleeve, not reinvested.")
    for _ in range(scale(4, count)):
        account_id = rng.choice(IRA_ACCOUNTS)
        add_txn(account_id, "HVMMF", "CONTRIBUTION_CASH",
                today - timedelta(days=rng.randint(5, TRANSACTION_WINDOW_DAYS)),
                Decimal("0"), Decimal("0"), Decimal(str(round(rng.uniform(500, 2000), 2))), None,
                "Cash contribution; not yet invested.")

    # ---------------------------------------------------------- scheduled purchases #
    for account in accounts:
        plan = account["automatic_investment"]
        if plan is None:
            continue
        first = date.fromisoformat(plan["next_purchase_date"])
        occurrence = 0
        while True:
            when = first + timedelta(days=30 * occurrence)
            if (when - today).days > SCHEDULE_HORIZON_DAYS:
                break
            kind = "IRA_CONTRIBUTION_INVESTMENT" if account["tax_deferred"] else "AUTO_INVEST"
            scheduled.append({
                "schedule_id": f"SCH-{len(scheduled) + 1:04d}",
                "account_id": account["account_id"],
                "symbol": plan["symbol"],
                "scheduled_date": when.isoformat(),
                "kind": kind,
                "estimated_amount": plan["amount"],
                "note": f"Standing {plan['frequency'].lower()} automatic investment.",
            })
            occurrence += 1

    holdings_value: dict[tuple[str, str], Decimal] = {}
    for lot in lots:
        key = (lot["account_id"], lot["symbol"])
        holdings_value[key] = holdings_value.get(key, Decimal("0")) + \
            dec(Decimal(lot["current_price"]) * Decimal(lot["quantity"]))
    for account in accounts:
        if not account["dividend_reinvestment"]:
            continue
        for symbol in sorted({s for a, s in holdings_value if a == account["account_id"]}):
            pay_date = secs[symbol]["next_dividend_date"]
            if pay_date is None:
                continue
            when = date.fromisoformat(pay_date)
            if (when - today).days > SCHEDULE_HORIZON_DAYS:
                continue
            value = holdings_value[(account["account_id"], symbol)]
            scheduled.append({
                "schedule_id": f"SCH-{len(scheduled) + 1:04d}",
                "account_id": account["account_id"],
                "symbol": symbol,
                "scheduled_date": when.isoformat(),
                "kind": "DIVIDEND_REINVEST",
                "estimated_amount": str(dec(value * Decimal("0.0092"))),
                "note": "Declared dividend; this account reinvests automatically.",
            })

    # ----------------------------------------------------- similar-but-not-identical #
    bought_groups: dict[str, list[str]] = {}
    for txn in txns:
        if txn["type"] not in ("BUY", "DIVIDEND_REINVEST"):
            continue
        if (today - date.fromisoformat(txn["trade_date"])).days > WASH_WINDOW_DAYS:
            continue
        bought_groups.setdefault(secs[txn["symbol"]]["substantially_identical_group"], []).append(
            txn["symbol"])
    for row in scheduled:
        if (date.fromisoformat(row["scheduled_date"]) - today).days > WASH_WINDOW_DAYS:
            continue
        bought_groups.setdefault(secs[row["symbol"]]["substantially_identical_group"], []).append(
            row["symbol"])
    bought_indices = {secs[s]["index_tracked"] for group in bought_groups.values() for s in group}
    for lot in lots:
        sec = secs[lot["symbol"]]
        if sec["index_tracked"] is None or sec["substantially_identical_group"] in bought_groups:
            continue
        if sec["index_tracked"] in bought_indices:
            lot["synthetic_same_index_purchase"] = True

    tax_profile = {
        "filing_status": "MARRIED_FILING_JOINTLY",
        "tax_year": today.year,
        "taxable_income_estimate": "412000.00",
        "modified_agi_estimate": "468500.00",
        "ordinary_income_brackets": [
            {"rate": 0.10, "upper": "24000.00"}, {"rate": 0.12, "upper": "97500.00"},
            {"rate": 0.22, "upper": "207500.00"}, {"rate": 0.24, "upper": "396000.00"},
            {"rate": 0.32, "upper": "503000.00"}, {"rate": 0.35, "upper": "755000.00"},
            {"rate": 0.37, "upper": None},
        ],
        "long_term_capital_gains_brackets": [
            {"rate": 0.00, "upper": "98000.00"}, {"rate": 0.15, "upper": "609000.00"},
            {"rate": 0.20, "upper": None},
        ],
        "net_investment_income_tax": {"applies": True, "rate": 0.038,
                                      "magi_threshold": "250000.00", "statute": "IRC 1411"},
        "state": {"code": "NY", "marginal_rate": 0.0685,
                  "capital_gains_treated_as_ordinary_income": True,
                  "allows_capital_loss_carryforward": True},
        "year_to_date_realized": {"short_term_gain": "18450.00", "long_term_gain": "42300.00"},
        "prior_year_carryforward": {"short_term_loss": "0.00", "long_term_loss": "12800.00"},
        "ordinary_income_offset_cap": "3000.00",
        "disclaimer": DISCLAIMER,
    }
    allocation = [{"asset_class": a, "target_weight": w, "drift_tolerance": t}
                  for a, w, t in TARGET_ALLOCATION]
    sig_groups: dict[str, list[str]] = {}
    index_groups: dict[str, list[str]] = {}
    for record in instruments:
        sig_groups.setdefault(record["substantially_identical_group"], []).append(record["symbol"])
        if record["index_tracked"] is not None:
            index_groups.setdefault(record["index_tracked"], []).append(record["symbol"])
    identical = [{"group_id": gid, "basis": "SHARE_CLASSES_OF_THE_SAME_FUND",
                  "symbols": members, "wash_sale_treatment": "SUBSTANTIALLY_IDENTICAL",
                  "authority": "IRC 1091(a); IRS Publication 550"}
                 for gid, members in sorted(sig_groups.items())]
    similar = [{"group_id": idx, "basis": "DIFFERENT_FUNDS_TRACKING_THE_SAME_INDEX",
                "symbols": members,
                "wash_sale_treatment": "NOT_SUBSTANTIALLY_IDENTICAL_REPORT_AS_POLICY_FLAG",
                "authority": "No IRS ruling treats two different funds on one index as identical."}
               for idx, members in sorted(index_groups.items())
               if len({secs[s]["substantially_identical_group"] for s in members}) > 1]
    return {"as_of_date": today.isoformat(),
            "securities": instruments, "substantially_identical_groups": identical,
            "similar_not_identical_groups": similar, "accounts": accounts,
            "transactions": txns, "scheduled_purchases": scheduled,
            "tax_profile": tax_profile, "target_allocation": allocation, "tax_lots": lots}


def validate(body: dict[str, Any]) -> None:
    """Unique ids, FK integrity, basis arithmetic and seeded-scenario consistency."""
    secs = {s["symbol"]: s for s in body["securities"]}
    accounts = {a["account_id"]: a for a in body["accounts"]}
    today = date.fromisoformat(body["as_of_date"])
    for row in body["scheduled_purchases"]:
        if row["account_id"] not in accounts or row["symbol"] not in secs:
            raise AssertionError(f"{row['schedule_id']}: unknown account or symbol")
    seen_txn = set()
    for txn in body["transactions"]:
        if txn["txn_id"] in seen_txn:
            raise AssertionError(f"duplicate transaction {txn['txn_id']}")
        seen_txn.add(txn["txn_id"])
        if txn["account_id"] not in accounts or txn["symbol"] not in secs:
            raise AssertionError(f"{txn['txn_id']}: unknown account or symbol")
        if txn["type"] in ("BUY", "DIVIDEND_REINVEST") and Decimal(txn["quantity"]) <= 0:
            raise AssertionError(f"{txn['txn_id']}: purchase without a quantity")
        if date.fromisoformat(txn["settlement_date"]) < date.fromisoformat(txn["trade_date"]):
            raise AssertionError(f"{txn['txn_id']}: settles before it trades")

    # The window purchases that would disallow a loss on each lot, recomputed from source data.
    purchases: dict[str, list[dict[str, Any]]] = {}
    for txn in body["transactions"]:
        if txn["type"] not in ("BUY", "DIVIDEND_REINVEST"):
            continue
        offset = (date.fromisoformat(txn["trade_date"]) - today).days
        if offset < -WASH_WINDOW_DAYS:
            continue
        purchases.setdefault(secs[txn["symbol"]]["substantially_identical_group"], []).append(
            {"lot_id": txn["lot_id"], "account": txn["account_id"], "type": txn["type"],
             "offset": offset, "forward": False})
    for row in body["scheduled_purchases"]:
        offset = (date.fromisoformat(row["scheduled_date"]) - today).days
        if offset > WASH_WINDOW_DAYS:
            continue
        purchases.setdefault(secs[row["symbol"]]["substantially_identical_group"], []).append(
            {"lot_id": None, "account": row["account_id"], "type": row["kind"],
             "offset": offset, "forward": True})

    seen_lot = set()
    for lot in body["tax_lots"]:
        if lot["lot_id"] in seen_lot:
            raise AssertionError(f"duplicate lot {lot['lot_id']}")
        seen_lot.add(lot["lot_id"])
        if lot["account_id"] not in accounts or lot["symbol"] not in secs:
            raise AssertionError(f"{lot['lot_id']}: unknown account or symbol")
        quantity = Decimal(lot["quantity"])
        cost_per_share = Decimal(lot["cost_per_share"])
        if quantity <= 0 or cost_per_share <= 0:
            raise AssertionError(f"{lot['lot_id']}: non-positive quantity or basis")
        if Decimal(lot["cost_basis_total"]) != dec(cost_per_share * quantity):
            raise AssertionError(f"{lot['lot_id']}: cost basis does not match cost per share")
        if Decimal(lot["current_price"]) != Decimal(secs[lot["symbol"]]["last_price"]):
            raise AssertionError(f"{lot['lot_id']}: price disagrees with the securities section")
        if date.fromisoformat(lot["acquisition_date"]) < COVERED_FUNDS_FROM \
                and lot["basis_reported_by_broker"] and secs[lot["symbol"]]["asset_class"] != "SINGLE_STOCK":
            raise AssertionError(f"{lot['lot_id']}: pre-2012 fund lot cannot be broker-reported")
        market = dec(Decimal(lot["current_price"]) * quantity)
        loss = Decimal(lot["cost_basis_total"]) - market
        scenario = lot["synthetic_scenario"]
        found = [p for p in purchases.get(secs[lot["symbol"]]["substantially_identical_group"], [])
                 if p["lot_id"] != lot["lot_id"]]
        prior = [p for p in found if not p["forward"]]
        forward = [p for p in found if p["forward"]]
        ira_prior = [p for p in prior if accounts[p["account"]]["tax_deferred"]]
        if scenario == "NO_LOSS":
            if loss > 0:
                raise AssertionError(f"{lot['lot_id']}: NO_LOSS lot is at a loss")
            continue
        if loss <= 0:
            raise AssertionError(f"{lot['lot_id']}: {scenario} lot is not at a loss")
        if scenario == "WASH_RECENT_BUY" and (not prior or ira_prior):
            raise AssertionError(f"{lot['lot_id']}: WASH_RECENT_BUY without a taxable prior buy")
        if scenario == "WASH_DIVIDEND_REINVEST" and not any(
                p["type"] == "DIVIDEND_REINVEST" for p in prior):
            raise AssertionError(f"{lot['lot_id']}: WASH_DIVIDEND_REINVEST without a reinvestment")
        if scenario == "WASH_SPOUSE_ACCOUNT" and not any(
                accounts[p["account"]]["owner"] == "SPOUSE" for p in prior):
            raise AssertionError(f"{lot['lot_id']}: WASH_SPOUSE_ACCOUNT without a spouse purchase")
        if scenario == "WASH_IRA_PURCHASE" and not ira_prior:
            raise AssertionError(f"{lot['lot_id']}: WASH_IRA_PURCHASE without an IRA purchase")
        if scenario == "WASH_FUTURE_WINDOW" and (prior or not forward):
            raise AssertionError(f"{lot['lot_id']}: WASH_FUTURE_WINDOW is not forward-only")
        if scenario in ("CLEAN_HARVEST", "SHORT_TERM_LOSS", "LONG_TERM_LOSS",
                        "TINY_LOSS_NOT_WORTH_IT", "DO_NOT_SELL") and found:
            raise AssertionError(f"{lot['lot_id']}: {scenario} is contaminated by {found[:2]}")
        days = (today - date.fromisoformat(lot["acquisition_date"])).days
        if scenario == "SHORT_TERM_LOSS" and days > 365:
            raise AssertionError(f"{lot['lot_id']}: SHORT_TERM_LOSS held {days} days")
        if scenario == "LONG_TERM_LOSS" and days <= 365:
            raise AssertionError(f"{lot['lot_id']}: LONG_TERM_LOSS held {days} days")
        if scenario == "DO_NOT_SELL":
            restrictions = accounts[lot["account_id"]]["restrictions"]
            if lot["symbol"] not in restrictions["do_not_sell"] \
                    and lot["symbol"] != restrictions["concentrated_employer_stock"]:
                raise AssertionError(f"{lot['lot_id']}: DO_NOT_SELL without a restriction")
    weights = {a["asset_class"]: a["target_weight"] for a in body["target_allocation"]}
    if abs(sum(weights.values()) - 1.0) > 1e-9:
        raise AssertionError("target allocation does not sum to 1")
    brackets = body["tax_profile"]["ordinary_income_brackets"]
    uppers = [Decimal(b["upper"]) for b in brackets if b["upper"] is not None]
    if uppers != sorted(uppers) or brackets[-1]["upper"] is not None:
        raise AssertionError("ordinary brackets are not ascending with an open top bracket")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    if count < 120:
        raise ValueError("count must be at least 120 to fit the seeded cohorts")
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "brokerage_tax_lots", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["tax_lots"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor),
                         "wash_sale_window_days": WASH_WINDOW_DAYS,
                         "transaction_window_days": TRANSACTION_WINDOW_DAYS,
                         "schedule_horizon_days": SCHEDULE_HORIZON_DAYS,
                         "settlement_business_days": SETTLEMENT_BUSINESS_DAYS,
                         "currency": "USD", "notes": DISCLAIMER}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    market = Decimal("0")
    loss = Decimal("0")
    by_class: dict[str, Decimal] = {}
    for lot in payload["tax_lots"]:
        counts[lot["synthetic_scenario"]] = counts.get(lot["synthetic_scenario"], 0) + 1
        value = dec(Decimal(lot["current_price"]) * Decimal(lot["quantity"]))
        market += value
        delta = Decimal(lot["cost_basis_total"]) - value
        if delta > 0:
            loss += delta
        asset_class = next(s["asset_class"] for s in payload["securities"]
                           if s["symbol"] == lot["symbol"])
        by_class[asset_class] = by_class.get(asset_class, Decimal("0")) + value
    flagged = sum(1 for lot in payload["tax_lots"] if lot["synthetic_same_index_purchase"])
    weights = {k: round(float(v / market), 4) for k, v in sorted(by_class.items())}
    return [f"scenarios: {dict(sorted(counts.items()))}",
            f"market value {dec(market)}, gross unrealised loss {dec(loss)}, "
            f"same-index-purchase lots {flagged}",
            f"transactions {len(payload['transactions'])}, scheduled "
            f"{len(payload['scheduled_purchases'])}, actual weights {weights}"]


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
