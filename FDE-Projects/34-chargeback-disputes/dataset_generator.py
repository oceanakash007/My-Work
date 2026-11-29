#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``disputes_ledger.json`` for the Card Chargeback Dispute Lifecycle
service.

Sections
--------
* ``merchant_profile``: the merchant's processing profile -- statement
  descriptor, MCC, acquirer, settlement currency, monthly transaction count
  and sales volume (overall and split by network), card-present versus
  e-commerce mix, 3-D Secure coverage, and the dispute and fraud ratios the
  acquirer reported for the previous monitoring month.
* ``networks``: per-network response windows by dispute stage, the fee
  schedule (chargeback, representment, pre-arbitration, arbitration, refund
  processing) and the ECI values that count as authenticated or attempted
  3-D Secure for that network.
* ``reason_codes``: the reason-code catalogue -- Visa 10.1-10.5, 11.x, 12.x
  and 13.1-13.9, Mastercard 4837/4853/4855/4863/4870/4871/4834/4808/4860,
  American Express F24/F29/F30/C02/C05/C08/C31/P07/P08/A01 and Discover
  UA01/UA02/UA05/RG/RM/RN2/DP/LP/AT/AW. Each entry carries its category, its
  response window, whether representment is permitted, whether a liability
  shift applies, and the required and supporting evidence matrix.
* ``monitoring_programmes``: illustrative Visa VDMP/VFMP, Mastercard
  ECM/ECP, Amex and Discover fraud-monitoring thresholds.
* ``fx_rates_to_usd``: fixed conversion rates used to express every dispute
  in the settlement currency.
* ``disputes``: 500 open disputes -- the record set. Each holds the
  underlying transaction (authorisation data, AVS and CVV results, 3-D Secure
  status and ECI, entry mode, EMV chip read, terminal capability, token,
  recurring flag, descriptor used), the order and fulfilment record (delivery
  address match, tracking and delivery confirmation, digital-goods access
  log, terms acceptance, prior successful transactions on the same card,
  refund history, subscription state), the dispute itself (network, reason
  code, amount, currency, received date, network-stated deadline, stage) and
  the evidence the merchant actually holds.

Seeded scenarios (``synthetic_scenario``): CLEAN_WIN, FRIENDLY_FRAUD,
TRUE_FRAUD_EMV_SHIFT, TRUE_FRAUD_3DS_SHIFT, ALREADY_REFUNDED,
DUPLICATE_PROCESSING, SUBSCRIPTION_CANCELLED, NOT_RECEIVED_NO_TRACKING,
LATE_PRESENTMENT, CREDIT_NOT_PROCESSED, PAST_DEADLINE (ground truth for
tests; the service never reads them).

All windows, fees and monitoring thresholds are illustrative and must be
refreshed from the current network rule books before operational use.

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
import uuid
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "disputes_ledger.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 34_2026
SCHEMA_VERSION = "1.0.0"

MERCHANT_DESCRIPTOR = "NWOUTFIT* TRAILGEAR"

# --------------------------------------------------------------------------- #
# Evidence vocabulary                                                         #
# --------------------------------------------------------------------------- #
EVIDENCE_KEYS = (
    "REBUTTAL_LETTER", "TRANSACTION_RECEIPT", "AUTHORIZATION_RECORD", "CLEARING_RECORD", "DESCRIPTOR_EVIDENCE",
    "AVS_CVV_MATCH_RECORD", "THREE_DS_AUTHENTICATION_LOG", "IP_DEVICE_MATCH_EVIDENCE", "CARDHOLDER_IDENTIFICATION",
    "PRIOR_UNDISPUTED_TRANSACTIONS", "PROOF_OF_DELIVERY", "SIGNED_DELIVERY_RECEIPT", "DIGITAL_GOODS_ACCESS_LOG",
    "SERVICE_PROVIDED_PROOF", "MERCHANDISE_DESCRIPTION", "TERMS_AND_CONDITIONS_ACCEPTANCE",
    "CANCELLATION_POLICY_DISCLOSURE", "CANCELLATION_RECORD", "REFUND_PROOF", "DUPLICATE_CHECK_RECORD",
    "CURRENCY_CONVERSION_RECORD", "EMV_TERMINAL_CERTIFICATION", "CARD_IMPRINT_OR_PIN_RECORD",
    "FRAUD_MONITORING_EXIT_PROOF",
)
# Document types the merchant either keeps on file or does not; nothing in the
# transaction record can confirm or deny them.
TRUSTED_EVIDENCE = frozenset({"REBUTTAL_LETTER", "TRANSACTION_RECEIPT", "CLEARING_RECORD", "MERCHANDISE_DESCRIPTION",
                              "CURRENCY_CONVERSION_RECORD", "FRAUD_MONITORING_EXIT_PROOF"})
BASE_EVIDENCE = ("REBUTTAL_LETTER", "TRANSACTION_RECEIPT")

# --------------------------------------------------------------------------- #
# Networks: stage windows (calendar days), fee schedule, 3-D Secure ECI       #
# --------------------------------------------------------------------------- #
NETWORKS = (
    ("VISA", "Visa Core Rules and Visa Product and Service Rules / Visa Claims Resolution (illustrative)",
     {"INQUIRY": 30, "FIRST_CHARGEBACK": 30, "REPRESENTMENT": 30, "PRE_ARBITRATION": 30, "ARBITRATION": 10},
     (25.00, 15.00, 75.00, 500.00, 0.35), ("05",), ("06",)),
    ("MASTERCARD", "Mastercard Chargeback Guide (illustrative)",
     {"INQUIRY": 45, "FIRST_CHARGEBACK": 45, "REPRESENTMENT": 45, "PRE_ARBITRATION": 30, "ARBITRATION": 10},
     (20.00, 12.50, 50.00, 300.00, 0.35), ("02",), ("01",)),
    ("AMEX", "American Express Merchant Regulations and Dispute Guide (illustrative)",
     {"INQUIRY": 20, "FIRST_CHARGEBACK": 20, "REPRESENTMENT": 20, "PRE_ARBITRATION": 20, "ARBITRATION": 10},
     (15.00, 10.00, 40.00, 250.00, 0.35), ("05",), ()),
    ("DISCOVER", "Discover Network Dispute Rules (illustrative)",
     {"INQUIRY": 30, "FIRST_CHARGEBACK": 30, "REPRESENTMENT": 30, "PRE_ARBITRATION": 30, "ARBITRATION": 10},
     (20.00, 12.00, 50.00, 300.00, 0.35), ("05",), ("06",)),
)
NETWORK_WEIGHTS = {"VISA": 52, "MASTERCARD": 30, "AMEX": 11, "DISCOVER": 7}

# --------------------------------------------------------------------------- #
# Reason-code catalogue: network, code, title, category, extra required       #
# evidence (on top of BASE_EVIDENCE), supporting evidence, liability shift,   #
# representment permitted                                                     #
# --------------------------------------------------------------------------- #
REASON_CODES = (
    # ---- Visa: 10.x fraud -------------------------------------------------- #
    ("VISA", "10.1", "EMV Liability Shift Counterfeit Fraud", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "AUTHORIZATION_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD", "CLEARING_RECORD"),
     True, True),
    ("VISA", "10.2", "EMV Liability Shift Non-Counterfeit Fraud", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "CARD_IMPRINT_OR_PIN_RECORD"), ("AUTHORIZATION_RECORD", "CLEARING_RECORD"),
     True, True),
    ("VISA", "10.3", "Other Fraud -- Card-Present Environment", "FRAUD",
     ("CARD_IMPRINT_OR_PIN_RECORD", "AUTHORIZATION_RECORD"),
     ("CARDHOLDER_IDENTIFICATION", "PRIOR_UNDISPUTED_TRANSACTIONS"), False, True),
    ("VISA", "10.4", "Other Fraud -- Card-Absent Environment", "FRAUD",
     ("CARDHOLDER_IDENTIFICATION", "PRIOR_UNDISPUTED_TRANSACTIONS"),
     ("AVS_CVV_MATCH_RECORD", "IP_DEVICE_MATCH_EVIDENCE", "DIGITAL_GOODS_ACCESS_LOG", "PROOF_OF_DELIVERY",
      "THREE_DS_AUTHENTICATION_LOG"), True, True),
    ("VISA", "10.5", "Visa Fraud Monitoring Program", "FRAUD",
     ("FRAUD_MONITORING_EXIT_PROOF",), (), False, False),
    # ---- Visa: 11.x authorisation ------------------------------------------ #
    ("VISA", "11.1", "Card Recovery Bulletin", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD",), ("CLEARING_RECORD", "CARD_IMPRINT_OR_PIN_RECORD"), False, True),
    ("VISA", "11.2", "Declined Authorization", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD",), ("CLEARING_RECORD",), False, True),
    ("VISA", "11.3", "No Authorization", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD", "CLEARING_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), False, True),
    # ---- Visa: 12.x processing error --------------------------------------- #
    ("VISA", "12.1", "Late Presentment", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), False, True),
    ("VISA", "12.2", "Incorrect Transaction Code", "PROCESSING_ERROR",
     ("CLEARING_RECORD",), ("AUTHORIZATION_RECORD",), False, True),
    ("VISA", "12.3", "Incorrect Currency", "PROCESSING_ERROR",
     ("CURRENCY_CONVERSION_RECORD", "CLEARING_RECORD"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("VISA", "12.4", "Incorrect Account Number", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), (), False, True),
    ("VISA", "12.5", "Incorrect Amount", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), ("MERCHANDISE_DESCRIPTION",), False, True),
    ("VISA", "12.6.1", "Duplicate Processing", "PROCESSING_ERROR",
     ("DUPLICATE_CHECK_RECORD", "CLEARING_RECORD"), ("PROOF_OF_DELIVERY", "MERCHANDISE_DESCRIPTION"), False, True),
    ("VISA", "12.6.2", "Paid by Other Means", "PROCESSING_ERROR",
     ("DUPLICATE_CHECK_RECORD", "CLEARING_RECORD"), ("REFUND_PROOF",), False, True),
    ("VISA", "12.7", "Invalid Data", "PROCESSING_ERROR",
     ("AUTHORIZATION_RECORD", "CLEARING_RECORD"), (), False, True),
    # ---- Visa: 13.x consumer disputes -------------------------------------- #
    ("VISA", "13.1", "Merchandise/Services Not Received", "CONSUMER_DISPUTE",
     ("PROOF_OF_DELIVERY",), ("SIGNED_DELIVERY_RECEIPT", "MERCHANDISE_DESCRIPTION",
                              "TERMS_AND_CONDITIONS_ACCEPTANCE", "DIGITAL_GOODS_ACCESS_LOG"), False, True),
    ("VISA", "13.2", "Cancelled Recurring Transaction", "CONSUMER_DISPUTE",
     ("CANCELLATION_POLICY_DISCLOSURE", "TERMS_AND_CONDITIONS_ACCEPTANCE", "CANCELLATION_RECORD"),
     ("SERVICE_PROVIDED_PROOF", "DIGITAL_GOODS_ACCESS_LOG"), False, True),
    ("VISA", "13.3", "Not as Described or Defective Merchandise", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "PROOF_OF_DELIVERY"),
     ("TERMS_AND_CONDITIONS_ACCEPTANCE", "SIGNED_DELIVERY_RECEIPT"), False, True),
    ("VISA", "13.4", "Counterfeit Merchandise", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "PROOF_OF_DELIVERY"), ("SERVICE_PROVIDED_PROOF",), False, True),
    ("VISA", "13.5", "Misrepresentation", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "TERMS_AND_CONDITIONS_ACCEPTANCE"),
     ("SERVICE_PROVIDED_PROOF", "DESCRIPTOR_EVIDENCE"), False, True),
    ("VISA", "13.6", "Credit Not Processed", "CONSUMER_DISPUTE",
     ("REFUND_PROOF", "CANCELLATION_POLICY_DISCLOSURE"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("VISA", "13.7", "Cancelled Merchandise/Services", "CONSUMER_DISPUTE",
     ("CANCELLATION_POLICY_DISCLOSURE", "CANCELLATION_RECORD"),
     ("TERMS_AND_CONDITIONS_ACCEPTANCE", "SERVICE_PROVIDED_PROOF"), False, True),
    ("VISA", "13.8", "Original Credit Transaction Not Accepted", "CONSUMER_DISPUTE",
     ("CLEARING_RECORD", "TERMS_AND_CONDITIONS_ACCEPTANCE"), (), False, True),
    ("VISA", "13.9", "Non-Receipt of Cash or Load Transaction Value", "CONSUMER_DISPUTE",
     ("CLEARING_RECORD", "PROOF_OF_DELIVERY"), ("AUTHORIZATION_RECORD",), False, True),
    # ---- Mastercard -------------------------------------------------------- #
    ("MASTERCARD", "4837", "No Cardholder Authorization", "FRAUD",
     ("CARDHOLDER_IDENTIFICATION", "PRIOR_UNDISPUTED_TRANSACTIONS"),
     ("AVS_CVV_MATCH_RECORD", "IP_DEVICE_MATCH_EVIDENCE", "PROOF_OF_DELIVERY", "THREE_DS_AUTHENTICATION_LOG",
      "DIGITAL_GOODS_ACCESS_LOG"), True, True),
    ("MASTERCARD", "4863", "Cardholder Does Not Recognize -- Potential Fraud", "FRAUD",
     ("DESCRIPTOR_EVIDENCE", "CARDHOLDER_IDENTIFICATION"),
     ("PRIOR_UNDISPUTED_TRANSACTIONS", "PROOF_OF_DELIVERY", "DIGITAL_GOODS_ACCESS_LOG",
      "AVS_CVV_MATCH_RECORD"), True, True),
    ("MASTERCARD", "4870", "Chip Liability Shift", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "AUTHORIZATION_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), True, True),
    ("MASTERCARD", "4871", "Chip/PIN Liability Shift", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "CARD_IMPRINT_OR_PIN_RECORD"), ("AUTHORIZATION_RECORD",), True, True),
    ("MASTERCARD", "4853", "Cardholder Dispute", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "TERMS_AND_CONDITIONS_ACCEPTANCE", "CANCELLATION_POLICY_DISCLOSURE"),
     ("PROOF_OF_DELIVERY", "CANCELLATION_RECORD", "SERVICE_PROVIDED_PROOF", "DIGITAL_GOODS_ACCESS_LOG"),
     False, True),
    ("MASTERCARD", "4855", "Goods or Services Not Provided", "CONSUMER_DISPUTE",
     ("PROOF_OF_DELIVERY",), ("SIGNED_DELIVERY_RECEIPT", "SERVICE_PROVIDED_PROOF",
                              "TERMS_AND_CONDITIONS_ACCEPTANCE"), False, True),
    ("MASTERCARD", "4860", "Credit Not Processed", "CONSUMER_DISPUTE",
     ("REFUND_PROOF", "CANCELLATION_POLICY_DISCLOSURE"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("MASTERCARD", "4834", "Point-of-Interaction Error", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "DUPLICATE_CHECK_RECORD"), ("AUTHORIZATION_RECORD", "CURRENCY_CONVERSION_RECORD"),
     False, True),
    ("MASTERCARD", "4808", "Authorization-Related Chargeback", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD", "CLEARING_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), False, True),
    # ---- American Express -------------------------------------------------- #
    ("AMEX", "F24", "No Cardmember Authorization", "FRAUD",
     ("CARDHOLDER_IDENTIFICATION", "PRIOR_UNDISPUTED_TRANSACTIONS"),
     ("AVS_CVV_MATCH_RECORD", "IP_DEVICE_MATCH_EVIDENCE", "PROOF_OF_DELIVERY", "THREE_DS_AUTHENTICATION_LOG",
      "DIGITAL_GOODS_ACCESS_LOG"), True, True),
    ("AMEX", "F29", "Card Not Present", "FRAUD",
     ("CARDHOLDER_IDENTIFICATION", "AVS_CVV_MATCH_RECORD"),
     ("PRIOR_UNDISPUTED_TRANSACTIONS", "PROOF_OF_DELIVERY", "THREE_DS_AUTHENTICATION_LOG",
      "DIGITAL_GOODS_ACCESS_LOG", "IP_DEVICE_MATCH_EVIDENCE"), True, True),
    ("AMEX", "F30", "EMV Counterfeit", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "AUTHORIZATION_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), True, True),
    ("AMEX", "C08", "Goods/Services Not Received or Only Partially Received", "CONSUMER_DISPUTE",
     ("PROOF_OF_DELIVERY",), ("SIGNED_DELIVERY_RECEIPT", "MERCHANDISE_DESCRIPTION", "SERVICE_PROVIDED_PROOF"),
     False, True),
    ("AMEX", "C02", "Credit Not Processed", "CONSUMER_DISPUTE",
     ("REFUND_PROOF", "CANCELLATION_POLICY_DISCLOSURE"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("AMEX", "C05", "Goods/Services Cancelled", "CONSUMER_DISPUTE",
     ("CANCELLATION_POLICY_DISCLOSURE", "CANCELLATION_RECORD"),
     ("TERMS_AND_CONDITIONS_ACCEPTANCE", "SERVICE_PROVIDED_PROOF"), False, True),
    ("AMEX", "C31", "Goods/Services Not as Described", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "PROOF_OF_DELIVERY"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("AMEX", "P08", "Duplicate Charge", "PROCESSING_ERROR",
     ("DUPLICATE_CHECK_RECORD", "CLEARING_RECORD"), ("PROOF_OF_DELIVERY",), False, True),
    ("AMEX", "P07", "Late Submission", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), (), False, True),
    ("AMEX", "A01", "Charge Amount Exceeds Authorization Amount", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD", "CLEARING_RECORD"), (), False, True),
    # ---- Discover ---------------------------------------------------------- #
    ("DISCOVER", "UA01", "Fraud -- Card Present Transaction", "FRAUD",
     ("CARD_IMPRINT_OR_PIN_RECORD", "AUTHORIZATION_RECORD"), ("CARDHOLDER_IDENTIFICATION",), False, True),
    ("DISCOVER", "UA02", "Fraud -- Card Not Present Transaction", "FRAUD",
     ("CARDHOLDER_IDENTIFICATION", "PRIOR_UNDISPUTED_TRANSACTIONS"),
     ("AVS_CVV_MATCH_RECORD", "IP_DEVICE_MATCH_EVIDENCE", "PROOF_OF_DELIVERY", "THREE_DS_AUTHENTICATION_LOG",
      "DIGITAL_GOODS_ACCESS_LOG"), True, True),
    ("DISCOVER", "UA05", "Fraud -- Chip Counterfeit Transaction", "FRAUD",
     ("EMV_TERMINAL_CERTIFICATION", "AUTHORIZATION_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), True, True),
    ("DISCOVER", "RG", "Non-Receipt of Goods, Services, or Cash", "CONSUMER_DISPUTE",
     ("PROOF_OF_DELIVERY",), ("SIGNED_DELIVERY_RECEIPT", "SERVICE_PROVIDED_PROOF"), False, True),
    ("DISCOVER", "RM", "Cardholder Disputes Quality of Goods or Services", "CONSUMER_DISPUTE",
     ("MERCHANDISE_DESCRIPTION", "TERMS_AND_CONDITIONS_ACCEPTANCE"),
     ("PROOF_OF_DELIVERY", "CANCELLATION_POLICY_DISCLOSURE", "CANCELLATION_RECORD"), False, True),
    ("DISCOVER", "RN2", "Credit Not Processed", "CONSUMER_DISPUTE",
     ("REFUND_PROOF", "CANCELLATION_POLICY_DISCLOSURE"), ("TERMS_AND_CONDITIONS_ACCEPTANCE",), False, True),
    ("DISCOVER", "DP", "Duplicate Processing", "PROCESSING_ERROR",
     ("DUPLICATE_CHECK_RECORD", "CLEARING_RECORD"), ("PROOF_OF_DELIVERY",), False, True),
    ("DISCOVER", "LP", "Late Presentment", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), (), False, True),
    ("DISCOVER", "AT", "Authorization Noncompliance", "AUTHORIZATION",
     ("AUTHORIZATION_RECORD", "CLEARING_RECORD"), ("CARD_IMPRINT_OR_PIN_RECORD",), False, True),
    ("DISCOVER", "AW", "Altered Amount", "PROCESSING_ERROR",
     ("CLEARING_RECORD", "AUTHORIZATION_RECORD"), ("MERCHANDISE_DESCRIPTION",), False, True),
)

MONITORING_PROGRAMMES = (
    ("VISA_VDMP", "VISA", "Visa Dispute Monitoring Program", "DISPUTE_COUNT_RATIO", 0.0065, 0.009, 0.018, 100, 0.0),
    ("VISA_VFMP", "VISA", "Visa Fraud Monitoring Program", "FRAUD_VOLUME_RATIO", 0.0065, 0.009, 0.018, 0, 75000.0),
    ("MASTERCARD_ECM", "MASTERCARD", "Mastercard Excessive Chargeback Merchant", "DISPUTE_COUNT_RATIO",
     0.010, 0.015, 0.030, 100, 0.0),
    ("MASTERCARD_ECP", "MASTERCARD", "Mastercard Excessive Fraud Merchant", "FRAUD_VOLUME_RATIO",
     0.0040, 0.0050, 0.0100, 0, 50000.0),
    ("AMEX_FRAUD_FULL_RECOURSE", "AMEX", "American Express Fraud Full Recourse", "FRAUD_VOLUME_RATIO",
     0.0050, 0.0100, 0.0150, 0, 25000.0),
    ("DISCOVER_FRAUD_MONITORING", "DISCOVER", "Discover Fraud Monitoring", "FRAUD_VOLUME_RATIO",
     0.0050, 0.0100, 0.0200, 0, 25000.0),
)

# Codes whose chargeback right rests on the clearing record arriving too late, with
# the number of calendar days the network allows between transaction and presentment.
LATE_PRESENTMENT_RULE = {("VISA", "12.1"): 30, ("MASTERCARD", "4834"): 30, ("AMEX", "P07"): 30,
                         ("DISCOVER", "LP"): 30}

FX_RATES = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "CAD": 0.74, "AUD": 0.66}
CURRENCY_WEIGHTS = {"USD": 70, "EUR": 10, "GBP": 8, "CAD": 7, "AUD": 5}

ISSUERS = ("First Meridian Bank", "Lakeshore Credit Union", "Cascadia National Bank", "Pinebrook Savings",
           "Atlantic Trust Bank", "Rivermark Financial", "Summit Ridge Bank", "Beacon Mutual Bank",
           "Harborview Bank", "Northgate Credit Union")
CARRIERS = ("Harborline Express", "Pinebrook Freight", "Summit Parcel", "Cascadia Post")
ITEMS = ("Trail jacket (waterproof shell)", "Merino base layer, two-pack", "Carbon trekking poles",
         "65 L expedition pack", "Insulated sleeping mat", "Four-season tent, two-person",
         "Trail running shoes", "Down hooded parka", "Navigation watch", "Camp stove and fuel kit",
         "Climbing harness set", "Thermal bottle, one litre")
DIGITAL_ITEMS = ("Annual route-planning subscription", "Guided trail video course", "Offline map pack bundle",
                 "Expedition planning e-book set", "Trail Club membership renewal")
PLANS = ("Trail Club Monthly", "Route Planner Pro", "Summit Guide Annual", "Map Pack Subscription")
ENTRY_MODES = ("ECOMMERCE", "CARD_PRESENT_CHIP", "CARD_PRESENT_CONTACTLESS", "CARD_PRESENT_SWIPE", "MOTO",
               "RECURRING")
CARD_PRODUCTS = ("CLASSIC", "SIGNATURE", "INFINITE", "WORLD", "WORLD_ELITE", "PLATINUM", "BUSINESS", "REWARDS")
COUNTRIES = ("US", "CA", "GB", "DE", "FR", "AU", "IE", "NL")

CLAIM_TEXT = {
    "FRAUD": "I did not authorise this charge and I still have my card.",
    "AUTHORIZATION": "This charge was never approved on my account.",
    "PROCESSING_ERROR": "The amount or the posting of this charge is wrong.",
    "CONSUMER_DISPUTE": "I never got what I paid for and the merchant will not help.",
}

SCENARIO_WEIGHTS = (("CLEAN_WIN", 70), ("FRIENDLY_FRAUD", 95), ("TRUE_FRAUD_EMV_SHIFT", 35),
                    ("TRUE_FRAUD_3DS_SHIFT", 45), ("ALREADY_REFUNDED", 40), ("DUPLICATE_PROCESSING", 35),
                    ("SUBSCRIPTION_CANCELLED", 45), ("NOT_RECEIVED_NO_TRACKING", 50), ("LATE_PRESENTMENT", 25),
                    ("CREDIT_NOT_PROCESSED", 35), ("PAST_DEADLINE", 25))

# Scenario -> the (network, reason_code) pairs that can carry it.
SCENARIO_CODES = {
    "CLEAN_WIN": (("VISA", "13.1"), ("VISA", "13.3"), ("VISA", "13.5"), ("VISA", "13.7"), ("VISA", "11.3"),
                  ("VISA", "12.1"), ("VISA", "12.6.1"), ("MASTERCARD", "4855"), ("MASTERCARD", "4853"),
                  ("MASTERCARD", "4808"), ("MASTERCARD", "4834"), ("AMEX", "C08"), ("AMEX", "C31"),
                  ("DISCOVER", "RG"), ("DISCOVER", "RM"), ("DISCOVER", "AT")),
    "FRIENDLY_FRAUD": (("VISA", "10.4"), ("VISA", "10.3"), ("MASTERCARD", "4837"), ("MASTERCARD", "4863"),
                       ("AMEX", "F24"), ("AMEX", "F29"), ("DISCOVER", "UA02"), ("DISCOVER", "UA01")),
    "TRUE_FRAUD_EMV_SHIFT": (("VISA", "10.1"), ("VISA", "10.2"), ("MASTERCARD", "4870"), ("MASTERCARD", "4871"),
                             ("AMEX", "F30"), ("DISCOVER", "UA05")),
    "TRUE_FRAUD_3DS_SHIFT": (("VISA", "10.4"), ("MASTERCARD", "4837"), ("MASTERCARD", "4863"), ("AMEX", "F24"),
                             ("AMEX", "F29"), ("DISCOVER", "UA02")),
    "ALREADY_REFUNDED": (("VISA", "13.1"), ("VISA", "13.3"), ("VISA", "10.4"), ("VISA", "10.5"),
                         ("VISA", "10.5"), ("VISA", "12.7"),
                         ("MASTERCARD", "4853"), ("MASTERCARD", "4855"), ("MASTERCARD", "4837"),
                         ("AMEX", "C08"), ("AMEX", "F29"), ("DISCOVER", "RG"), ("DISCOVER", "UA02")),
    "DUPLICATE_PROCESSING": (("VISA", "12.6.1"), ("VISA", "12.6.2"), ("MASTERCARD", "4834"), ("AMEX", "P08"),
                             ("DISCOVER", "DP")),
    "SUBSCRIPTION_CANCELLED": (("VISA", "13.2"), ("VISA", "13.7"), ("MASTERCARD", "4853"), ("AMEX", "C05"),
                               ("DISCOVER", "RM")),
    "NOT_RECEIVED_NO_TRACKING": (("VISA", "13.1"), ("VISA", "13.9"), ("MASTERCARD", "4855"), ("AMEX", "C08"),
                                 ("DISCOVER", "RG")),
    "LATE_PRESENTMENT": (("VISA", "12.1"), ("MASTERCARD", "4834"), ("AMEX", "P07"), ("DISCOVER", "LP")),
    "CREDIT_NOT_PROCESSED": (("VISA", "13.6"), ("MASTERCARD", "4860"), ("AMEX", "C02"), ("DISCOVER", "RN2")),
    "PAST_DEADLINE": (("VISA", "13.1"), ("VISA", "10.4"), ("VISA", "10.5"), ("VISA", "10.5"),
                      ("VISA", "11.2"), ("VISA", "12.5"),
                      ("MASTERCARD", "4837"), ("MASTERCARD", "4853"), ("MASTERCARD", "4808"), ("AMEX", "F29"),
                      ("AMEX", "C08"), ("DISCOVER", "UA02"), ("DISCOVER", "RM")),
}
# Evidence a scenario deliberately denies the merchant: the mutator is skipped.
SCENARIO_BLOCKED = {
    "NOT_RECEIVED_NO_TRACKING": frozenset({"PROOF_OF_DELIVERY", "SIGNED_DELIVERY_RECEIPT",
                                           "DIGITAL_GOODS_ACCESS_LOG", "SERVICE_PROVIDED_PROOF"}),
    "CREDIT_NOT_PROCESSED": frozenset({"REFUND_PROOF"}),
    "DUPLICATE_PROCESSING": frozenset({"DUPLICATE_CHECK_RECORD"}),
    "SUBSCRIPTION_CANCELLED": frozenset({"CANCELLATION_RECORD"}),
}
WIN_SCENARIOS = frozenset({"CLEAN_WIN", "FRIENDLY_FRAUD"})
STAGE_POOLS = {
    "CLEAN_WIN": (("INQUIRY", 15), ("FIRST_CHARGEBACK", 62), ("REPRESENTMENT", 23)),
    "FRIENDLY_FRAUD": (("INQUIRY", 14), ("FIRST_CHARGEBACK", 64), ("REPRESENTMENT", 22)),
    "TRUE_FRAUD_EMV_SHIFT": (("INQUIRY", 22), ("FIRST_CHARGEBACK", 78)),
    "TRUE_FRAUD_3DS_SHIFT": (("INQUIRY", 22), ("FIRST_CHARGEBACK", 78)),
}
DEFAULT_STAGE_POOL = (("INQUIRY", 24), ("FIRST_CHARGEBACK", 54), ("REPRESENTMENT", 13), ("PRE_ARBITRATION", 6),
                      ("ARBITRATION", 3))


def weighted(rng: random.Random, pool: Any) -> Any:
    items = [p[0] for p in pool]
    weights = [p[1] for p in pool]
    return rng.choices(items, weights=weights, k=1)[0]


def verifies(key: str, rec: dict[str, Any]) -> bool:
    """Can the merchant's own records actually back this evidence item?"""
    t, o = rec["transaction"], rec["order"]
    tds = t["three_ds"]
    if key == "PROOF_OF_DELIVERY":
        return bool(o["tracking_number"]) and o["delivery_confirmed"]
    if key == "SIGNED_DELIVERY_RECEIPT":
        return bool(o["tracking_number"]) and o["delivery_confirmed"] and o["signature_captured"]
    if key == "AVS_CVV_MATCH_RECORD":
        return t["avs_result"] in ("Y", "A") and t["cvv_result"] == "M"
    if key == "THREE_DS_AUTHENTICATION_LOG":
        return bool(tds["attempted"]) and tds["authentication_status"] in ("Y", "A")
    if key == "IP_DEVICE_MATCH_EVIDENCE":
        return t["ip_address_country"] == t["billing_country"] and bool(t["device_fingerprint"])
    if key == "CARDHOLDER_IDENTIFICATION":
        return bool(t["customer_id"]) and t["avs_result"] in ("Y", "A", "Z", "P")
    if key == "PRIOR_UNDISPUTED_TRANSACTIONS":
        return o["prior_successful_transactions_same_card"] >= 2
    if key == "DIGITAL_GOODS_ACCESS_LOG":
        return bool(o["digital_goods"]) and o["access_log_events"] > 0
    if key == "TERMS_AND_CONDITIONS_ACCEPTANCE":
        return bool(o["terms_accepted"])
    if key == "CANCELLATION_POLICY_DISCLOSURE":
        return bool(o["cancellation_policy_shown"])
    if key == "CANCELLATION_RECORD":
        sub = o["subscription"]
        return sub is None or not sub["billed_after_cancellation"]
    if key == "REFUND_PROOF":
        return bool(o["refund_history"])
    if key == "DUPLICATE_CHECK_RECORD":
        return not rec["duplicate_clearing"]["is_duplicate"]
    if key == "EMV_TERMINAL_CERTIFICATION":
        return bool(t["terminal_emv_capable"])
    if key == "AUTHORIZATION_RECORD":
        return bool(t["auth_code"]) and t["auth_response"] == "APPROVED"
    if key == "CARD_IMPRINT_OR_PIN_RECORD":
        return t["entry_mode"].startswith("CARD_PRESENT") and (t["emv_chip_read"] or t["pin_verified"])
    if key == "DESCRIPTOR_EVIDENCE":
        return t["descriptor_used"] == MERCHANT_DESCRIPTOR
    if key == "SERVICE_PROVIDED_PROOF":
        return bool(o["digital_goods"]) or bool(o["delivery_confirmed"]) or o["subscription"] is not None
    return key in TRUSTED_EVIDENCE


def apply_evidence_mutator(key: str, rec: dict[str, Any], rng: random.Random, net: str, auth_eci: dict[str, Any],
                           anchor: date) -> None:
    """Make the record able to support ``key`` (used so win scenarios really hold their evidence)."""
    t, o = rec["transaction"], rec["order"]
    if key in ("PROOF_OF_DELIVERY", "SIGNED_DELIVERY_RECEIPT"):
        o["digital_goods"] = False
        o["item_description"] = rng.choice(ITEMS)
        o["carrier"] = rng.choice(CARRIERS)
        o["tracking_number"] = f"{o['carrier'][:3].upper()}{rng.randrange(10 ** 9, 10 ** 10)}"
        o["delivery_confirmed"] = True
        o["delivery_date"] = (date.fromisoformat(o["order_date"]) + timedelta(days=rng.randint(2, 7))).isoformat()
        o["delivery_address_matches_billing"] = True
        o["access_log_events"] = 0
        o["last_access_at"] = None
        if key == "SIGNED_DELIVERY_RECEIPT":
            o["signature_captured"] = True
    elif key == "AVS_CVV_MATCH_RECORD":
        t["avs_result"] = "Y"
        t["cvv_result"] = "M"
    elif key == "THREE_DS_AUTHENTICATION_LOG":
        t["three_ds"] = {"attempted": True, "authentication_status": "Y", "eci": auth_eci[net][0],
                         "version": "2.2.0", "acs_transaction_id": f"acs_{uuid.UUID(int=rng.getrandbits(128)).hex[:16]}"}
    elif key == "IP_DEVICE_MATCH_EVIDENCE":
        t["ip_address_country"] = t["billing_country"]
        t["device_fingerprint"] = f"dfp_{uuid.UUID(int=rng.getrandbits(128)).hex[:20]}"
    elif key == "CARDHOLDER_IDENTIFICATION":
        if t["avs_result"] not in ("Y", "A", "Z", "P"):
            t["avs_result"] = "Y"
    elif key == "PRIOR_UNDISPUTED_TRANSACTIONS":
        o["prior_successful_transactions_same_card"] = max(o["prior_successful_transactions_same_card"],
                                                           rng.randint(3, 11))
    elif key == "DIGITAL_GOODS_ACCESS_LOG":
        if not o["tracking_number"]:
            o["digital_goods"] = True
            o["item_description"] = rng.choice(DIGITAL_ITEMS)
            o["access_log_events"] = rng.randint(3, 60)
            o["last_access_at"] = iso_utc(datetime.combine(
                min(anchor, date.fromisoformat(o["order_date"]) + timedelta(days=rng.randint(1, 20))),
                time(hour=rng.randint(7, 22), minute=rng.randint(0, 59)), tzinfo=timezone.utc))
    elif key == "TERMS_AND_CONDITIONS_ACCEPTANCE":
        o["terms_accepted"] = True
        o["terms_accepted_at"] = iso_utc(datetime.combine(date.fromisoformat(o["order_date"]),
                                                          time(hour=rng.randint(6, 23), minute=rng.randint(0, 59)),
                                                          tzinfo=timezone.utc))
        o["terms_version"] = f"v{rng.randint(3, 6)}.{rng.randint(0, 9)}"
    elif key == "CANCELLATION_POLICY_DISCLOSURE":
        o["cancellation_policy_shown"] = True
    elif key == "CANCELLATION_RECORD":
        if o["subscription"] is not None:
            o["subscription"]["billed_after_cancellation"] = False
            o["subscription"]["cancellation_requested_at"] = None
            o["subscription"]["cancelled_at"] = None
    elif key == "REFUND_PROOF":
        if not o["refund_history"]:
            amount = dec(float(rec["dispute_amount"]) * rng.choice([0.35, 0.5, 1.0]))
            o["refund_history"] = [{"refund_id": f"RFD-{rng.randrange(10 ** 7, 10 ** 8)}",
                                    "amount": str(amount), "currency": rec["currency"],
                                    "refunded_on": (date.fromisoformat(rec["received_date"])
                                                    - timedelta(days=rng.randint(3, 20))).isoformat(),
                                    "method": "ORIGINAL_CARD",
                                    "acquirer_reference_number": str(rng.randrange(10 ** 22, 10 ** 23))}]
    elif key == "DUPLICATE_CHECK_RECORD":
        rec["duplicate_clearing"] = {"is_duplicate": False, "duplicate_transaction_id": None,
                                     "duplicate_cleared_on": None}
    elif key == "EMV_TERMINAL_CERTIFICATION":
        t["terminal_emv_capable"] = True
        t["terminal_id"] = t["terminal_id"] or f"TRM-{rng.randrange(1000, 9999)}"
    elif key == "AUTHORIZATION_RECORD":
        t["auth_code"] = t["auth_code"] or f"{rng.randrange(0, 16 ** 6):06X}"
        t["auth_response"] = "APPROVED"
    elif key == "CARD_IMPRINT_OR_PIN_RECORD":
        if not t["entry_mode"].startswith("CARD_PRESENT"):
            t["entry_mode"] = "CARD_PRESENT_CHIP"
            t["three_ds"] = {"attempted": False, "authentication_status": None, "eci": None, "version": None,
                             "acs_transaction_id": None}
        if t["entry_mode"] == "CARD_PRESENT_SWIPE":
            t["pin_verified"] = True
        else:
            t["emv_chip_read"] = True
            t["terminal_emv_capable"] = True
            t["pin_verified"] = rng.random() < 0.6
        t["terminal_id"] = t["terminal_id"] or f"TRM-{rng.randrange(1000, 9999)}"
        o["digital_goods"] = False
        o["access_log_events"] = 0
        o["last_access_at"] = None
    elif key == "DESCRIPTOR_EVIDENCE":
        t["descriptor_used"] = MERCHANT_DESCRIPTOR
    elif key == "SERVICE_PROVIDED_PROOF":
        if not (o["digital_goods"] or o["delivery_confirmed"] or o["subscription"]):
            o["digital_goods"] = True
            o["access_log_events"] = max(1, o["access_log_events"])


def build_dispute(index: int, scenario: str, rng: random.Random, anchor: date, codes: dict[tuple[str, str], Any],
                  nets: dict[str, Any], auth_eci: dict[str, Any], att_eci: dict[str, Any]) -> dict[str, Any]:
    """Build one dispute record for the given seeded scenario."""
    pool = SCENARIO_CODES[scenario]
    pairs = [p for p in pool]
    network, code = rng.choices(pairs, weights=[NETWORK_WEIGHTS[p[0]] for p in pairs], k=1)[0]
    meta = codes[(network, code)]
    category = meta["category"]
    stage = weighted(rng, STAGE_POOLS.get(scenario, DEFAULT_STAGE_POOL))
    window = int(meta["response_window_days"]) if stage in ("INQUIRY", "FIRST_CHARGEBACK") \
        else int(nets[network]["response_windows_days"][stage])
    if scenario == "PAST_DEADLINE":
        age = window + rng.randint(3, 45)
    else:
        age = rng.randint(0, max(1, window - 1))
    received = anchor - timedelta(days=age)
    currency = weighted(rng, tuple(CURRENCY_WEIGHTS.items()))
    rate = FX_RATES[currency]
    floor_usd, mu = (60.0, 4.3) if scenario in WIN_SCENARIOS else (25.0, 4.3)
    if scenario in WIN_SCENARIOS and stage == "REPRESENTMENT":
        # A pre-arbitration filing only pays for itself on disputes of this order of magnitude.
        floor_usd, mu = 380.0, 5.0
    amount_usd = min(6400.0, floor_usd + math.exp(rng.gauss(mu, 0.9)))
    amount = dec(amount_usd / rate)
    txn_offset = rng.randint(42, 95) if scenario == "LATE_PRESENTMENT" else rng.randint(6, 80)
    txn_date = received - timedelta(days=txn_offset)
    settle_lag = rng.randint(0, 2)
    order_date = txn_date
    is_ecom = rng.random() < 0.78
    entry = "ECOMMERCE" if is_ecom else rng.choice(("CARD_PRESENT_CHIP", "CARD_PRESENT_CONTACTLESS",
                                                    "CARD_PRESENT_SWIPE"))
    if scenario == "SUBSCRIPTION_CANCELLED":
        entry = "RECURRING"
    emv_capable = entry.startswith("CARD_PRESENT") and rng.random() < 0.9
    digital = (not entry.startswith("CARD_PRESENT")) and rng.random() < 0.34
    rec: dict[str, Any] = {
        "dispute_id": f"DSP-{index + 1:05d}",
        "case_number": f"CB-{received.year}-{rng.randrange(100000, 999999)}",
        "acquirer_reference_number": str(rng.randrange(10 ** 22, 10 ** 23)),
        "network": network,
        "reason_code": code,
        "reason_category": category,
        "dispute_stage": stage,
        "dispute_amount": str(amount),
        "currency": currency,
        "received_date": received.isoformat(),
        "network_deadline": (received + timedelta(days=window)).isoformat(),
        "issuer_name": rng.choice(ISSUERS),
        "issuer_bin": str(rng.randrange(400000, 699999)),
        "cardholder_claim": CLAIM_TEXT[category],
        "prior_dispute_responses": 0 if stage in ("INQUIRY", "FIRST_CHARGEBACK") else
        (1 if stage == "REPRESENTMENT" else rng.randint(1, 2)),
        "transaction": {
            "transaction_id": f"TXN-{uuid.UUID(int=rng.getrandbits(128)).hex[:12].upper()}",
            "auth_code": f"{rng.randrange(0, 16 ** 6):06X}",
            "auth_response": "APPROVED",
            "transaction_date": txn_date.isoformat(),
            "settlement_date": (txn_date + timedelta(days=settle_lag)).isoformat(),
            "amount": str(amount),
            "currency": currency,
            "entry_mode": entry,
            "emv_chip_read": entry in ("CARD_PRESENT_CHIP", "CARD_PRESENT_CONTACTLESS") and emv_capable,
            "terminal_emv_capable": emv_capable,
            "terminal_id": f"TRM-{rng.randrange(1000, 9999)}" if entry.startswith("CARD_PRESENT") else None,
            "pin_verified": entry == "CARD_PRESENT_CHIP" and rng.random() < 0.45,
            "avs_result": rng.choices(("Y", "A", "Z", "N", "U"), weights=[58, 12, 9, 11, 10], k=1)[0],
            "cvv_result": rng.choices(("M", "N", "P", "U"), weights=[66, 12, 10, 12], k=1)[0],
            "three_ds": {"attempted": False, "authentication_status": None, "eci": None, "version": None,
                         "acs_transaction_id": None},
            "card_token": f"tok_{uuid.UUID(int=rng.getrandbits(128)).hex[:24]}",
            "card_bin": str(rng.randrange(400000, 699999)),
            "card_last4": f"{rng.randrange(0, 10000):04d}",
            "card_product": rng.choice(CARD_PRODUCTS),
            "recurring": entry == "RECURRING",
            "descriptor_used": MERCHANT_DESCRIPTOR if rng.random() < 0.88 else "SQ *TRAILGEAR ONLINE",
            "ip_address_country": "US",
            "billing_country": rng.choices(COUNTRIES, weights=[70, 7, 7, 4, 4, 4, 2, 2], k=1)[0],
            "device_fingerprint": f"dfp_{uuid.UUID(int=rng.getrandbits(128)).hex[:20]}" if is_ecom else None,
            "customer_id": f"CUST-{rng.randrange(100000, 999999)}",
        },
        "order": {
            "order_id": f"ORD-{order_date.year}-{rng.randrange(10000, 99999)}",
            "order_date": order_date.isoformat(),
            "item_count": rng.randint(1, 4),
            "item_description": rng.choice(DIGITAL_ITEMS if digital else ITEMS),
            "digital_goods": digital,
            "ship_to_country": "US",
            "delivery_address_matches_billing": rng.random() < 0.86,
            "carrier": None,
            "tracking_number": None,
            "delivery_confirmed": False,
            "delivery_date": None,
            "signature_captured": False,
            "access_log_events": rng.randint(1, 40) if digital else 0,
            "last_access_at": None,
            "terms_accepted": rng.random() < 0.72,
            "terms_accepted_at": None,
            "terms_version": None,
            "cancellation_policy_shown": rng.random() < 0.66,
            "credit_promised_at": None,
            "prior_successful_transactions_same_card": rng.choices([0, 1, 2, 3, 5, 9],
                                                                   weights=[28, 18, 16, 14, 14, 10], k=1)[0],
            "prior_dispute_count_same_card": rng.choices([0, 1, 2, 4], weights=[72, 17, 8, 3], k=1)[0],
            "refund_history": [],
            "subscription": None,
        },
        "duplicate_clearing": {"is_duplicate": False, "duplicate_transaction_id": None, "duplicate_cleared_on": None},
        "evidence_held": [],
        "response_status": "PENDING",
        "synthetic_scenario": scenario,
    }
    t, o = rec["transaction"], rec["order"]
    if not digital and rng.random() < 0.62:
        o["carrier"] = rng.choice(CARRIERS)
        o["tracking_number"] = f"{o['carrier'][:3].upper()}{rng.randrange(10 ** 9, 10 ** 10)}"
        o["delivery_confirmed"] = rng.random() < 0.8
        if o["delivery_confirmed"]:
            o["delivery_date"] = (order_date + timedelta(days=rng.randint(2, 9))).isoformat()
            o["signature_captured"] = rng.random() < 0.4
    if digital and o["access_log_events"] > 0:
        o["last_access_at"] = iso_utc(datetime.combine(
            min(anchor, order_date + timedelta(days=rng.randint(1, 25))),
            time(hour=rng.randint(6, 23), minute=rng.randint(0, 59)), tzinfo=timezone.utc))
    if o["terms_accepted"]:
        o["terms_accepted_at"] = iso_utc(datetime.combine(order_date, time(hour=rng.randint(6, 23),
                                                                           minute=rng.randint(0, 59)),
                                                          tzinfo=timezone.utc))
        o["terms_version"] = f"v{rng.randint(3, 6)}.{rng.randint(0, 9)}"
    if entry == "RECURRING" or rng.random() < 0.12:
        t["recurring"] = True
        o["subscription"] = {"plan": rng.choice(PLANS), "active": True,
                             "billing_interval_days": rng.choice([30, 90, 365]),
                             "started_on": (order_date - timedelta(days=rng.randint(60, 700))).isoformat(),
                             "cancellation_requested_at": None, "cancelled_at": None,
                             "billed_after_cancellation": False}

    # ---- required-evidence mutators (skipping what the scenario denies) ---- #
    blocked = SCENARIO_BLOCKED.get(scenario, frozenset())
    required = list(meta["required_evidence"])
    for key in required:
        if key in blocked:
            continue
        apply_evidence_mutator(key, rec, rng, network, auth_eci, anchor)
    if scenario in WIN_SCENARIOS:
        for key in meta["supporting_evidence"]:
            if key in blocked or rng.random() < 0.3:
                continue
            apply_evidence_mutator(key, rec, rng, network, auth_eci, anchor)

    # ---- scenario-specific facts (always win over the mutators) ------------ #
    if scenario == "FRIENDLY_FRAUD":
        o["prior_successful_transactions_same_card"] = max(2, o["prior_successful_transactions_same_card"], 3)
        o["prior_dispute_count_same_card"] = rng.choices([0, 1, 2, 3], weights=[30, 34, 24, 12], k=1)[0]
        t["avs_result"] = rng.choices(("Y", "A"), weights=[85, 15], k=1)[0]
        t["cvv_result"] = "M"
        t["ip_address_country"] = t["billing_country"]
        t["three_ds"] = {"attempted": False, "authentication_status": None, "eci": None, "version": None,
                         "acs_transaction_id": None}
        if o["digital_goods"]:
            o["access_log_events"] = max(4, o["access_log_events"])
        t["descriptor_used"] = MERCHANT_DESCRIPTOR
    elif scenario == "TRUE_FRAUD_EMV_SHIFT":
        t["entry_mode"] = "CARD_PRESENT_CHIP"
        t["recurring"] = False
        t["three_ds"] = {"attempted": False, "authentication_status": None, "eci": None, "version": None,
                         "acs_transaction_id": None}
        t["terminal_id"] = t["terminal_id"] or f"TRM-{rng.randrange(1000, 9999)}"
        if rng.random() < 0.12:
            # Magnetic-stripe fallback on a terminal that was never EMV-certified: the
            # liability shift lands on the merchant instead of the issuer.
            t["entry_mode"] = "CARD_PRESENT_SWIPE"
            t["emv_chip_read"] = False
            t["terminal_emv_capable"] = False
            t["pin_verified"] = False
        else:
            t["emv_chip_read"] = True
            t["terminal_emv_capable"] = True
    elif scenario == "TRUE_FRAUD_3DS_SHIFT":
        t["entry_mode"] = "ECOMMERCE"
        t["emv_chip_read"] = False
        t["terminal_emv_capable"] = False
        t["terminal_id"] = None
        attempted_only = bool(att_eci[network]) and rng.random() < 0.18
        t["three_ds"] = {
            "attempted": True,
            "authentication_status": "A" if attempted_only else "Y",
            "eci": att_eci[network][0] if attempted_only else auth_eci[network][0],
            "version": rng.choice(("2.1.0", "2.2.0", "2.3.1")),
            "acs_transaction_id": f"acs_{uuid.UUID(int=rng.getrandbits(128)).hex[:16]}",
        }
    elif scenario == "ALREADY_REFUNDED":
        refund_on = received - timedelta(days=rng.randint(2, 18))
        o["refund_history"] = [{"refund_id": f"RFD-{rng.randrange(10 ** 7, 10 ** 8)}",
                                "amount": str(amount), "currency": currency, "refunded_on": refund_on.isoformat(),
                                "method": "ORIGINAL_CARD",
                                "acquirer_reference_number": str(rng.randrange(10 ** 22, 10 ** 23))}]
    elif scenario == "DUPLICATE_PROCESSING":
        rec["duplicate_clearing"] = {"is_duplicate": True,
                                     "duplicate_transaction_id": f"TXN-{uuid.UUID(int=rng.getrandbits(128)).hex[:12].upper()}",
                                     "duplicate_cleared_on": (txn_date + timedelta(days=rng.randint(0, 2))).isoformat()}
    elif scenario == "SUBSCRIPTION_CANCELLED":
        cancel_req = txn_date - timedelta(days=rng.randint(2, 40))
        t["recurring"] = True
        o["subscription"] = {"plan": rng.choice(PLANS), "active": False,
                             "billing_interval_days": rng.choice([30, 90, 365]),
                             "started_on": (cancel_req - timedelta(days=rng.randint(90, 900))).isoformat(),
                             "cancellation_requested_at": iso_utc(datetime.combine(cancel_req, time(12, 0),
                                                                                   tzinfo=timezone.utc)),
                             "cancelled_at": None, "billed_after_cancellation": True}
    elif scenario == "NOT_RECEIVED_NO_TRACKING":
        o["digital_goods"] = False
        o["item_description"] = rng.choice(ITEMS)
        o["carrier"] = rng.choice(CARRIERS) if rng.random() < 0.3 else None
        o["tracking_number"] = None
        o["delivery_confirmed"] = False
        o["delivery_date"] = None
        o["signature_captured"] = False
        o["access_log_events"] = 0
        o["last_access_at"] = None
    elif scenario == "LATE_PRESENTMENT":
        lag = rng.randint(33, max(34, txn_offset - 2))
        t["settlement_date"] = (txn_date + timedelta(days=lag)).isoformat()
    elif scenario == "CREDIT_NOT_PROCESSED":
        o["refund_history"] = []
        o["credit_promised_at"] = iso_utc(datetime.combine(received - timedelta(days=rng.randint(5, 40)),
                                                           time(15, 30), tzinfo=timezone.utc))
        o["cancellation_policy_shown"] = True

    # ---- evidence the merchant actually holds ------------------------------ #
    held = [k for k in required if verifies(k, rec)]
    for key in meta["supporting_evidence"]:
        if verifies(key, rec) and rng.random() < (0.8 if scenario in WIN_SCENARIOS else 0.45):
            held.append(key)
    if scenario not in WIN_SCENARIOS:
        droppable = [k for k in held if k in TRUSTED_EVIDENCE and k != "REBUTTAL_LETTER"]
        if droppable and rng.random() < 0.18:
            held.remove(rng.choice(droppable))
        unbacked = [k for k in required if not verifies(k, rec)]
        if unbacked and rng.random() < 0.3:
            # The case file claims an exhibit the transaction record cannot support.
            held.append(rng.choice(unbacked))
    rec["evidence_held"] = sorted(dict.fromkeys(held))
    # The acquirer sometimes states a date earlier than the network maximum.
    if rng.random() < 0.2 and scenario != "PAST_DEADLINE":
        rec["network_deadline"] = (received + timedelta(days=max(2, window - rng.randint(2, 7)))).isoformat()
    return rec


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    today = anchor.date()
    networks = []
    for name, reference, windows, fees, auth_eci, att_eci in NETWORKS:
        cb, rep, pre, arb, refund = fees
        networks.append({
            "network": name, "rules_reference": reference, "response_windows_days": dict(windows),
            "fees": {"chargeback_fee_usd": str(dec(cb)), "representment_fee_usd": str(dec(rep)),
                     "pre_arbitration_fee_usd": str(dec(pre)), "arbitration_fee_usd": str(dec(arb)),
                     "refund_processing_fee_usd": str(dec(refund))},
            "authenticated_eci": list(auth_eci), "attempted_eci": list(att_eci),
        })
    nets = {n["network"]: n for n in networks}
    auth_eci = {n["network"]: n["authenticated_eci"] for n in networks}
    att_eci = {n["network"]: n["attempted_eci"] for n in networks}
    reason_codes = []
    for network, code, title, category, extra, supporting, shift, permitted in REASON_CODES:
        reason_codes.append({
            "network": network, "reason_code": code, "title": title, "category": category,
            "response_window_days": nets[network]["response_windows_days"]["FIRST_CHARGEBACK"],
            "representment_permitted": permitted, "liability_shift_applies": shift,
            "liability_shift_mechanism": (("EMV_CHIP" if "EMV_TERMINAL_CERTIFICATION" in extra else "THREE_DS")
                                          if shift else None),
            "late_presentment_rule_days": LATE_PRESENTMENT_RULE.get((network, code)),
            "required_evidence": list(BASE_EVIDENCE) + [k for k in extra if k not in BASE_EVIDENCE],
            "supporting_evidence": [k for k in supporting if k not in BASE_EVIDENCE and k not in extra],
            "rules_reference": nets[network]["rules_reference"],
        })
    codes = {(c["network"], c["reason_code"]): c for c in reason_codes}

    total_weight = sum(w for _, w in SCENARIO_WEIGHTS)
    plan: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        plan += [name] * max(1, round(count * weight / total_weight))
    while len(plan) > count:
        plan.pop()
    while len(plan) < count:
        plan.append("FRIENDLY_FRAUD")
    rng.shuffle(plan)

    disputes = [build_dispute(i, scenario, rng, today, codes, nets, auth_eci, att_eci)
                for i, scenario in enumerate(plan)]

    monthly_count = 62_000
    mix = {"VISA": 0.53, "MASTERCARD": 0.29, "AMEX": 0.11, "DISCOVER": 0.07}
    avg_ticket = 118.0
    network_mix = []
    for name in ("VISA", "MASTERCARD", "AMEX", "DISCOVER"):
        n_txn = int(round(monthly_count * mix[name]))
        network_mix.append({"network": name, "monthly_transaction_count": n_txn,
                            "monthly_sales_volume_usd": str(dec(n_txn * avg_ticket))})
    merchant_profile = {
        "merchant_id": "MID-7781042",
        "legal_name": "Northwind Outfitters LLC",
        "dba_name": "Northwind Outfitters Trail Gear",
        "statement_descriptor": MERCHANT_DESCRIPTOR,
        "descriptor_phone": "+1-555-0142",
        "descriptor_url": "trailgear.northwind-outfitters.example",
        "mcc": "5941",
        "mcc_description": "Sporting Goods Stores",
        "acquirer_name": "Harbor Merchant Services",
        "acquirer_id": "ACQ-4471",
        "acquirer_bin": "412345",
        "settlement_currency": "USD",
        "monitoring_window_days": 30,
        "monthly_transaction_count": monthly_count,
        "monthly_sales_volume_usd": str(dec(monthly_count * avg_ticket)),
        "card_present_share": 0.22,
        "ecommerce_share": 0.78,
        "three_ds_coverage": 0.41,
        "estate_emv_certified_share": 0.9,
        "network_mix": network_mix,
        "prior_month_reported_ratios": [
            {"network": "VISA", "dispute_count_ratio": 0.0074, "fraud_volume_ratio": 0.0031},
            {"network": "MASTERCARD", "dispute_count_ratio": 0.0081, "fraud_volume_ratio": 0.0043},
            {"network": "AMEX", "dispute_count_ratio": 0.0062, "fraud_volume_ratio": 0.0027},
            {"network": "DISCOVER", "dispute_count_ratio": 0.0058, "fraud_volume_ratio": 0.0022},
        ],
    }
    programmes = [{"programme": p[0], "network": p[1], "name": p[2], "metric": p[3],
                   "early_warning_ratio": p[4], "standard_ratio": p[5], "excessive_ratio": p[6],
                   "min_dispute_count": p[7], "min_fraud_volume_usd": str(dec(p[8])),
                   "reference": "Illustrative threshold; refresh from the current network rule book."}
                  for p in MONITORING_PROGRAMMES]
    return {"merchant_profile": merchant_profile, "networks": networks, "reason_codes": reason_codes,
            "monitoring_programmes": programmes,
            "fx_rates_to_usd": {k: str(dec(v, "0.0001")) for k, v in FX_RATES.items()},
            "disputes": disputes}


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, non-negative amounts, date ordering."""
    codes = {(c["network"], c["reason_code"]) for c in body["reason_codes"]}
    nets = {n["network"] for n in body["networks"]}
    fx = set(body["fx_rates_to_usd"])
    vocabulary = set(EVIDENCE_KEYS)
    labels = {name for name, _ in SCENARIO_WEIGHTS}
    seen: set[str] = set()
    for d in body["disputes"]:
        did = d["dispute_id"]
        if did in seen:
            raise AssertionError(f"duplicate dispute {did}")
        seen.add(did)
        if d["network"] not in nets:
            raise AssertionError(f"{did}: unknown network {d['network']}")
        if (d["network"], d["reason_code"]) not in codes:
            raise AssertionError(f"{did}: unknown reason code {d['network']}/{d['reason_code']}")
        if d["currency"] not in fx:
            raise AssertionError(f"{did}: no FX rate for {d['currency']}")
        if d["synthetic_scenario"] not in labels:
            raise AssertionError(f"{did}: unknown scenario {d['synthetic_scenario']}")
        if Decimal(d["dispute_amount"]) <= 0:
            raise AssertionError(f"{did}: non-positive dispute amount")
        if set(d["evidence_held"]) - vocabulary:
            raise AssertionError(f"{did}: evidence outside the vocabulary")
        received = date.fromisoformat(d["received_date"])
        txn = date.fromisoformat(d["transaction"]["transaction_date"])
        settle = date.fromisoformat(d["transaction"]["settlement_date"])
        if txn > received or settle < txn:
            raise AssertionError(f"{did}: transaction, settlement and received dates are out of order")
        if date.fromisoformat(d["network_deadline"]) <= received:
            raise AssertionError(f"{did}: network deadline is not after the received date")
        for refund in d["order"]["refund_history"]:
            if Decimal(refund["amount"]) <= 0:
                raise AssertionError(f"{did}: non-positive refund")
        if d["transaction"]["three_ds"]["attempted"] and not d["transaction"]["three_ds"]["eci"]:
            raise AssertionError(f"{did}: 3-D Secure attempted without an ECI")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "disputes_ledger", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["disputes"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "as_of_date": anchor.date().isoformat(), "settlement_currency": "USD",
                         "notes": "Synthetic merchant, issuers, cardholders and card tokens; no real card data. "
                                  "Monetary values are JSON strings. Response windows, fees and monitoring "
                                  "thresholds are illustrative and must be refreshed from the current Visa, "
                                  "Mastercard, American Express and Discover rule books."}, **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    scenarios: dict[str, int] = {}
    stages: dict[str, int] = {}
    networks: dict[str, int] = {}
    exposure = Decimal("0")
    fx = {k: Decimal(v) for k, v in payload["fx_rates_to_usd"].items()}
    for d in payload["disputes"]:
        scenarios[d["synthetic_scenario"]] = scenarios.get(d["synthetic_scenario"], 0) + 1
        stages[d["dispute_stage"]] = stages.get(d["dispute_stage"], 0) + 1
        networks[d["network"]] = networks.get(d["network"], 0) + 1
        exposure += Decimal(d["dispute_amount"]) * fx[d["currency"]]
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"stages: {dict(sorted(stages.items()))} networks: {dict(sorted(networks.items()))}",
            f"reason codes: {len(payload['reason_codes'])}  exposure: USD {dec(exposure)}"]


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
