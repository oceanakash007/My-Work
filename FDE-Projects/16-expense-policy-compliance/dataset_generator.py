#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``expense_reports.json`` for the Employee Expense Policy Compliance
service.

Sections
--------
* ``policy``: receipt threshold, submission window, mileage rate, client-meal
  cap per attendee, cabin-class rules, blocked merchant category codes (MCC)
  and a city table with nightly lodging caps and M&IE (meals and incidental
  expenses) per-diem rates modelled on GSA-style tiers.
* ``fx_rates``: currency to USD conversion rates.
* ``employees``: 120 fictional employees with grade, department, cost centre,
  manager and home city.
* ``reports``: 500 expense reports (trip and local), each with 1 to 20 lines
  carrying the merchant, MCC, amount, currency, receipt flag, attendees,
  nights, flight cabin, flight duration, booking lead time and miles.

About 35 % of reports have one or two seeded policy violations recorded in
``synthetic_violations`` (ground truth for testing the rule engine):
OVER_LODGING_CAP, MIE_EXCEEDED, MISSING_RECEIPT, BLOCKED_MCC, DUPLICATE,
SHARED_MEAL_DUPLICATE, SPLIT_TRANSACTION, LATE_SUBMISSION,
WEEKEND_NON_TRAVEL, CABIN_CLASS, LATE_BOOKING, MILEAGE_RATE_EXCEEDED,
OUTSIDE_TRIP_DATES, SELF_APPROVAL, THRESHOLD_HUGGING, FUTURE_DATED and
CLIENT_MEAL_PER_PERSON.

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
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

DATASET_FILENAME = "expense_reports.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 16_2026
SCHEMA_VERSION = "1.0.0"

RECEIPT_THRESHOLD = 75.0
MILEAGE_RATE = 0.70
CLIENT_MEAL_CAP_PER_ATTENDEE = 120.0
SUBMISSION_WINDOW_DAYS = 60

# city, country, currency, domestic, nightly lodging cap (USD), M&IE per day (USD)
CITIES = [
    ("New York, NY", "US", "USD", True, 300, 92), ("San Francisco, CA", "US", "USD", True, 290, 92),
    ("Boston, MA", "US", "USD", True, 280, 92), ("Washington, DC", "US", "USD", True, 258, 92),
    ("Chicago, IL", "US", "USD", True, 230, 86), ("Seattle, WA", "US", "USD", True, 240, 92),
    ("Austin, TX", "US", "USD", True, 190, 80), ("Denver, CO", "US", "USD", True, 200, 86),
    ("Atlanta, GA", "US", "USD", True, 180, 80), ("Dallas, TX", "US", "USD", True, 170, 80),
    ("Phoenix, AZ", "US", "USD", True, 160, 74), ("Columbus, OH", "US", "USD", True, 140, 68),
    ("Omaha, NE", "US", "USD", True, 120, 68), ("London, UK", "GB", "GBP", False, 320, 110),
    ("Paris, France", "FR", "EUR", False, 300, 105), ("Toronto, Canada", "CA", "CAD", False, 220, 90),
    ("Tokyo, Japan", "JP", "JPY", False, 260, 100), ("Bengaluru, India", "IN", "INR", False, 150, 60),
]
FX = {"USD": 1.0, "GBP": 1.27, "EUR": 1.08, "CAD": 0.73, "JPY": 0.0067, "INR": 0.012}
HOME_CITIES = ["New York, NY", "Chicago, IL", "Austin, TX", "Seattle, WA", "Atlanta, GA", "Denver, CO"]
DEPARTMENTS = ["Sales", "Engineering", "Marketing", "Finance", "Operations", "Customer Success", "Legal", "People"]
GRADES = ["IC1", "IC2", "IC3", "IC4", "IC5", "M1", "M2", "M3", "D1", "VP"]
FIRST = ["Avery", "Jordan", "Priya", "Mateo", "Hannah", "Wei", "Fatima", "Lucas", "Sofia", "Kwame", "Elena", "Noah",
         "Aisha", "Daniel", "Mei", "Omar", "Grace", "Ravi", "Chloe", "Diego", "Nora", "Samuel", "Leila", "Ethan"]
LAST = ["Nguyen", "Patel", "Garcia", "Okafor", "Schmidt", "Kim", "Rossi", "Haddad", "Johnson", "Silva", "Tanaka",
        "Mensah", "Novak", "Cohen", "Martinez", "Andersson", "Chen", "Dubois", "Kowalski", "Reyes"]

AIRLINES = ["Delta Air Lines", "United Airlines", "American Airlines", "Alaska Airlines", "JetBlue Airways",
            "British Airways", "Air Canada", "Japan Airlines", "Air France"]
HOTELS = ["Marriott Downtown", "Hilton Garden Inn", "Hyatt Regency", "Holiday Inn Express", "Courtyard by Marriott",
          "The Westin", "Hampton Inn & Suites", "Sheraton Grand"]
RESTAURANTS = [("Blue Plate Diner", "5812"), ("Sakura Sushi", "5812"), ("Trattoria Roma", "5812"),
               ("Green Leaf Cafe", "5812"), ("Smokehouse BBQ", "5812"), ("Le Petit Bistro", "5812"),
               ("Taco Fiesta", "5812"), ("Harbor Grill", "5812"), ("Panera Bread", "5814"), ("Starbucks", "5814"),
               ("Pret A Manger", "5814"), ("Noodle House", "5812")]
CLIENT_RESTAURANTS = [("Capital Steakhouse", "5812"), ("Ocean Prime Seafood", "5812"), ("Bellini Ristorante", "5812"),
                      ("The Grand Brasserie", "5812"), ("Kaiseki Hana", "5812")]
GROUND = [("Uber", "4121"), ("Lyft", "4121"), ("Yellow Cab Co.", "4121"), ("Hertz", "7512"), ("Metro Transit", "4111")]
OFFICE = [("Staples", "5943"), ("Office Depot", "5943"), ("Best Buy", "5732")]
SOFTWARE = [("Adobe", "5734"), ("Atlassian", "5734"), ("Zoom Video", "5734"), ("Notion Labs", "5734")]
PHONE = [("Verizon Wireless", "4814"), ("AT&T Mobility", "4814"), ("T-Mobile", "4814")]
CONFERENCES = [("Cloud Native Summit", "7399"), ("Enterprise Sales Kickoff Expo", "7399"),
               ("FinOps Forum", "7399"), ("DevWorld Conference", "7399")]
BLOCKED = [("The Tap Room", "5813", "MEALS_CLIENT"), ("Lucky Star Casino", "7995", "OTHER"),
           ("Corner Liquor Mart", "5921", "OTHER")]
VIOLATION_CODES = ["OVER_LODGING_CAP", "MIE_EXCEEDED", "MISSING_RECEIPT", "BLOCKED_MCC", "DUPLICATE",
                   "SHARED_MEAL_DUPLICATE", "SPLIT_TRANSACTION", "LATE_SUBMISSION", "WEEKEND_NON_TRAVEL", "CABIN_CLASS",
                   "LATE_BOOKING", "MILEAGE_RATE_EXCEEDED", "OUTSIDE_TRIP_DATES", "SELF_APPROVAL",
                   "THRESHOLD_HUGGING", "FUTURE_DATED", "CLIENT_MEAL_PER_PERSON"]


class Ctx:
    """Mutable counters shared by line builders."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.line_seq = 0

    def line_id(self) -> str:
        self.line_seq += 1
        return f"LN-{self.line_seq:06d}"


def money_s(value: float) -> str:
    return str(dec(value))


def weekday_on_or_before(day: date) -> date:
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def base_line(ctx: Ctx, day: date, category: str, merchant: str, mcc: str, amount_usd: float, currency: str = "USD",
              **extra: Any) -> dict[str, Any]:
    rng = ctx.rng
    local_amount = amount_usd / FX[currency]
    places = "1" if currency in ("JPY", "INR") else "0.01"
    amount = dec(local_amount, places)
    usd = float(amount) * FX[currency]
    line = {
        "line_id": ctx.line_id(),
        "date": day.isoformat(),
        "category": category,
        "merchant": merchant,
        "mcc": mcc,
        "amount": str(amount),
        "currency": currency,
        "receipt_attached": True if usd >= RECEIPT_THRESHOLD else rng.random() < 0.6,
        "payment_method": "CORPORATE_CARD" if rng.random() < 0.75 else "PERSONAL",
        "description": extra.pop("description", category.replace("_", " ").title()),
        "attendees": None,
        "nights": None,
        "cabin": None,
        "flight_hours": None,
        "booked_days_ahead": None,
        "miles": None,
    }
    line.update(extra)
    return line


def build_employees(rng: random.Random) -> list[dict[str, Any]]:
    employees = []
    for i in range(120):
        grade = rng.choices(GRADES, weights=[10, 18, 20, 14, 8, 10, 7, 5, 5, 3], k=1)[0]
        employees.append({
            "employee_id": f"EMP-{1001 + i}",
            "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "grade": grade,
            "department": rng.choice(DEPARTMENTS),
            "cost_center": f"CC-{rng.randint(100, 899)}",
            "home_city": rng.choice(HOME_CITIES),
            "manager_id": None,
            "active": rng.random() > 0.03,
        })
    # Managers: senior grades manage juniors in the same department where possible.
    seniors = [e for e in employees if e["grade"] in ("M1", "M2", "M3", "D1", "VP")]
    for e in employees:
        pool = [s for s in seniors if s["department"] == e["department"] and s["employee_id"] != e["employee_id"]
                and GRADES.index(s["grade"]) > GRADES.index(e["grade"])]
        if not pool:
            pool = [s for s in seniors if s["employee_id"] != e["employee_id"]
                    and GRADES.index(s["grade"]) >= GRADES.index(e["grade"])]
        e["manager_id"] = rng.choice(pool)["employee_id"] if pool else None
    return employees


def trip_lines(ctx: Ctx, emp: dict[str, Any], city: tuple, start: date, end: date) -> list[dict[str, Any]]:
    rng = ctx.rng
    name, _, currency, domestic, cap, mie = city
    lines = []
    hours = rng.uniform(1.2, 5.5) if domestic else rng.uniform(7.0, 14.0)
    senior = GRADES.index(emp["grade"]) >= GRADES.index("M1")
    cabin = "BUSINESS" if (not domestic and senior and hours >= 6) else (
        "PREMIUM_ECONOMY" if hours >= 4 and rng.random() < 0.3 else "ECONOMY")
    base_fare = (180 + hours * 70) * rng.uniform(0.8, 1.3)
    fare = base_fare * {"ECONOMY": 1.0, "PREMIUM_ECONOMY": 1.6, "BUSINESS": 3.0}[cabin]
    booked = rng.randint(8, 45) if domestic else rng.randint(15, 60)
    lines.append(base_line(ctx, start - timedelta(days=booked), "AIRFARE", rng.choice(AIRLINES), "4511", fare,
                           cabin=cabin, flight_hours=round(hours, 1), booked_days_ahead=booked,
                           description=f"Round trip to {name}"))
    nights = (end - start).days
    if nights > 0:
        nightly = cap * rng.uniform(0.7, 0.98)
        lines.append(base_line(ctx, end, "LODGING", rng.choice(HOTELS), "7011", nightly * nights, currency,
                               nights=nights, description=f"{nights} night(s) in {name}"))
    day = start
    while day <= end:
        allowance = mie * (0.75 if day in (start, end) else 1.0)
        target = allowance * rng.uniform(0.55, 0.9)
        meals = rng.sample(RESTAURANTS, k=rng.choice([1, 2, 2, 3]))
        weights = [rng.uniform(0.5, 1.5) for _ in meals]
        for (merchant, mcc), w in zip(meals, weights):
            amt = min(target * w / sum(weights), 64.0)
            lines.append(base_line(ctx, day, "MEALS_TRAVEL", merchant, mcc, max(amt, 4.5), currency,
                                   description="Meal while travelling"))
        if rng.random() < 0.6:
            merchant, mcc = rng.choice(GROUND[:3] + GROUND[4:])
            lines.append(base_line(ctx, day, "GROUND_TRANSPORT", merchant, mcc, rng.uniform(12, 60), currency))
        day += timedelta(days=1)
    if rng.random() < 0.15:
        merchant, mcc = rng.choice(CONFERENCES)
        lines.append(base_line(ctx, start - timedelta(days=rng.randint(20, 60)), "CONFERENCE", merchant, mcc,
                               rng.uniform(400, 1800), description="Conference registration"))
    return lines


def local_lines(ctx: Ctx, emp: dict[str, Any], submitted: date) -> list[dict[str, Any]]:
    rng = ctx.rng
    lines = []
    n = rng.randint(1, 5)
    used = set()
    for _ in range(n):
        day = weekday_on_or_before(submitted - timedelta(days=rng.randint(1, 25)))
        kind = rng.choices(["MEALS_CLIENT", "OFFICE_SUPPLIES", "SOFTWARE", "PHONE_INTERNET", "MILEAGE",
                            "GROUND_TRANSPORT"], weights=[25, 18, 12, 12, 18, 15], k=1)[0]
        if kind == "MEALS_CLIENT":
            merchant, mcc = rng.choice(CLIENT_RESTAURANTS)
            attendees = rng.randint(2, 6)
            amt = attendees * rng.uniform(35, CLIENT_MEAL_CAP_PER_ATTENDEE * 0.9)
            line = base_line(ctx, day, kind, merchant, mcc, amt, attendees=attendees,
                             description=f"Client dinner, {attendees} attendees")
        elif kind == "OFFICE_SUPPLIES":
            merchant, mcc = rng.choice(OFFICE)
            amt = rng.uniform(15, 60) if rng.random() < 0.5 else rng.uniform(85, 450)
            line = base_line(ctx, day, kind, merchant, mcc, amt)
        elif kind == "SOFTWARE":
            merchant, mcc = rng.choice(SOFTWARE)
            line = base_line(ctx, day, kind, merchant, mcc, rng.choice([12.99, 15.0, 29.99, 54.99, 89.99, 239.88]) * 1.0,
                             description="Software subscription")
        elif kind == "PHONE_INTERNET":
            merchant, mcc = rng.choice(PHONE)
            line = base_line(ctx, day, kind, merchant, mcc, rng.uniform(45, 65), description="Mobile stipend bill")
        elif kind == "MILEAGE":
            miles = round(rng.uniform(8, 180), 1)
            line = base_line(ctx, day, kind, "Personal vehicle", "0000", miles * MILEAGE_RATE, miles=miles,
                             description="Client site visit")
            line["receipt_attached"] = False
            line["payment_method"] = "PERSONAL"
        else:
            merchant, mcc = rng.choice(GROUND[:3])
            line = base_line(ctx, day, kind, merchant, mcc, rng.uniform(12, 60))
        key = (line["merchant"], line["date"])
        if key in used:
            continue
        used.add(key)
        lines.append(line)
    if not lines:
        merchant, mcc = OFFICE[0]
        lines.append(base_line(ctx, weekday_on_or_before(submitted - timedelta(days=2)), "OFFICE_SUPPLIES", merchant,
                               mcc, 42.5))
    return lines


def inject(ctx: Ctx, report: dict[str, Any], code: str, emps: dict[str, dict[str, Any]], earlier: list[dict[str, Any]],
           city_by_name: dict[str, tuple], submitted: date) -> bool:
    """Mutate a report to contain one violation; return False when not applicable."""
    rng = ctx.rng
    lines = report["lines"]
    trip = report["trip"]
    emp = emps[report["employee_id"]]

    def mark(line_id: str | None) -> bool:
        report["synthetic_violations"].append({"code": code, "line_id": line_id})
        return True

    if code == "OVER_LODGING_CAP":
        lodging = [l for l in lines if l["category"] == "LODGING"]
        if not lodging:
            return False
        l = lodging[0]
        cap = city_by_name[trip["destination"]][4]
        usd = cap * rng.uniform(1.3, 1.7) * l["nights"]
        places = "1" if l["currency"] in ("JPY", "INR") else "0.01"
        l["amount"] = str(dec(usd / FX[l["currency"]], places))
        l["receipt_attached"] = True
        return mark(l["line_id"])
    if code == "MIE_EXCEEDED":
        if not trip:
            return False
        city = city_by_name[trip["destination"]]
        day = date.fromisoformat(trip["start_date"]) + timedelta(days=(date.fromisoformat(trip["end_date"]) -
                                                                         date.fromisoformat(trip["start_date"])).days // 2)
        merchant, mcc = CLIENT_RESTAURANTS[rng.randrange(len(CLIENT_RESTAURANTS))]
        line = base_line(ctx, day, "MEALS_TRAVEL", merchant, mcc, city[5] * rng.uniform(1.2, 1.8), city[2],
                         description="Dinner while travelling")
        line["receipt_attached"] = True
        lines.append(line)
        return mark(line["line_id"])
    if code == "MISSING_RECEIPT":
        cands = [l for l in lines if l["category"] not in ("MILEAGE",) and float(l["amount"]) * FX[l["currency"]] >= 90]
        if not cands:
            return False
        l = rng.choice(cands)
        l["receipt_attached"] = False
        return mark(l["line_id"])
    if code == "BLOCKED_MCC":
        merchant, mcc, cat = rng.choice(BLOCKED)
        day = date.fromisoformat(lines[-1]["date"])
        line = base_line(ctx, day, cat, merchant, mcc, rng.uniform(85, 320), attendees=2 if cat == "MEALS_CLIENT" else None)
        line["receipt_attached"] = True
        lines.append(line)
        return mark(line["line_id"])
    if code in ("DUPLICATE", "SHARED_MEAL_DUPLICATE"):
        if code == "DUPLICATE":
            pool = [(r, l) for r in earlier if r["employee_id"] == report["employee_id"] for l in r["lines"]
                    if l["category"] not in ("MILEAGE",)]
        else:
            pool = [(r, l) for r in earlier if r["employee_id"] != report["employee_id"]
                    and emps[r["employee_id"]]["department"] == emp["department"] for l in r["lines"]
                    if l["category"] == "MEALS_CLIENT" and l["mcc"] != "5813"]
        if not pool:
            return False
        _, src = rng.choice(pool)
        if date.fromisoformat(src["date"]) > submitted:
            return False
        line = dict(src)
        line["line_id"] = ctx.line_id()
        lines.append(line)
        return mark(line["line_id"])
    if code == "SPLIT_TRANSACTION":
        if trip:
            return False
        merchant, mcc = rng.choice(OFFICE)
        day = weekday_on_or_before(submitted - timedelta(days=rng.randint(2, 15)))
        first = None
        for _ in range(2):
            line = base_line(ctx, day, "OFFICE_SUPPLIES", merchant, mcc, rng.uniform(56, 66))
            line["receipt_attached"] = False
            lines.append(line)
            first = first or line["line_id"]
        return mark(first)
    if code == "LATE_SUBMISSION":
        if trip:
            return False
        l = rng.choice(lines)
        l["date"] = weekday_on_or_before(submitted - timedelta(days=rng.randint(70, 120))).isoformat()
        return mark(l["line_id"])
    if code == "WEEKEND_NON_TRAVEL":
        if trip:
            return False
        cands = [l for l in lines if l["category"] in ("MEALS_CLIENT", "OFFICE_SUPPLIES", "GROUND_TRANSPORT")]
        if not cands:
            return False
        l = rng.choice(cands)
        d = date.fromisoformat(l["date"])
        d = d + timedelta(days=(5 - d.weekday()) % 7 + rng.choice([0, 1]))
        if d >= submitted:
            d -= timedelta(days=7)
        l["date"] = d.isoformat()
        return mark(l["line_id"])
    if code in ("CABIN_CLASS", "LATE_BOOKING"):
        air = [l for l in lines if l["category"] == "AIRFARE"]
        if not air:
            return False
        l = air[0]
        if code == "CABIN_CLASS":
            if l["flight_hours"] >= 6:
                return False
            mult = {"ECONOMY": 1.0, "PREMIUM_ECONOMY": 1.6, "BUSINESS": 3.0}[l["cabin"]]
            l["cabin"] = "BUSINESS"
            l["amount"] = str(dec(float(l["amount"]) / mult * 3.0))
        else:
            booked = rng.randint(1, 5)
            start = date.fromisoformat(trip["start_date"])
            l["booked_days_ahead"] = booked
            l["date"] = (start - timedelta(days=booked)).isoformat()
        return mark(l["line_id"])
    if code == "MILEAGE_RATE_EXCEEDED":
        cands = [l for l in lines if l["category"] == "MILEAGE"]
        if not cands:
            return False
        l = cands[0]
        l["amount"] = str(dec(l["miles"] * rng.uniform(0.9, 1.2)))
        return mark(l["line_id"])
    if code == "OUTSIDE_TRIP_DATES":
        if not trip:
            return False
        city = city_by_name[trip["destination"]]
        day = date.fromisoformat(trip["start_date"]) - timedelta(days=rng.randint(3, 6))
        merchant, mcc = rng.choice(RESTAURANTS)
        line = base_line(ctx, day, "MEALS_TRAVEL", merchant, mcc, rng.uniform(15, 40), city[2])
        lines.append(line)
        return mark(line["line_id"])
    if code == "SELF_APPROVAL":
        report["approver_id"] = report["employee_id"]
        return mark(None)
    if code == "THRESHOLD_HUGGING":
        if trip:
            return False
        for k in range(3):
            day = weekday_on_or_before(submitted - timedelta(days=3 + 4 * k))
            merchant, mcc = OFFICE[(k + 1) % len(OFFICE)]
            line = base_line(ctx, day, "OFFICE_SUPPLIES", merchant, mcc, rng.uniform(70.0, 74.9))
            line["receipt_attached"] = False
            lines.append(line)
        return mark(None)
    if code == "FUTURE_DATED":
        l = rng.choice([l for l in lines if l["category"] not in ("AIRFARE", "CONFERENCE")] or lines)
        l["date"] = (submitted + timedelta(days=rng.randint(2, 10))).isoformat()
        return mark(l["line_id"])
    if code == "CLIENT_MEAL_PER_PERSON":
        merchant, mcc = rng.choice(CLIENT_RESTAURANTS)
        day = weekday_on_or_before(submitted - timedelta(days=rng.randint(2, 20)))
        if trip:
            day = date.fromisoformat(trip["start_date"])
        attendees = rng.randint(2, 4)
        line = base_line(ctx, day, "MEALS_CLIENT", merchant, mcc,
                         attendees * CLIENT_MEAL_CAP_PER_ATTENDEE * rng.uniform(1.4, 2.0), attendees=attendees,
                         description=f"Client dinner, {attendees} attendees")
        lines.append(line)
        return mark(line["line_id"])
    return False


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)
    ctx = Ctx(rng)
    employees = build_employees(rng)
    emps = {e["employee_id"]: e for e in employees}
    active = [e for e in employees if e["active"]]
    city_by_name = {c[0]: c for c in CITIES}
    today = anchor.date()
    reports = []
    for _ in range(count):
        emp = rng.choice(active)
        submitted_day = today - timedelta(days=rng.randint(0, 150))
        submitted_at = datetime.combine(submitted_day, time(rng.randint(8, 19), rng.randint(0, 59)), tzinfo=timezone.utc)
        if submitted_at > anchor:
            submitted_at = anchor - timedelta(minutes=rng.randint(5, 600))
            submitted_day = submitted_at.date()
        is_trip = rng.random() < 0.55 and emp["department"] not in ("Legal",) or (emp["department"] == "Sales" and rng.random() < 0.3)
        trip = None
        if is_trip:
            dest = rng.choice([c for c in CITIES if c[0] != emp["home_city"]] if rng.random() < 0.8 else
                              [c for c in CITIES if not c[3]])
            end = submitted_day - timedelta(days=rng.randint(1, 20))
            start = end - timedelta(days=rng.randint(0, 4) if dest[3] else rng.randint(3, 6))
            trip = {"destination": dest[0], "start_date": start.isoformat(), "end_date": end.isoformat(),
                    "purpose": rng.choice(["Customer QBR", "Sales pitch", "Conference", "Team offsite", "Site audit",
                                           "Partner workshop", "Implementation kickoff"])}
            lines = trip_lines(ctx, emp, dest, start, end)
        else:
            lines = local_lines(ctx, emp, submitted_day)
        reports.append({
            "employee_id": emp["employee_id"],
            "approver_id": emp["manager_id"] or "EMP-FINANCE",
            "submitted_at": submitted_at,
            "purpose": trip["purpose"] if trip else rng.choice(["Client entertainment", "Office expenses",
                                                                "Monthly expenses", "Field visits"]),
            "trip": trip,
            "lines": lines,
            "synthetic_violations": [],
        })
    reports.sort(key=lambda r: r["submitted_at"])
    for i, r in enumerate(reports):
        r["report_id"] = f"EXP-{i + 1:06d}"
    for i, r in enumerate(reports):
        if rng.random() < 0.35:
            wanted = 1 if rng.random() < 0.75 else 2
            tries = 0
            while len(r["synthetic_violations"]) < wanted and tries < 12:
                tries += 1
                code = rng.choice(VIOLATION_CODES)
                if any(v["code"] == code for v in r["synthetic_violations"]):
                    continue
                inject(ctx, r, code, emps, reports[:i], city_by_name, r["submitted_at"].date())
    out = []
    for r in reports:
        r["lines"].sort(key=lambda l: (l["date"], l["line_id"]))
        out.append({"report_id": r["report_id"], "employee_id": r["employee_id"], "approver_id": r["approver_id"],
                    "submitted_at": iso_utc(r["submitted_at"]), "purpose": r["purpose"], "trip": r["trip"],
                    "lines": r["lines"], "synthetic_violations": r["synthetic_violations"]})
    policy = {
        "receipt_threshold_usd": money_s(RECEIPT_THRESHOLD),
        "submission_window_days": SUBMISSION_WINDOW_DAYS,
        "mileage_rate_usd_per_mile": "0.70",
        "client_meal_cap_per_attendee_usd": money_s(CLIENT_MEAL_CAP_PER_ATTENDEE),
        "first_last_day_mie_fraction": 0.75,
        "lodging_tolerance_pct": 10,
        "premium_economy_min_hours": 4.0,
        "business_min_hours": 6.0,
        "business_min_grade": "M1",
        "business_min_hours_any_grade": 8.0,
        "advance_booking_days_domestic": 7,
        "advance_booking_days_international": 14,
        "blocked_mcc": {"5813": "Bars, taverns and nightclubs", "5921": "Package liquor stores",
                        "7995": "Gambling and betting", "7273": "Dating and escort services",
                        "5993": "Cigar stores"},
        "cities": [{"city": c[0], "country": c[1], "currency": c[2], "domestic": c[3],
                    "lodging_cap_usd": money_s(c[4]), "mie_usd": money_s(c[5])} for c in CITIES],
    }
    return {"policy": policy, "fx_rates": {k: str(v) for k, v in FX.items()}, "employees": employees, "reports": out}


def validate(body: dict[str, Any]) -> None:
    emp_ids = {e["employee_id"] for e in body["employees"]}
    seen_lines = set()
    for r in body["reports"]:
        if r["employee_id"] not in emp_ids:
            raise AssertionError(f"{r['report_id']}: unknown employee")
        if not r["lines"]:
            raise AssertionError(f"{r['report_id']}: no lines")
        for l in r["lines"]:
            if l["line_id"] in seen_lines:
                raise AssertionError(f"duplicate line id {l['line_id']}")
            seen_lines.add(l["line_id"])
            if Decimal(l["amount"]) <= 0 or l["currency"] not in body["fx_rates"]:
                raise AssertionError(f"{l['line_id']}: bad amount or currency")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "expense_reports", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["reports"]), "seed": seed, "anchor_utc": iso_utc(anchor),
                         "line_count": sum(len(r["lines"]) for r in body["reports"]), "base_currency": "USD",
                         "notes": "All people and reports are fictional. Rates are illustrative policy values."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    counts: dict[str, int] = {}
    for r in payload["reports"]:
        for v in r["synthetic_violations"]:
            counts[v["code"]] = counts.get(v["code"], 0) + 1
    flagged = sum(1 for r in payload["reports"] if r["synthetic_violations"])
    return [f"lines: {payload['metadata']['line_count']}", f"reports with seeded violations: {flagged}",
            f"violations: {dict(sorted(counts.items()))}"]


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
