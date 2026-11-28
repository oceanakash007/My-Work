#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``service_slos.json`` for the SLO Error Budgets & Incident Escalation
service.

Sections
--------
* ``organisation``: the window conventions, the burn-rate alert policy taken
  from the SRE Workbook, the error-budget policy and its consequences, and the
  paging rules.
* ``teams``: 12 owning teams with their escalation policy and their
  acknowledgement timeout.
* ``services``: 60 services with their tier, their owning team and the
  downstream services they depend on, including the redundancy of each
  dependency.
* ``journeys``: 8 critical user journeys, each a weighted set of SLOs.
* ``on_call``: 180 engineers with their time zone, role and the shifts they
  cover across the window.
* ``alert_history``: the pages raised over the window, with whether each one
  turned out to be actionable, for the alert-fatigue arithmetic.
* ``slos``: the 500 service-level objective records (the record set), each with
  its indicator type, objective, window, the good and valid event counts over
  the whole window and over each of the seven alerting windows, its maintenance
  exclusions and any measurement gap.

Seeded scenarios (``synthetic_scenario``): CLEAN, FAST_BURN_PAGE,
SLOW_BURN_TICKET, BUDGET_EXHAUSTED, UNACHIEVABLE_TARGET, NOISY_SLO,
DEPENDENCY_DEGRADED, MAINTENANCE_WINDOW_EXCLUDED, MEASUREMENT_GAP,
SEASONAL_TRAFFIC (ground truth for tests; the service never reads these fields).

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

DATASET_FILENAME = "service_slos.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 482026
SCHEMA_VERSION = "1.0.0"

WINDOW_DAYS = 30
PERIOD_HOURS = WINDOW_DAYS * 24

# SRE Workbook, "Alerting on SLOs": multiwindow, multi-burn-rate conditions.
# long window hours, short window hours, burn rate, severity, budget consumed at the threshold
ALERT_CONDITIONS = [
    (1.0, 5.0 / 60.0, 14.4, "PAGE", 0.02),
    (6.0, 30.0 / 60.0, 6.0, "PAGE", 0.05),
    (24.0, 2.0, 3.0, "TICKET", 0.10),
    (72.0, 6.0, 1.0, "TICKET", 0.10),
]
ALERT_WINDOW_HOURS = sorted({w for condition in ALERT_CONDITIONS for w in condition[:2]})

SLI_TYPES = [
    ("AVAILABILITY", "good responses over valid requests"),
    ("LATENCY", "requests served faster than the threshold, over valid requests"),
    ("QUALITY", "responses served without degradation, over valid requests"),
    ("FRESHNESS", "reads of data younger than the bound, over valid reads"),
    ("THROUGHPUT", "intervals that sustained the required rate, over valid intervals"),
]
OBJECTIVES = [0.99, 0.995, 0.999, 0.9995, 0.9999]
TIERS = [("TIER_1", 0.9995), ("TIER_2", 0.999), ("TIER_3", 0.99)]

# Policy constants shared with the service, so the ground truth and the engine
# read the same numbers rather than two copies that can drift apart.
AT_RISK_THRESHOLD_PCT = 25.0
ACTIONABLE_FLOOR_PCT = 60.0
ALERT_FATIGUE_MIN_PAGES = 3
MEASUREMENT_GAP_TOLERANCE_MINUTES = 30
DEPENDENCY_DEPTH = 4
UNACHIEVABLE_MARGIN = 1e-9

# A burn rate only means something once the window holds enough bad events for
# integer rounding not to swamp it, so a scenario that has to cross a threshold
# on a short window gets the traffic that needs.
MIN_CONFIRM_BAD_EVENTS = 12
CONFIRM_WINDOW_HOURS = {
    "NOISY_SLO": 5.0 / 60.0,
    "FAST_BURN_PAGE": 5.0 / 60.0,
    "SLOW_BURN_TICKET": 2.0,
    "DEPENDENCY_DEGRADED": 6.0,
}
MAX_HOURLY_REQUESTS = 2_000_000

TEAM_NAMES = ["checkout", "identity", "search", "payments", "ingest", "ml-serving", "web-edge",
              "billing", "observability", "data-platform", "storage", "networking"]
SERVICE_WORDS = ["gateway", "ledger", "router", "indexer", "scheduler", "resolver", "broker",
                 "cache", "catalogue", "notifier", "session", "tokeniser", "warehouse", "shipper",
                 "matcher", "renderer", "collector", "compactor", "replicator", "quota"]
JOURNEY_NAMES = ["sign in", "search and browse", "add to basket", "checkout", "track order",
                 "manage account", "refund", "reporting"]
TIME_ZONES = ["America/Los_Angeles", "America/New_York", "Europe/Dublin", "Europe/Berlin",
              "Asia/Kolkata", "Asia/Tokyo", "Australia/Sydney"]
ROLES = ["PRIMARY", "SECONDARY", "INCIDENT_COMMANDER", "COMMUNICATIONS_LEAD",
         "SUBJECT_MATTER_EXPERT"]
GIVEN = ["Amara", "Bodhi", "Camille", "Dario", "Elin", "Fabio", "Gita", "Hana", "Idris", "Jae",
         "Katla", "Lars", "Mina", "Noor", "Otto", "Pia", "Rhys", "Sora", "Tomas", "Uma"]
SURNAMES = ["Adeyemi", "Brennan", "Costa", "Dvorak", "Egeland", "Fiorentino", "Garza", "Haugen",
            "Imamura", "Jankowski", "Keita", "Lindholm", "Mbeki", "Navarro", "Olsson", "Pereira",
            "Quintero", "Rasmussen", "Sandoval", "Tabares"]

SCENARIO_WEIGHTS = [
    ("CLEAN", 38), ("FAST_BURN_PAGE", 8), ("SLOW_BURN_TICKET", 8), ("BUDGET_EXHAUSTED", 7),
    ("UNACHIEVABLE_TARGET", 7), ("NOISY_SLO", 8), ("DEPENDENCY_DEGRADED", 7),
    ("MAINTENANCE_WINDOW_EXCLUDED", 6), ("MEASUREMENT_GAP", 5), ("SEASONAL_TRAFFIC", 6),
]


# --------------------------------------------------------------------------- #
# Shared arithmetic (mirrors the service; the service never imports this)      #
# --------------------------------------------------------------------------- #
def burn_rate(error_ratio: float, objective: float) -> float:
    """How many times faster than the budget allows the errors are arriving."""
    budget = 1.0 - objective
    return error_ratio / budget if budget > 0 else 0.0


def events_for_burn(valid: int, objective: float, target_burn: float) -> int:
    """The bad-event count that produces exactly this burn rate."""
    return int(round(valid * (1.0 - objective) * target_burn))


def serial_availability(values: list[float]) -> float:
    out = 1.0
    for value in values:
        out *= value
    return out


def redundant_availability(objective: float, instances: int, required: int) -> float:
    """Probability that at least `required` of `instances` independent replicas are up."""
    total = 0.0
    for up in range(required, instances + 1):
        total += (math.comb(instances, up) * objective ** up
                  * (1.0 - objective) ** (instances - up))
    return min(1.0, total)


def dependency_ceiling(services: dict, objectives: dict, service_id: str,
                       depth: int = 0) -> float:
    """The ceiling the dependency graph puts on a service's own availability.

    This is the same walk the service performs: serial dependencies multiply,
    a redundant one contributes the binomial probability that at least the
    required replicas are up, and the recursion stops at the same depth. The
    graph is acyclic and a service may only depend on an earlier one, so every
    objective this reads is already fixed by the time it is needed.
    """
    if depth >= DEPENDENCY_DEPTH:
        return 1.0
    ceiling = 1.0
    for dependency in services[service_id]["dependencies"]:
        downstream = dependency["service_id"]
        stated = objectives.get(downstream, services[downstream]["tier_objective"])
        deeper = dependency_ceiling(services, objectives, downstream, depth + 1)
        objective = min(stated, deeper)
        if dependency["relationship"] == "REDUNDANT" and dependency["instances"] > 1:
            effective = redundant_availability(objective, dependency["instances"],
                                               dependency["required_instances"])
        else:
            effective = objective
        ceiling *= effective
    return min(1.0, ceiling)


def scenario_list(count: int) -> list:
    total = sum(w for _, w in SCENARIO_WEIGHTS)
    out: list[str] = []
    for name, weight in SCENARIO_WEIGHTS:
        out.extend([name] * max(1, round(count * weight / total)))
    while len(out) > count:
        out.pop()
    index = 0
    while len(out) < count:
        out.append(SCENARIO_WEIGHTS[index % len(SCENARIO_WEIGHTS)][0])
        index += 1
    return out


# --------------------------------------------------------------------------- #
# Record construction                                                          #
# --------------------------------------------------------------------------- #
def choose_objective(rng: random.Random, scenario: str, tier_objective: float,
                     ceiling: float) -> tuple[str, float]:
    """Pick an objective that is honest about the dependency ceiling.

    An objective only counts as unachievable when it sits above what the
    dependencies can deliver, so the scenario has to be placed on a service
    whose ceiling leaves room for one. Where no catalogue objective clears the
    ceiling the record is relabelled rather than carrying a claim the numbers
    do not support; every other scenario is pulled down to the ceiling so that
    it tests what it says it tests and nothing else.
    """
    if scenario == "UNACHIEVABLE_TARGET":
        above = [o for o in OBJECTIVES if o > ceiling + UNACHIEVABLE_MARGIN]
        if above:
            return scenario, min(above)
        scenario = "CLEAN"
    objective = tier_objective if rng.random() < 0.55 else rng.choice(OBJECTIVES)
    if objective > ceiling + UNACHIEVABLE_MARGIN:
        allowed = [o for o in OBJECTIVES if o <= ceiling + UNACHIEVABLE_MARGIN]
        objective = max(allowed) if allowed else min(OBJECTIVES)
    return scenario, objective


def window_burn_rates(windows: list, objective: float) -> dict:
    """The burn rate each alerting window carries, from its integer counts."""
    rates = {}
    for window in windows:
        bad = window["valid_events"] - window["good_events"]
        rates[window["window_hours"]] = burn_rate(bad / window["valid_events"], objective)
    return rates


def alerting_flags(rates: dict) -> list:
    """What the published multiwindow conditions say about these burn rates.

    A condition fires when the long window has breached its burn rate and the
    short confirmation window agrees that the burn is still going. A short
    window that screams on its own, with nothing firing anywhere, is the noise
    the confirmation window exists to filter out.
    """
    expected: list[str] = []
    firing: list[str] = []
    short_only = False
    for long_hours, short_hours, threshold, severity, _consumed in ALERT_CONDITIONS:
        long_breached = rates.get(round(long_hours, 6), 0.0) >= threshold
        short_confirms = rates.get(round(short_hours, 6), 0.0) >= threshold
        if long_breached and short_confirms:
            firing.append(severity)
        elif short_confirms:
            short_only = True
    if "PAGE" in firing:
        expected.append("FAST_BURN_PAGE")
    if "TICKET" in firing:
        expected.append("SLOW_BURN_TICKET")
    if short_only and not firing:
        expected.append("NOISY_SLO")
    return expected


def build_slo(rng: random.Random, index: int, scenario: str, service: dict, anchor: datetime,
              tier_objective: float, ceiling: float) -> dict:
    expected: list[str] = []
    sli_type, sli_note = rng.choice(SLI_TYPES)
    scenario, objective = choose_objective(rng, scenario, tier_objective, ceiling)
    budget = 1.0 - objective

    hourly_requests = int(rng.triangular(900, 220_000, 14_000))
    if scenario == "SEASONAL_TRAFFIC":
        hourly_requests = int(hourly_requests * rng.uniform(1.4, 2.2))

    # ----- the alerting windows ---------------------------------------------
    # Each window gets the burn rate its scenario calls for, so the multiwindow
    # conditions fire exactly where they should.
    target_burn: dict[float, float] = {}
    if scenario == "FAST_BURN_PAGE":
        fast = rng.uniform(16.0, 48.0)
        # The spike is an hour old: it owns the short windows and has barely
        # moved the three-day average behind it.
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = fast if hours <= 6.0 else rng.uniform(0.3, 0.8)
    elif scenario == "SLOW_BURN_TICKET":
        slow = rng.uniform(3.4, 5.4)
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = slow if hours >= 2.0 else rng.uniform(2.0, 3.2)
    elif scenario == "NOISY_SLO":
        # A short spike that the confirmation window is meant to filter out: the
        # five-minute window screams and the hour behind it is quiet.
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = rng.uniform(26.0, 60.0) if hours <= 0.5 \
                else rng.uniform(0.2, 0.7)
    elif scenario == "BUDGET_EXHAUSTED":
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = rng.uniform(0.3, 0.9)
    elif scenario == "DEPENDENCY_DEGRADED":
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = rng.uniform(1.2, 2.4)
    else:
        for hours in ALERT_WINDOW_HOURS:
            target_burn[hours] = rng.uniform(0.05, 0.75)

    confirm_hours = CONFIRM_WINDOW_HOURS.get(scenario)
    if confirm_hours is not None:
        needed = MIN_CONFIRM_BAD_EVENTS / (confirm_hours * budget * target_burn[confirm_hours])
        hourly_requests = min(MAX_HOURLY_REQUESTS,
                              max(hourly_requests, int(math.ceil(needed))))
    window_valid = hourly_requests * PERIOD_HOURS

    # ----- the long-window budget position ---------------------------------
    if scenario == "BUDGET_EXHAUSTED":
        consumed_share = rng.uniform(1.02, 1.9)
    elif scenario == "SLOW_BURN_TICKET":
        consumed_share = rng.uniform(0.45, 0.85)
    elif scenario == "FAST_BURN_PAGE":
        consumed_share = rng.uniform(0.22, 0.62)
    elif scenario == "UNACHIEVABLE_TARGET":
        consumed_share = rng.uniform(0.8, 1.6)
    elif scenario == "DEPENDENCY_DEGRADED":
        consumed_share = rng.uniform(0.55, 0.95)
    else:
        consumed_share = rng.uniform(0.04, 0.42)
    window_bad = int(round(window_valid * budget * consumed_share))
    window_good = window_valid - window_bad

    windows = []
    for hours in ALERT_WINDOW_HOURS:
        valid = max(1, int(round(hourly_requests * hours)))
        bad = min(valid, events_for_burn(valid, objective, target_burn[hours]))
        windows.append({"window_hours": round(hours, 6),
                        "valid_events": valid, "good_events": valid - bad})

    # ----- exclusions and gaps -----------------------------------------------
    maintenance = []
    if scenario == "MAINTENANCE_WINDOW_EXCLUDED":
        start = anchor - timedelta(hours=rng.randint(30, 500))
        maintenance.append({
            "window_id": f"MW-{rng.randint(1000, 9999)}",
            "start_utc": iso_utc(start), "end_utc": iso_utc(start + timedelta(hours=rng.randint(1, 5))),
            "approved_by": rng.choice(TEAM_NAMES), "reason": "Approved maintenance",
            "excluded_valid_events": int(hourly_requests * rng.uniform(1.0, 4.0)),
            "excluded_bad_events": int(window_bad * rng.uniform(0.12, 0.35))})
        expected.append("MAINTENANCE_EXCLUDED")
    gap_minutes = 0
    if scenario == "MEASUREMENT_GAP":
        gap_minutes = rng.randint(45, 900)
    if gap_minutes > MEASUREMENT_GAP_TOLERANCE_MINUTES:
        expected.append("MEASUREMENT_GAP")

    # ----- the budget position the window actually leaves --------------------
    # Approved maintenance leaves both sides of the ratio before the budget is
    # counted, exactly as the service does it.
    excluded_valid = sum(x["excluded_valid_events"] for x in maintenance)
    excluded_bad = sum(x["excluded_bad_events"] for x in maintenance)
    net_valid = max(1, window_valid - excluded_valid)
    net_bad = max(0, window_bad - excluded_bad)
    budget_events = budget * net_valid
    remaining = budget_events - net_bad
    remaining_pct = 100.0 - (net_bad / budget_events * 100.0 if budget_events > 0 else 0.0)
    if remaining <= 0:
        expected.append("BUDGET_EXHAUSTED")
        expected.append("RELEASE_FREEZE_REQUIRED")
    elif remaining_pct < AT_RISK_THRESHOLD_PCT:
        expected.append("BUDGET_AT_RISK")

    if objective > ceiling + UNACHIEVABLE_MARGIN:
        expected.append("UNACHIEVABLE_TARGET")
    expected.extend(alerting_flags(window_burn_rates(windows, objective)))

    journey = None
    journey_weight = 0.0
    if rng.random() < 0.42:
        journey = rng.randint(0, len(JOURNEY_NAMES) - 1)
        journey_weight = round(rng.uniform(0.05, 0.4), 4)

    return {
        "slo_id": f"SLO-{index + 10001}",
        "name": f"{service['service_id']} {sli_type.lower()}",
        "service_id": service["service_id"],
        "team": service["team"],
        "tier": service["tier"],
        "sli_type": sli_type,
        "sli_specification": sli_note,
        "latency_threshold_ms": rng.choice([100, 250, 400, 800, 1500])
        if sli_type == "LATENCY" else None,
        "freshness_bound_seconds": rng.choice([30, 120, 600, 3600])
        if sli_type == "FRESHNESS" else None,
        "objective": objective,
        "window_days": WINDOW_DAYS,
        "window_type": "ROLLING",
        "valid_events": window_valid,
        "good_events": window_good,
        "alert_windows": windows,
        "maintenance_exclusions": maintenance,
        "measurement_gap_minutes": gap_minutes,
        "journey_index": journey,
        "journey_weight": journey_weight,
        "synthetic_scenario": scenario,
        "synthetic_expected_flags": sorted(set(expected)),
    }


def generate(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    rng = random.Random(seed)

    teams = []
    for index, name in enumerate(TEAM_NAMES):
        teams.append({"team": name,
                      "escalation_policy": f"EP-{index + 101}",
                      "acknowledgement_timeout_minutes": rng.choice([5, 8, 10, 15]),
                      "page_budget_per_shift": rng.choice([2, 3, 4]),
                      "follow_the_sun": rng.random() < 0.55})

    services = []
    for index in range(60):
        tier = rng.choices(TIERS, weights=[18, 46, 36], k=1)[0]
        services.append({
            "service_id": f"svc-{rng.choice(SERVICE_WORDS)}-{index + 1:02d}",
            "name": f"{rng.choice(SERVICE_WORDS).title()} service {index + 1}",
            "team": rng.choice(TEAM_NAMES),
            "tier": tier[0],
            "tier_objective": tier[1],
            "dependencies": [],
        })
    # A dependency graph that is acyclic by construction: a service may only depend
    # on one that was defined before it.
    for index, service in enumerate(services):
        if index < 6:
            continue
        for _ in range(rng.randint(0, 3)):
            downstream = services[rng.randrange(0, index)]
            if any(d["service_id"] == downstream["service_id"] for d in service["dependencies"]):
                continue
            instances = rng.choices([1, 2, 3], weights=[62, 24, 14], k=1)[0]
            service["dependencies"].append({
                "service_id": downstream["service_id"],
                "relationship": "SERIAL" if instances == 1 else "REDUNDANT",
                "instances": instances,
                "required_instances": 1 if instances > 1 else 1,
                "note": "Every request passes through this dependency."
                if instances == 1 else
                f"{instances} independent replicas; one is enough to serve."})

    by_id = {s["service_id"]: s for s in services}

    # An unachievable objective needs a service whose dependencies actually cap
    # it below the top of the catalogue, so the scenario is placed on one. The
    # provisional ceiling uses each service's tier objective; the real one, with
    # the objectives the records end up carrying, is computed in the pass below.
    provisional = {s["service_id"]: dependency_ceiling(by_id, {}, s["service_id"])
                   for s in services}
    capped = [s for s in services
              if provisional[s["service_id"]] < max(OBJECTIVES) - UNACHIEVABLE_MARGIN]
    with_dependencies = [s for s in services if s["dependencies"]]

    scenarios = scenario_list(count)
    rng.shuffle(scenarios)

    # The exhausted objectives are placed first, because they are the ones that
    # make a service burn faster than its budget allows. A degraded-dependency
    # record is then placed on a service that depends on one of them, so the
    # scenario is true of the data rather than true by luck.
    assignment = []
    for index, scenario in enumerate(scenarios):
        if scenario == "BUDGET_EXHAUSTED":
            assignment.append((index, scenario, rng.choice(services)))
    burning = {item[2]["service_id"] for item in assignment}
    dependents = [s for s in services
                  if any(d["service_id"] in burning for d in s["dependencies"])]
    for index, scenario in enumerate(scenarios):
        if scenario == "BUDGET_EXHAUSTED":
            continue
        if scenario == "DEPENDENCY_DEGRADED":
            service = rng.choice(dependents or with_dependencies or services)
        elif scenario == "UNACHIEVABLE_TARGET":
            service = rng.choice(capped or services)
        else:
            service = rng.choice(services)
        assignment.append((index, scenario, service))
    assignment.sort(key=lambda item: item[0])

    # Objectives are settled one service at a time, in definition order. A
    # service may only depend on an earlier one, so by the time a service is
    # reached every objective its ceiling depends on is already fixed and the
    # ceiling never has to be revisited.
    objectives: dict[str, float] = {}
    built: dict[int, dict] = {}
    queued: dict[str, list] = {}
    for item in assignment:
        queued.setdefault(item[2]["service_id"], []).append(item)
    for service in services:
        service_id = service["service_id"]
        ceiling = dependency_ceiling(by_id, objectives, service_id)
        for index, scenario, owner in queued.get(service_id, []):
            record = build_slo(rng, index, scenario, owner, anchor,
                               owner["tier_objective"], ceiling)
            built[index] = record
            current = objectives.get(service_id)
            if current is None or record["objective"] > current:
                objectives[service_id] = record["objective"]
    slos = [built[index] for index in range(count)]

    # ----- the two flags that only exist across records ----------------------
    # A dependency is degraded when its own worst objective is burning faster
    # than its budget allows; an objective is noisy when the pages it raised
    # mostly turned out not to be worth raising.
    service_burn: dict[str, float] = {}
    for slo in slos:
        rate = burn_rate((slo["valid_events"] - slo["good_events"]) / slo["valid_events"],
                         slo["objective"])
        service_burn[slo["service_id"]] = max(service_burn.get(slo["service_id"], 0.0), rate)
    for slo in slos:
        degraded = [d["service_id"] for d in by_id[slo["service_id"]]["dependencies"]
                    if service_burn.get(d["service_id"], 0.0) >= 1.0]
        if degraded:
            slo["synthetic_expected_flags"] = sorted(
                set(slo["synthetic_expected_flags"]) | {"DEPENDENCY_DEGRADED"})

    journeys = []
    for index, name in enumerate(JOURNEY_NAMES):
        members = [s["slo_id"] for s in slos if s["journey_index"] == index]
        weights = {s["slo_id"]: s["journey_weight"] for s in slos if s["journey_index"] == index}
        total = sum(weights.values()) or 1.0
        journeys.append({
            "journey_id": f"CUJ-{index + 1:02d}", "name": name,
            "description": f"The {name} journey, as a user experiences it end to end.",
            "slo_ids": members,
            "request_share": {k: round(v / total, 6) for k, v in weights.items()},
            "objective": round(rng.choice([0.99, 0.995, 0.999]), 6)})

    engineers = []
    # The rotation is a grid of three eight-hour shifts a day, aligned to
    # midnight and running through the anchor's own day, so that somebody is
    # always on call at the moment the window is measured -- which is the whole
    # point of a follow-the-sun rotation.
    window_start = (anchor - timedelta(days=WINDOW_DAYS)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    for index in range(180):
        team = rng.choice(TEAM_NAMES)
        zone = rng.choice(TIME_ZONES)
        shifts = []
        for day in range(WINDOW_DAYS + 1):
            if rng.random() < 0.22:
                start = window_start + timedelta(days=day, hours=rng.choice([0, 8, 16]))
                shifts.append({"start_utc": iso_utc(start),
                               "end_utc": iso_utc(start + timedelta(hours=8))})
        engineers.append({
            "engineer_id": f"ENG-{index + 1001}",
            "name": f"{rng.choice(GIVEN)} {rng.choice(SURNAMES)}",
            "team": team, "time_zone": zone,
            "roles": sorted(set(rng.sample(ROLES, k=rng.randint(1, 3)))),
            "shifts": shifts,
            "pages_received_in_window": rng.randint(0, 11)})

    alert_history = []
    for index in range(260):
        slo = rng.choice(slos)
        fired = anchor - timedelta(hours=rng.uniform(1, PERIOD_HOURS))
        actionable = rng.random() < (0.34 if slo["synthetic_scenario"] == "NOISY_SLO" else 0.74)
        alert_history.append({
            "alert_id": f"ALRT-{index + 10001}",
            "slo_id": slo["slo_id"], "team": slo["team"],
            "fired_at_utc": iso_utc(fired),
            "condition": rng.choice(["14.4x/1h", "6x/6h", "3x/1d", "1x/3d"]),
            "severity": rng.choice(["PAGE", "TICKET"]),
            "acknowledged_minutes": round(rng.uniform(0.5, 25.0), 2),
            "actionable": actionable})

    pages: dict[str, list] = {}
    for alert in alert_history:
        pages.setdefault(alert["slo_id"], []).append(alert["actionable"])
    for slo in slos:
        raised = pages.get(slo["slo_id"], [])
        if len(raised) < ALERT_FATIGUE_MIN_PAGES:
            continue
        if sum(raised) / len(raised) * 100.0 < ACTIONABLE_FLOOR_PCT:
            slo["synthetic_expected_flags"] = sorted(
                set(slo["synthetic_expected_flags"]) | {"NOISY_SLO"})

    organisation = {
        "name": "Northwind Platform Engineering",
        "standard": "Google SRE Workbook, 'Implementing SLOs' and 'Alerting on SLOs'; "
                    "Corporate error-budget policy.",
        "window_days": WINDOW_DAYS,
        "period_hours": PERIOD_HOURS,
        "alert_conditions": [
            {"condition_id": f"C{index + 1}", "long_window_hours": c[0],
             "short_window_hours": c[1], "burn_rate": c[2], "severity": c[3],
             "budget_consumed_at_threshold": c[4],
             "note": f"{c[2]}x over {c[0]} hours, confirmed by {c[1]} hours, which is "
                     f"{c[4] * 100:.0f} per cent of a {WINDOW_DAYS}-day budget."}
            for index, c in enumerate(ALERT_CONDITIONS)],
        "budget_policy": {
            "exhausted_consequences": ["FREEZE_FEATURE_RELEASES",
                                       "ALLOCATE_RELIABILITY_WORK",
                                       "REVERT_TO_LAST_KNOWN_GOOD"],
            "at_risk_threshold_pct": AT_RISK_THRESHOLD_PCT,
            "reliability_work_allocation_pct": 50.0,
            "silver_bullets_per_quarter": 1,
            "restoration_grounds": ["SLI_MEASUREMENT_BUG", "EXCLUDED_DEPENDENCY",
                                    "APPROVED_MAINTENANCE"],
            "note": "A freeze is a consequence of an exhausted budget, not a punishment, and it "
                    "lifts when the budget recovers.",
        },
        "paging_policy": {
            "deduplication_window_minutes": 30,
            "suppression_on_parent_incident": True,
            "max_pages_per_incident": 3,
            "acknowledgement_escalation_steps": ["PRIMARY", "SECONDARY", "INCIDENT_COMMANDER"],
            "required_roles_by_severity": {
                "SEV1": ["INCIDENT_COMMANDER", "COMMUNICATIONS_LEAD", "SUBJECT_MATTER_EXPERT"],
                "SEV2": ["INCIDENT_COMMANDER", "SUBJECT_MATTER_EXPERT"],
                "SEV3": ["SUBJECT_MATTER_EXPERT"],
                "SEV4": ["SUBJECT_MATTER_EXPERT"]},
            "alert_fatigue_actionable_floor_pct": ACTIONABLE_FLOOR_PCT,
            "alert_fatigue_min_pages": ALERT_FATIGUE_MIN_PAGES,
        },
        "measurement_gap_tolerance_minutes": MEASUREMENT_GAP_TOLERANCE_MINUTES,
        "as_of_utc": iso_utc(anchor),
        "notes": "Synthetic platform. Every service, engineer and incident is fictional.",
    }

    return {
        "organisation": organisation,
        "teams": teams,
        "services": services,
        "journeys": journeys,
        "on_call": engineers,
        "alert_history": alert_history,
        "slos": slos,
    }


def validate(body: dict[str, Any]) -> None:
    """Assert internal consistency: unique ids, FK integrity, acyclic dependencies."""
    slos = body["slos"]
    ids = {s["slo_id"] for s in slos}
    if len(ids) != len(slos):
        raise AssertionError("duplicate slo_id")
    services = {s["service_id"]: s for s in body["services"]}
    teams = {t["team"] for t in body["teams"]}
    order = {sid: index for index, sid in enumerate(services)}
    for service in body["services"]:
        if service["team"] not in teams:
            raise AssertionError(f"{service['service_id']}: unknown team")
        for dependency in service["dependencies"]:
            if dependency["service_id"] not in services:
                raise AssertionError(f"{service['service_id']}: unknown dependency")
            if order[dependency["service_id"]] >= order[service["service_id"]]:
                raise AssertionError(f"{service['service_id']}: the dependency graph has a cycle")
            if dependency["required_instances"] > dependency["instances"]:
                raise AssertionError(f"{service['service_id']}: more replicas required than exist")
    for slo in slos:
        sid = slo["slo_id"]
        if slo["service_id"] not in services:
            raise AssertionError(f"{sid}: unknown service")
        if slo["team"] not in teams:
            raise AssertionError(f"{sid}: unknown team")
        if not 0 < slo["objective"] < 1:
            raise AssertionError(f"{sid}: the objective is not a ratio")
        if slo["good_events"] > slo["valid_events"]:
            raise AssertionError(f"{sid}: more good events than valid ones")
        if slo["valid_events"] <= 0:
            raise AssertionError(f"{sid}: no valid events")
        for window in slo["alert_windows"]:
            if window["good_events"] > window["valid_events"]:
                raise AssertionError(f"{sid}: a window has more good events than valid ones")
            if window["valid_events"] <= 0:
                raise AssertionError(f"{sid}: a window has no valid events")
        hours = [w["window_hours"] for w in slo["alert_windows"]]
        if hours != sorted(hours) or len(set(hours)) != len(hours):
            raise AssertionError(f"{sid}: the alerting windows are not a sorted, distinct set")
    for journey in body["journeys"]:
        for member in journey["slo_ids"]:
            if member not in ids:
                raise AssertionError(f"{journey['journey_id']}: unknown slo {member}")
        total = sum(journey["request_share"].values())
        if journey["slo_ids"] and abs(total - 1.0) > 0.001:
            raise AssertionError(f"{journey['journey_id']}: the request shares do not sum to one")
    for engineer in body["on_call"]:
        if engineer["team"] not in teams:
            raise AssertionError(f"{engineer['engineer_id']}: unknown team")
        for shift in engineer["shifts"]:
            if shift["end_utc"] <= shift["start_utc"]:
                raise AssertionError(f"{engineer['engineer_id']}: a shift ends before it starts")
    for alert in body["alert_history"]:
        if alert["slo_id"] not in ids:
            raise AssertionError(f"{alert['alert_id']}: unknown slo")


def build_payload(count: int, seed: int, anchor: datetime) -> dict[str, Any]:
    body = generate(count, seed, anchor)
    validate(body)
    return {"metadata": {"dataset": "service_slos", "schema_version": SCHEMA_VERSION,
                         "record_count": len(body["slos"]), "seed": seed,
                         "anchor_utc": iso_utc(anchor), "window_days": WINDOW_DAYS,
                         "notes": "Synthetic service-level objectives. Event counts are integers; "
                                  "objectives and burn rates are ratios."},
            **body}


def summarize(payload: dict[str, Any]) -> list[str]:
    slos = payload["slos"]
    scenarios: dict[str, int] = {}
    flags: dict[str, int] = {}
    for slo in slos:
        scenarios[slo["synthetic_scenario"]] = scenarios.get(slo["synthetic_scenario"], 0) + 1
        for flag in slo["synthetic_expected_flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    events = sum(s["valid_events"] for s in slos)
    return [f"scenarios: {dict(sorted(scenarios.items()))}",
            f"expected flags: {dict(sorted(flags.items()))}",
            f"{len(slos)} SLOs over {len(payload['services'])} services, "
            f"{events:,} valid events, {len(payload['on_call'])} engineers, "
            f"{len(payload['alert_history'])} historical pages"]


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
