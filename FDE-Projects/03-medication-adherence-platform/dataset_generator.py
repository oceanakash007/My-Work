#!/usr/bin/env python3
"""
dataset_generator.py
====================

Generates ``patient_medication_schedules.json``: 500 synthetic medication
schedules for the Visual Pill Recognition & Medication Adherence Verification
Platform.

IMPORTANT -- synthetic data notice
----------------------------------
* No real patient data is used. Patients are identified only by pseudonymous
  IDs, with an age band and time zone; there are no names, dates of birth or
  addresses (HIPAA Safe Harbor style de-identification).
* Generic and brand drug names, strengths and dosing frequencies follow
  common outpatient geriatric regimens. The **physical pill appearance**
  (shape, colour, size, imprint) and the NDC-style product codes are
  **synthetic**. Labeler codes are in the reserved 99xxx range. Never use this
  file to identify a real medication.

Each record maps:
    patient_id, drug generic name, brand identifier, pill geometry (shape and
    dimensions), pill colour hex keys, strict dosage quantity, a 5-field cron
    frequency string, smart-pillbox compartment index, and primary/secondary
    caregiver emergency routing tokens.

Deterministic for a given ``--seed`` and ``--anchor-date``. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from typing import Any

DATASET_FILENAME = "patient_medication_schedules.json"
DEFAULT_COUNT = 500
DEFAULT_SEED = 7_310_2026
SCHEMA_VERSION = "1.4.0"

COLOR_HEX: dict[str, str] = {
    "WHITE": "#FFFFFF", "OFF_WHITE": "#F4F1E6", "YELLOW": "#F2D04B", "ORANGE": "#EE8E2C",
    "PINK": "#F2A7B6", "RED": "#C0392B", "BLUE": "#4F8FD6", "LIGHT_BLUE": "#A9CCEE",
    "GREEN": "#4CAF6A", "PURPLE": "#8E5CB5", "BROWN": "#8B5A2B", "PEACH": "#F7C59F",
    "GRAY": "#A7AEB4", "TAN": "#D2B48C", "LAVENDER": "#C9B6E4",
}

SHAPES_TABLET = ["ROUND", "OVAL", "OBLONG", "CAPSULE_SHAPED", "DIAMOND", "TRIANGLE", "PENTAGON", "HEXAGON"]

# generic, brand, strengths, unit, form, frequency key, instructions, high_alert, time_critical, class
DRUGS: list[dict[str, Any]] = [
    {"generic": "atorvastatin", "brand": "Lipitor", "strengths": [10, 20, 40, 80], "unit": "mg", "form": "TABLET",
     "freq": ["QHS", "QD_PM"], "instr": "May be taken with or without food.", "high_alert": False,
     "time_critical": False, "class": "HMG-CoA reductase inhibitor"},
    {"generic": "lisinopril", "brand": "Zestril", "strengths": [5, 10, 20, 40], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take at the same time each day.", "high_alert": False, "time_critical": False,
     "class": "ACE inhibitor"},
    {"generic": "metformin", "brand": "Glucophage", "strengths": [500, 850, 1000], "unit": "mg", "form": "TABLET",
     "freq": ["BID_MEALS"], "instr": "Take with meals to reduce GI upset.", "high_alert": False,
     "time_critical": False, "class": "Biguanide"},
    {"generic": "amlodipine", "brand": "Norvasc", "strengths": [2.5, 5, 10], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take at the same time each day.", "high_alert": False, "time_critical": False,
     "class": "Calcium channel blocker"},
    {"generic": "levothyroxine", "brand": "Synthroid", "strengths": [25, 50, 75, 88, 100, 112, 125], "unit": "mcg",
     "form": "TABLET", "freq": ["QD_EARLY"], "instr": "Empty stomach, 30-60 minutes before breakfast.",
     "high_alert": False, "time_critical": False, "class": "Thyroid hormone"},
    {"generic": "metoprolol tartrate", "brand": "Lopressor", "strengths": [25, 50, 100], "unit": "mg",
     "form": "TABLET", "freq": ["BID"], "instr": "Take with or immediately after meals.", "high_alert": False,
     "time_critical": False, "class": "Beta blocker"},
    {"generic": "omeprazole", "brand": "Prilosec", "strengths": [20, 40], "unit": "mg", "form": "CAPSULE",
     "freq": ["QD_EARLY"], "instr": "Take before breakfast; swallow whole.", "high_alert": False,
     "time_critical": False, "class": "Proton pump inhibitor"},
    {"generic": "losartan", "brand": "Cozaar", "strengths": [25, 50, 100], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take at the same time each day.", "high_alert": False, "time_critical": False,
     "class": "Angiotensin II receptor blocker"},
    {"generic": "warfarin", "brand": "Coumadin", "strengths": [1, 2, 2.5, 3, 5], "unit": "mg", "form": "TABLET",
     "freq": ["QD_PM"], "instr": "Same time each evening; keep vitamin K intake consistent.", "high_alert": True,
     "time_critical": False, "class": "Vitamin K antagonist (anticoagulant)"},
    {"generic": "apixaban", "brand": "Eliquis", "strengths": [2.5, 5], "unit": "mg", "form": "TABLET",
     "freq": ["BID"], "instr": "Do not skip doses.", "high_alert": True, "time_critical": False,
     "class": "Factor Xa inhibitor (anticoagulant)"},
    {"generic": "donepezil", "brand": "Aricept", "strengths": [5, 10], "unit": "mg", "form": "TABLET",
     "freq": ["QHS"], "instr": "Take at bedtime.", "high_alert": False, "time_critical": False,
     "class": "Acetylcholinesterase inhibitor"},
    {"generic": "furosemide", "brand": "Lasix", "strengths": [20, 40, 80], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take in the morning to avoid night-time urination.", "high_alert": False,
     "time_critical": False, "class": "Loop diuretic"},
    {"generic": "gabapentin", "brand": "Neurontin", "strengths": [100, 300, 400], "unit": "mg", "form": "CAPSULE",
     "freq": ["TID"], "instr": "Space doses evenly; do not stop abruptly.", "high_alert": False,
     "time_critical": False, "class": "Gabapentinoid"},
    {"generic": "sertraline", "brand": "Zoloft", "strengths": [25, 50, 100], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take at the same time each day.", "high_alert": False, "time_critical": False,
     "class": "SSRI"},
    {"generic": "clopidogrel", "brand": "Plavix", "strengths": [75], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Do not stop without consulting prescriber.", "high_alert": False,
     "time_critical": False, "class": "P2Y12 inhibitor (antiplatelet)"},
    {"generic": "tamsulosin", "brand": "Flomax", "strengths": [0.4], "unit": "mg", "form": "CAPSULE",
     "freq": ["QD_PM"], "instr": "30 minutes after the same meal each day.", "high_alert": False,
     "time_critical": False, "class": "Alpha-1 blocker"},
    {"generic": "carbidopa/levodopa", "brand": "Sinemet", "strengths": [100], "unit": "mg", "form": "TABLET",
     "freq": ["QID_PD"], "instr": "Time-critical Parkinson's medication: take on time, every time.",
     "high_alert": False, "time_critical": True, "class": "Dopamine precursor combination"},
    {"generic": "prednisone", "brand": "Deltasone", "strengths": [5, 10, 20], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take with food in the morning.", "high_alert": False, "time_critical": False,
     "class": "Corticosteroid"},
    {"generic": "allopurinol", "brand": "Zyloprim", "strengths": [100, 300], "unit": "mg", "form": "TABLET",
     "freq": ["QD_AM"], "instr": "Take after a meal with plenty of water.", "high_alert": False,
     "time_critical": False, "class": "Xanthine oxidase inhibitor"},
    {"generic": "pantoprazole", "brand": "Protonix", "strengths": [20, 40], "unit": "mg", "form": "TABLET",
     "freq": ["QD_EARLY"], "instr": "Take 30 minutes before breakfast; do not crush.", "high_alert": False,
     "time_critical": False, "class": "Proton pump inhibitor"},
    {"generic": "alendronate", "brand": "Fosamax", "strengths": [70], "unit": "mg", "form": "TABLET",
     "freq": ["WEEKLY_EARLY"], "instr": "Once weekly, upright, full glass of water, 30 min before food.",
     "high_alert": False, "time_critical": False, "class": "Bisphosphonate"},
    {"generic": "methotrexate", "brand": "Trexall", "strengths": [2.5], "unit": "mg", "form": "TABLET",
     "freq": ["WEEKLY_AM"], "instr": "ONCE WEEKLY only. Daily dosing can be fatal.", "high_alert": True,
     "time_critical": False, "class": "Antimetabolite (DMARD)"},
    {"generic": "hydrochlorothiazide", "brand": "Microzide", "strengths": [12.5, 25], "unit": "mg",
     "form": "TABLET", "freq": ["QD_AM"], "instr": "Take in the morning.", "high_alert": False,
     "time_critical": False, "class": "Thiazide diuretic"},
    {"generic": "cholecalciferol", "brand": "D3-Sun", "strengths": [1000, 2000], "unit": "IU", "form": "CAPSULE",
     "freq": ["QD_AM"], "instr": "Take with a meal containing fat.", "high_alert": False, "time_critical": False,
     "class": "Vitamin D supplement"},
]

# Frequency templates -> (cron builder, description, grace_before, grace_after)
FREQUENCIES: dict[str, dict[str, Any]] = {
    "QD_AM": {"desc": "Once daily, morning", "hours": [[8], [9], [7]], "dow": "*", "before": 30, "after": 90},
    "QD_EARLY": {"desc": "Once daily, before breakfast", "hours": [[6], [7]], "dow": "*", "before": 30, "after": 60},
    "QD_PM": {"desc": "Once daily, evening", "hours": [[18], [19], [20]], "dow": "*", "before": 30, "after": 90},
    "QHS": {"desc": "Once daily at bedtime", "hours": [[21], [22]], "dow": "*", "before": 30, "after": 90},
    "BID": {"desc": "Twice daily", "hours": [[8, 20], [9, 21], [7, 19]], "dow": "*", "before": 45, "after": 90},
    "BID_MEALS": {"desc": "Twice daily with breakfast and dinner", "hours": [[8, 18], [7, 19]], "dow": "*",
                  "before": 30, "after": 90},
    "TID": {"desc": "Three times daily", "hours": [[8, 14, 20], [7, 13, 21]], "dow": "*", "before": 45, "after": 90},
    "QID_PD": {"desc": "Four times daily (time-critical)", "hours": [[7, 11, 15, 19], [8, 12, 16, 20]], "dow": "*",
               "before": 15, "after": 15},
    "WEEKLY_EARLY": {"desc": "Once weekly, before breakfast", "hours": [[6], [7]], "dow": "WEEKDAY", "before": 60,
                     "after": 240},
    "WEEKLY_AM": {"desc": "Once weekly, morning", "hours": [[8], [9]], "dow": "WEEKDAY", "before": 60, "after": 240},
}

TIMEZONES = ["Asia/Kolkata", "America/New_York", "America/Chicago", "America/Los_Angeles", "Europe/London",
             "Europe/Madrid", "Australia/Melbourne", "America/Denver"]
AGE_BANDS = ["65-69", "70-74", "75-79", "80-84", "85-89", "90+"]
RELATIONSHIPS = ["DAUGHTER", "SON", "SPOUSE", "PROFESSIONAL_CAREGIVER", "NEIGHBOR", "NIECE", "NEPHEW",
                 "CARE_COORDINATOR"]
CHANNELS = ["SMS", "PUSH", "VOICE_CALL", "EMAIL"]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def token(prefix: str, *parts: str) -> str:
    return f"{prefix}_{hashlib.sha256('|'.join(parts).encode()).hexdigest()[:24]}"


def appearance_for(rng: random.Random, form: str, strength: float, salt: str) -> dict[str, Any]:
    """Synthetic but internally consistent appearance; larger strengths -> larger pills."""
    if form == "CAPSULE":
        shape = "CAPSULE"
        cap, body = rng.sample(list(COLOR_HEX), 2)
        colors = [{"name": cap, "hex": COLOR_HEX[cap], "region": "CAP"},
                  {"name": body, "hex": COLOR_HEX[body], "region": "BODY"}]
        length = round(rng.uniform(14.0, 23.3), 1)
        width = round(rng.uniform(5.3, 8.5), 1)
        thickness = width
        scored = False
        coating = "HARD_GELATIN"
    else:
        shape = rng.choice(SHAPES_TABLET)
        col = rng.choice(list(COLOR_HEX))
        colors = [{"name": col, "hex": COLOR_HEX[col], "region": "WHOLE"}]
        size_factor = min(1.6, 0.8 + (strength / 1000.0) if strength >= 100 else 0.8 + strength / 120.0)
        if shape in ("ROUND", "PENTAGON", "HEXAGON", "DIAMOND", "TRIANGLE"):
            length = round(rng.uniform(5.5, 8.5) * size_factor, 1)
            width = length
        else:
            length = round(rng.uniform(9.0, 14.0) * size_factor, 1)
            width = round(length * rng.uniform(0.42, 0.6), 1)
        thickness = round(rng.uniform(2.6, 5.4), 1)
        scored = rng.random() < 0.35
        coating = rng.choice(["FILM_COATED", "UNCOATED", "SUGAR_COATED", "ENTERIC_COATED"])
    imprint = f"{salt[:2].upper()}{rng.randint(10, 999)}"
    return {
        "shape": shape,
        "colors": colors,
        "length_mm": length,
        "width_mm": width,
        "thickness_mm": thickness,
        "imprint": imprint,
        "scored": scored,
        "coating": coating,
        "appearance_is_synthetic": True,
    }


def build_cron(rng: random.Random, freq_key: str) -> tuple[str, str]:
    spec = FREQUENCIES[freq_key]
    hours = rng.choice(spec["hours"])
    minute = rng.choice([0, 0, 0, 15, 30])
    dow = str(rng.randint(0, 6)) if spec["dow"] == "WEEKDAY" else "*"
    cron = f"{minute} {','.join(str(h) for h in hours)} * * {dow}"
    return cron, spec["desc"]


def generate(count: int, seed: int, anchor: date) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    patient_idx = 0
    used_ndc: set[str] = set()
    used_devices: set[str] = set()
    product_appearance: dict[tuple[str, float], dict[str, Any]] = {}
    product_ndc: dict[tuple[str, float], str] = {}

    while len(records) < count:
        patient_idx += 1
        patient_id = f"PT-{hashlib.sha256(f'{seed}:{patient_idx}'.encode()).hexdigest()[:10].upper()}"
        tz = rng.choice(TIMEZONES)
        age_band = rng.choices(AGE_BANDS, weights=[18, 22, 22, 18, 12, 8], k=1)[0]
        device_id = f"PBX-{rng.randint(100000, 999999)}"
        while device_id in used_devices:
            device_id = f"PBX-{rng.randint(100000, 999999)}"
        used_devices.add(device_id)
        n_meds = min(rng.randint(2, 7), count - len(records))
        drugs = rng.sample(DRUGS, n_meds)
        # Clinical sanity: never two anticoagulants together; never two PPIs together.
        anticoag = [d for d in drugs if d["generic"] in ("warfarin", "apixaban")]
        if len(anticoag) > 1:
            drugs.remove(anticoag[1])
        ppis = [d for d in drugs if d["generic"] in ("omeprazole", "pantoprazole")]
        if len(ppis) > 1:
            drugs.remove(ppis[1])

        caregivers = []
        for order in (1, 2):
            cg_id = f"CG-{hashlib.sha256(f'{patient_id}:{order}'.encode()).hexdigest()[:8].upper()}"
            channel = rng.choice(CHANNELS[:3]) if order == 1 else rng.choice(CHANNELS)
            caregivers.append({
                "caregiver_id": cg_id,
                "priority_order": order,
                "relationship": rng.choice(RELATIONSHIPS),
                "channel": channel,
                "routing_token": token(f"rt_{channel.lower()}", patient_id, cg_id, channel),
                "fallback_channel": "VOICE_CALL" if channel != "VOICE_CALL" else "SMS",
                "fallback_routing_token": token("rt_fallback", patient_id, cg_id),
                "timezone": tz if rng.random() < 0.7 else rng.choice(TIMEZONES),
            })
        care_team_token = token("rt_careteam", patient_id, device_id)

        for slot, drug in enumerate(drugs, start=1):
            strength = rng.choice(drug["strengths"])
            key = (drug["generic"], float(strength))
            if key not in product_appearance:
                product_appearance[key] = appearance_for(rng, drug["form"], float(strength), drug["generic"])
                while True:
                    ndc = f"99{rng.randint(100, 999)}-{rng.randint(1000, 9999)}-{rng.randint(10, 99)}"
                    if ndc not in used_ndc:
                        used_ndc.add(ndc)
                        break
                product_ndc[key] = ndc
            freq_key = rng.choice(drug["freq"])
            cron, freq_desc = build_cron(rng, freq_key)
            spec = FREQUENCIES[freq_key]

            # Strict dosage: whole tablets normally; half tablets only if scored.
            appearance = product_appearance[key]
            qty_options = [1, 1, 1, 2]
            if appearance["scored"] and drug["form"] == "TABLET":
                qty_options.append(0.5)
            if drug["generic"] in ("methotrexate",):
                qty_options = [3, 4, 6]   # 7.5 / 10 / 15 mg weekly
            if drug["generic"] in ("carbidopa/levodopa",):
                qty_options = [1, 1, 2]
            qty = rng.choice(qty_options)
            dose_amount = round(qty * float(strength), 3)
            start = anchor - timedelta(days=rng.randint(10, 900))
            end = None if rng.random() < 0.85 else anchor + timedelta(days=rng.randint(-20, 120))
            active = end is None or end >= anchor
            grace_before = spec["before"]
            grace_after = spec["after"]
            if drug["high_alert"]:
                grace_after = min(grace_after, 60)
            pills_on_hand = rng.randint(0, 90)

            records.append({
                "schedule_id": f"SCH-{len(records) + 1:05d}",
                "patient_id": patient_id,
                "patient_profile": {"age_band": age_band, "timezone": tz, "consent_telemetry": True,
                                    "consent_caregiver_sharing": True},
                "medication": {
                    "generic_name": drug["generic"],
                    "brand_name": drug["brand"],
                    "therapeutic_class": drug["class"],
                    "ndc_synthetic": product_ndc[key],
                    "strength": strength,
                    "strength_unit": drug["unit"],
                    "dosage_form": drug["form"],
                    "high_alert": drug["high_alert"],
                    "time_critical": drug["time_critical"],
                    "administration_instructions": drug["instr"],
                },
                "pill_appearance": appearance,
                "dosage": {
                    "quantity_per_dose": qty,
                    "dose_amount": dose_amount,
                    "dose_unit": drug["unit"],
                    "max_doses_per_day": len(cron.split()[1].split(",")),
                },
                "frequency": {
                    "cron": cron,
                    "code": freq_key,
                    "description": freq_desc,
                    "timezone": tz,
                },
                "verification_window": {
                    "grace_before_minutes": grace_before,
                    "grace_after_minutes": grace_after,
                },
                "pillbox": {
                    "device_id": device_id,
                    "compartment_index": slot,
                    "compartment_capacity": 90 if drug["form"] == "TABLET" else 60,
                    "pills_remaining": pills_on_hand,
                    "refill_threshold": 7 * len(cron.split()[1].split(",")) * (1 if qty < 1 else int(qty)),
                },
                "caregiver_routing": {
                    "primary": caregivers[0],
                    "secondary": caregivers[1],
                    "care_team_routing_token": care_team_token,
                    "escalation_policy": {
                        "level_1_notify": "PRIMARY",
                        "level_2_after_minutes": 15 if (drug["high_alert"] or drug["time_critical"]) else 30,
                        "level_2_notify": "SECONDARY",
                        "level_3_after_minutes": 45 if (drug["high_alert"] or drug["time_critical"]) else 90,
                        "level_3_notify": "CARE_TEAM",
                    },
                },
                "prescriber_id": f"NPI-SYN-{rng.randint(1000000, 9999999)}",
                "start_date": start.isoformat(),
                "end_date": end.isoformat() if end else None,
                "active": active,
                "created_at": iso_utc(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc)),
            })
    return records[:count]


def validate(records: list[dict[str, Any]]) -> None:
    ids = set()
    slots: dict[tuple[str, int], str] = {}
    for r in records:
        if r["schedule_id"] in ids:
            raise AssertionError(f"duplicate schedule {r['schedule_id']}")
        ids.add(r["schedule_id"])
        key = (r["pillbox"]["device_id"], r["pillbox"]["compartment_index"])
        if key in slots:
            raise AssertionError(f"compartment collision {key}")
        slots[key] = r["schedule_id"]
        fields = r["frequency"]["cron"].split()
        if len(fields) != 5:
            raise AssertionError(f"bad cron {r['frequency']['cron']}")
        q = r["dosage"]["quantity_per_dose"]
        if q <= 0 or (q % 1 != 0 and not r["pill_appearance"]["scored"]):
            raise AssertionError(f"{r['schedule_id']}: fractional dose on unscored tablet")
        for c in r["pill_appearance"]["colors"]:
            h = c["hex"]
            if len(h) != 7 or not h.startswith("#"):
                raise AssertionError(f"bad hex {h}")


def write_atomic(path: str, payload: dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".meds-", suffix=".json", dir=directory)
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


def build_payload(count: int, seed: int, anchor: date) -> dict[str, Any]:
    records = generate(count, seed, anchor)
    validate(records)
    return {
        "metadata": {
            "dataset": "patient_medication_schedules",
            "schema_version": SCHEMA_VERSION,
            "record_count": len(records),
            "patient_count": len({r["patient_id"] for r in records}),
            "seed": seed,
            "anchor_date": anchor.isoformat(),
            "synthetic_data_notice": ("Synthetic, de-identified data. Pill appearances and NDC codes are "
                                      "fictional and must not be used to identify real medications."),
            "color_palette": COLOR_HEX,
        },
        "schedules": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic patient medication schedules.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", default=DATASET_FILENAME)
    parser.add_argument("--anchor-date", default=None, help="ISO date (default: today UTC)")
    args = parser.parse_args(argv)
    anchor = date.fromisoformat(args.anchor_date) if args.anchor_date else datetime.now(timezone.utc).date()
    payload = build_payload(args.count, args.seed, anchor)
    write_atomic(args.output, payload)
    recs = payload["schedules"]
    print(f"Wrote {len(recs)} schedules for {payload['metadata']['patient_count']} patients to {args.output}")
    print(f"  active: {sum(r['active'] for r in recs)}  high-alert: "
          f"{sum(r['medication']['high_alert'] for r in recs)}  time-critical: "
          f"{sum(r['medication']['time_critical'] for r in recs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
