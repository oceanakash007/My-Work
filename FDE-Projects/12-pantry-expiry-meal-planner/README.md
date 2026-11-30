# Pantry Expiry & Meal Planner

A FastAPI + Pydantic v2 microservice that cuts household food waste. It works out the *real* expiry of every item in the kitchen, tells you what to do about food that is about to go off, and builds a meal plan that uses the soonest-expiring food first.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `household_pantry_inventory.json`: a 45-ingredient catalog, 40 recipes, and 500 pantry lots across 60 households. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Expiry engine

```
effective_expiry = printed_date                                        (PRINTED_DATE)
                 → min(printed_date, opened_at + opened_shelf_days)    (OPENED_SHELF_LIFE)
                 → frozen_at + frozen_shelf_days if in FREEZER         (FREEZER_LIFE)
```

| Status | Rule | Default action |
|---|---|---|
| `PAST_USE_BY_DISCARD` | A USE_BY item past its date. This is a **safety** limit. | `DISCARD` |
| `PAST_BEST_BEFORE` | A BEST_BEFORE item past its date. This is a **quality** limit. | `CHECK_QUALITY` for shelf-stable goods within 30 days; otherwise `DISCARD` |
| `EXPIRES_TODAY` | 0 days left | `FREEZE_NOW` if freezable, else `COOK_TODAY` |
| `USE_SOON` | 2 days left or fewer | `FREEZE_NOW` (freezable, 1 day or less), `DONATE_SEALED` (unopened best-before, 1–4 days left), else `PLAN_INTO_MEAL` |
| `FROZEN` | In the freezer and still within freezer life | Excluded from expiring lists |
| `FRESH` | Anything else | `NO_ACTION` |

The value at risk is `price_paid × remaining / pack_size`, in exact `Decimal` arithmetic.

## 2. Rescue-first meal planner

```
for each day d, for each meal slot (breakfast/lunch/dinner by meals_per_day):
    for each recipe that passes diet tags, allergen exclusions and max prep time:
        scale ingredient quantities to the requested servings (pieces rounded up)
        allocate household lots FEFO: soonest effective expiry first, only lots still usable on day d
        rescue += Σ urgency(lot) × fraction_of_need, where urgency = 10 / (1 + days_left) for ≤ 7 days
        value  += value of allocated food
        shop   += cost of required ingredients still missing (optional ones are never bought)
        score   = 10·rescue + value − 0.8·shop − 40·times_already_used − calorie_penalty
    commit the best recipe: deduct the allocated quantities, add missing items to the shopping list
```

Guarantees:

* Food is never scheduled after the day it can safely be cooked. USE_BY is a hard stop; shelf-stable BEST_BEFORE goods get a 30-day grace period.
* Repeated recipes are penalised, so a plan doesn't serve the same meal every day.
* The shopping list is rounded up to whole packs, with a "needed by" date.
* The response reports `value_rescued`, `value_still_at_risk`, `waste_reduction_pct`, and a suggestion (freeze, donate or cook) for every leftover item at risk.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot if missing
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `PANTRY_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-pantry-key-change-me"]` | A JSON list. Replace it before deploying. |
| `USE_SOON_DAYS` | `2` | |
| `DONATE_MIN_DAYS_LEFT` / `DONATE_MAX_DAYS_LEFT` | `1` / `4` | Food banks need lead time |
| `BEST_BEFORE_GRACE_DAYS` | `30` | Shelf-stable goods only |
| `MAX_PLAN_DAYS` | `7` | |
| `SHOPPING_COST_WEIGHT` / `REPEAT_PENALTY` | `0.8` / `40` | Planner tuning |

### Examples

```bash
KEY="X-API-Key: dev-pantry-key-change-me"
curl -s -H "$KEY" "http://localhost:8000/api/v1/pantry/expiring?household_id=HH-XXXXXXXX&within_days=3&sort_by=value"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/meals/plan -d '{
  "plan_id": "a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d",
  "household_id": "HH-XXXXXXXX",
  "days": 4, "meals_per_day": 2, "servings": 2,
  "dietary_restrictions": ["VEGETARIAN"],
  "exclude_allergens": ["PEANUT"],
  "max_prep_minutes": 40
}'
```

---

## 4. Data lifecycle

* **Pantry lots** are created from receipt scans or barcode taps and updated as food is used. A lot is archived once its quantity reaches zero, or once it is discarded and the waste has been logged for the household's waste-reduction stats.
* **Recipes and the ingredient catalog** are versioned content. Shelf-life figures should follow published guidance, such as the USDA FoodKeeper or national food-standards agencies.
* **Privacy.** Purchase history reveals diet, religion and health. Keep household IDs pseudonymous, and allow export and deletion on request (GDPR Art. 15/17).

## 5. Production hardening

* Store lots in PostgreSQL with an index on `(household_id, effective_expiry)`. Run a nightly job that re-computes effective expiry and pushes `EXPIRES_TODAY` and `FREEZE_NOW` notifications.
* For larger catalogs, replace the greedy planner with an integer program (for example OR-Tools CP-SAT) that maximises rescued value under shopping-budget and nutrition constraints. Keep the greedy plan as the fast fallback.
* Allergen exclusion is a safety feature. Recipe allergen tags are derived automatically from their non-optional ingredients and should be reviewed by a human before content is published.
