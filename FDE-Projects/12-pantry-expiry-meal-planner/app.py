"""
app.py -- Pantry Expiry & Meal Planner
======================================

FastAPI + Pydantic v2 microservice that cuts household food waste.

* **Expiry engine.** Computes each stock lot's *effective* expiry from the
  printed date, opened shelf life (an opened carton of milk lasts days, not
  weeks) and freezer time. It separates USE_BY (safety: discard) from
  BEST_BEFORE (quality: check before use), values the food at risk, and
  recommends an action: cook today, freeze now, donate sealed, plan into a
  meal, or discard.
* **Rescue-first meal planner.** Builds a multi-day plan that prefers recipes
  using the soonest-expiring stock. It allocates lots First-Expired-First-Out
  (FEFO), never schedules an ingredient after its expiry, respects dietary
  restrictions, allergens and prep time, and produces a pack-rounded shopping
  list plus a report of what is still at risk.

Endpoints
---------
GET  /api/v1/pantry/expiring    Items expiring within a window, with status, action and value at risk.
POST /api/v1/meals/plan         Rescue-optimised meal plan, shopping list and waste metrics.
GET  /health                    Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-pantry-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``PANTRY_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PANTRY_", env_file=".env", extra="ignore")

    app_version: str = "1.0.0"
    log_level: str = "INFO"
    auto_generate_dataset: bool = True
    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: [DEV_API_KEY])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    idempotency_cache_size: int = Field(default=50_000, ge=100)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def money(value: Decimal) -> Decimal:
    """Round half-up to the cent (banking-style display rounding)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def require_aware(value: datetime | None, label: str) -> datetime | None:
    """Reject naive timestamps; normalise aware ones to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError(f"{label} must include a timezone offset")
    return value.astimezone(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class PageMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


def paginate(rows: list[Any], page: int, page_size: int) -> tuple[list[Any], PageMeta]:
    total = len(rows)
    start = (page - 1) * page_size
    meta = PageMeta(page=page, page_size=page_size, total_items=total,
                    total_pages=math.ceil(total / page_size) if total else 0,
                    has_next=start + page_size < total, has_previous=page > 1 and total > 0)
    return rows[start:start + page_size], meta


def api_error(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code, detail={"code": code, "message": message, "details": details})


class RateLimiter:
    """Fixed-window, per-credential limiter (in-process; use Redis INCR+EXPIRE across replicas)."""

    def __init__(self) -> None:
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            current, count = self._windows.get(key, (window, 0))
            if current != window:
                current, count = window, 0
            count += 1
            self._windows[key] = (current, count)
            if len(self._windows) > 50_000:
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window}
        if count > settings.rate_limit_per_minute:
            raise api_error(429, "RATE_LIMITED", "Too many requests; retry in the next minute.")


rate_limiter = RateLimiter()


class IdempotencyCache:
    """Bounded LRU of idempotency key -> response model."""

    def __init__(self) -> None:
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > settings.idempotency_cache_size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    """Constant-time API-key check plus rate limiting; returns a pseudonymous actor id."""
    if settings.require_api_key:
        if not x_api_key:
            raise api_error(401, "API_KEY_MISSING", "X-API-Key header is required.")
        if not any(hmac.compare_digest(x_api_key, key) for key in settings.api_keys):
            raise api_error(401, "API_KEY_INVALID", "API key is not recognised.")
    identity = x_api_key or (request.client.host if request.client else "anonymous")
    actor = "key:" + hashlib.sha256(identity.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


def configure_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    return logging.getLogger(name)


def load_dataset(path: Path) -> dict[str, Any]:
    """Load the JSON dataset, generating it with dataset_generator.py on first boot if allowed."""
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py first")
        logging.getLogger("bootstrap").warning("Dataset %s missing -- generating it now", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0))
        dataset_generator.write_atomic(str(path), payload)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def parse_rows(model: type[BaseModel], raw: dict[str, Any], key: str) -> list[Any]:
    """Validate every record with Pydantic; refuse to boot on any invalid row."""
    if key not in raw or not isinstance(raw[key], list):
        raise ValueError(f"dataset is missing the '{key}' array")
    rows, errors = [], []
    for index, record in enumerate(raw[key]):
        try:
            rows.append(model.model_validate(record))
        except ValidationError as exc:
            first = exc.errors()[0]
            errors.append(f"{key}[{index}] {list(first.get('loc', []))}: {first.get('msg')}")
    if errors:
        raise ValueError(f"{len(errors)} invalid {key} record(s); first: {errors[:3]}")
    return rows


def _error_response(request: Request, status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"),
                        headers={"Cache-Control": "no-store"})


def install_infra(application: FastAPI) -> None:
    """CORS, request-id/timing/security-header middleware and the uniform error envelope."""
    application.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                               allow_headers=["*"], expose_headers=["X-Request-ID", "X-Process-Time-Ms"])
    access_log = logging.getLogger("access")

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        access_log.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code,
                        elapsed, request_id)
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            return _error_response(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                                   exc.detail.get("message", "Request failed."), exc.detail.get("details"))
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return _error_response(request, exc.status_code, code, str(exc.detail))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return _error_response(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("errors").exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
        return _error_response(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")

    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logging.getLogger("security").warning("Default development API key is active -- set PANTRY_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Pantry Expiry & Meal Planner"
    dataset_path: Path = BASE_DIR / "household_pantry_inventory.json"
    use_soon_days: int = Field(default=2, ge=0, le=14)
    donate_min_days_left: int = Field(default=1, ge=0)
    donate_max_days_left: int = Field(default=4, ge=1)
    best_before_grace_days: int = Field(default=30, ge=0, le=365,
                                        description="Shelf-stable items past best-before stay usable this long")
    max_plan_days: int = Field(default=7, ge=1, le=14)
    shopping_cost_weight: float = Field(default=0.8, ge=0, le=5)
    repeat_penalty: float = Field(default=40.0, ge=0)


settings = Settings()
logger = configure_logging("pantry")
SHELF_STABLE = {"PANTRY_STAPLE", "FROZEN"}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class DateType(str, Enum):
    USE_BY = "USE_BY"
    BEST_BEFORE = "BEST_BEFORE"


class Storage(str, Enum):
    FRIDGE = "FRIDGE"
    FREEZER = "FREEZER"
    PANTRY = "PANTRY"


class MealType(str, Enum):
    BREAKFAST = "BREAKFAST"
    LUNCH = "LUNCH"
    DINNER = "DINNER"


class Ingredient(StrictModel):
    ingredient: str = Field(pattern=r"^[a-z_]+$")
    name: str
    unit: Literal["g", "ml", "pcs"]
    category: str
    default_storage: Storage
    sealed_shelf_days: int = Field(ge=0)
    opened_shelf_days: int = Field(ge=0)
    date_type: DateType
    freezable: bool
    frozen_shelf_days: int | None = Field(default=None, ge=1)
    thawed_shelf_days: int = Field(ge=0)
    allergens: list[str]
    price_per_unit: Decimal = Field(ge=0)
    kcal_per_unit: float = Field(ge=0)
    typical_pack_size: float = Field(gt=0)


class RecipeIngredient(StrictModel):
    ingredient: str
    quantity: float = Field(gt=0)
    optional: bool


class Recipe(StrictModel):
    recipe_id: str = Field(pattern=r"^RCP-\d{3}$")
    name: str
    meal_type: MealType
    servings: int = Field(ge=1, le=20)
    prep_minutes: int = Field(ge=1, le=600)
    diet_tags: list[str]
    allergens: list[str]
    kcal_per_serving: int = Field(ge=0)
    ingredients: list[RecipeIngredient] = Field(min_length=1)


class PantryItem(StrictModel):
    item_id: str = Field(pattern=r"^PI-\d{5}$")
    household_id: str
    ingredient: str
    display_name: str
    brand: str
    quantity: float = Field(gt=0)
    unit: Literal["g", "ml", "pcs"]
    storage: Storage
    purchased_at: date
    opened_at: date | None
    frozen_at: date | None
    printed_date: date
    date_type: DateType
    price_paid: Decimal = Field(ge=0)
    pack_size: float = Field(gt=0)

    @model_validator(mode="after")
    def _dates(self) -> "PantryItem":
        if self.opened_at and self.opened_at < self.purchased_at:
            raise ValueError(f"{self.item_id}: opened before purchase")
        return self


class ItemStatus(str, Enum):
    FRESH = "FRESH"
    USE_SOON = "USE_SOON"
    EXPIRES_TODAY = "EXPIRES_TODAY"
    PAST_BEST_BEFORE = "PAST_BEST_BEFORE"
    PAST_USE_BY_DISCARD = "PAST_USE_BY_DISCARD"
    FROZEN = "FROZEN"


class ItemAction(str, Enum):
    DISCARD = "DISCARD"
    COOK_TODAY = "COOK_TODAY"
    FREEZE_NOW = "FREEZE_NOW"
    DONATE_SEALED = "DONATE_SEALED"
    CHECK_QUALITY = "CHECK_QUALITY"
    PLAN_INTO_MEAL = "PLAN_INTO_MEAL"
    NO_ACTION = "NO_ACTION"


class ExpiryView(BaseModel):
    item_id: str
    household_id: str
    ingredient: str
    display_name: str
    category: str
    quantity: float
    unit: str
    storage: Storage
    date_type: DateType
    printed_date: date
    effective_expiry: date
    expiry_basis: Literal["PRINTED_DATE", "OPENED_SHELF_LIFE", "FREEZER_LIFE"]
    days_left: int
    status: ItemStatus
    recommended_action: ItemAction
    value_at_risk: Decimal


class ExpiringPage(BaseModel):
    as_of: date
    data: list[ExpiryView]
    pagination: PageMeta
    totals: dict[str, Any]


class PlanRequest(StrictModel):
    plan_id: uuid.UUID
    household_id: str = Field(min_length=3, max_length=40)
    start_date: date | None = None
    days: int = Field(default=3, ge=1, le=14)
    meals_per_day: Literal[1, 2, 3] = 2
    servings: int = Field(default=2, ge=1, le=12)
    dietary_restrictions: list[Literal["VEGETARIAN", "VEGAN", "GLUTEN_FREE", "DAIRY_FREE"]] = Field(default_factory=list)
    exclude_allergens: list[str] = Field(default_factory=list, max_length=14)
    max_prep_minutes: int | None = Field(default=None, ge=5, le=600)
    calorie_target_per_serving: int | None = Field(default=None, ge=100, le=2500)

    @field_validator("exclude_allergens")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return sorted({a.strip().upper() for a in v if a.strip()})


class LotUse(BaseModel):
    item_id: str
    ingredient: str
    quantity: float
    unit: str
    effective_expiry: date
    days_left_on_meal_day: int
    value: Decimal


class PlannedMeal(BaseModel):
    date: date
    meal_type: MealType
    recipe_id: str
    recipe_name: str
    servings: int
    prep_minutes: int
    kcal_per_serving: int
    rescue_score: float
    uses_from_pantry: list[LotUse]
    missing_ingredients: list[dict[str, Any]]


class ShoppingLine(BaseModel):
    ingredient: str
    name: str
    quantity_needed: float
    unit: str
    packs_to_buy: int
    pack_size: float
    estimated_cost: Decimal
    needed_by: date


class AtRiskItem(BaseModel):
    item_id: str
    display_name: str
    remaining_quantity: float
    unit: str
    effective_expiry: date
    value: Decimal
    suggestion: ItemAction


class PlanResponse(BaseModel):
    plan_id: uuid.UUID
    idempotent_replay: bool
    household_id: str
    start_date: date
    meals: list[PlannedMeal]
    unfilled_slots: list[dict[str, Any]]
    shopping_list: list[ShoppingLine]
    shopping_total: Decimal
    value_rescued: Decimal
    value_still_at_risk: Decimal
    items_rescued: int
    items_still_at_risk: list[AtRiskItem]
    waste_reduction_pct: float


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
class PantryStore:
    def __init__(self, ingredients: list[Ingredient], recipes: list[Recipe], items: list[PantryItem],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.ingredients = {i.ingredient: i for i in ingredients}
        self.recipes = {r.recipe_id: r for r in recipes}
        self.items: dict[str, PantryItem] = {}
        self.by_household: dict[str, list[str]] = defaultdict(list)
        self.lock = threading.RLock()
        for r in recipes:
            for ing in r.ingredients:
                if ing.ingredient not in self.ingredients:
                    raise ValueError(f"{r.recipe_id}: unknown ingredient {ing.ingredient}")
        for it in items:
            if it.item_id in self.items:
                raise ValueError(f"duplicate item {it.item_id}")
            ing = self.ingredients.get(it.ingredient)
            if ing is None:
                raise ValueError(f"{it.item_id}: unknown ingredient {it.ingredient}")
            if ing.unit != it.unit:
                raise ValueError(f"{it.item_id}: unit {it.unit} does not match catalog unit {ing.unit}")
            self.items[it.item_id] = it
            self.by_household[it.household_id].append(it.item_id)


def effective_expiry(item: PantryItem, ing: Ingredient) -> tuple[date, str]:
    if item.storage == Storage.FREEZER and item.frozen_at and ing.frozen_shelf_days:
        return item.frozen_at + timedelta(days=ing.frozen_shelf_days), "FREEZER_LIFE"
    expiry, basis = item.printed_date, "PRINTED_DATE"
    if item.opened_at:
        opened_limit = item.opened_at + timedelta(days=ing.opened_shelf_days)
        if opened_limit < expiry:
            expiry, basis = opened_limit, "OPENED_SHELF_LIFE"
    return expiry, basis


def usable_until(item: PantryItem, ing: Ingredient) -> date:
    """Last day the lot may be cooked: USE_BY is a hard stop; shelf-stable BEST_BEFORE gets a grace period."""
    expiry, _ = effective_expiry(item, ing)
    if item.date_type == DateType.BEST_BEFORE and ing.category in SHELF_STABLE:
        return expiry + timedelta(days=settings.best_before_grace_days)
    return expiry


def lot_value(item: PantryItem, qty: float | None = None) -> Decimal:
    q = item.quantity if qty is None else qty
    return money(item.price_paid * Decimal(str(round(q / item.pack_size, 6))))


def assess(item: PantryItem, ing: Ingredient, today: date) -> ExpiryView:
    expiry, basis = effective_expiry(item, ing)
    days_left = (expiry - today).days
    frozen = item.storage == Storage.FREEZER and item.frozen_at is not None
    if frozen and days_left >= 0:
        status, action = ItemStatus.FROZEN, ItemAction.NO_ACTION
    elif days_left < 0 and item.date_type == DateType.USE_BY:
        status, action = ItemStatus.PAST_USE_BY_DISCARD, ItemAction.DISCARD
    elif days_left < 0:
        status = ItemStatus.PAST_BEST_BEFORE
        action = ItemAction.CHECK_QUALITY if (ing.category in SHELF_STABLE and
                                              -days_left <= settings.best_before_grace_days) else ItemAction.DISCARD
    elif days_left == 0:
        status = ItemStatus.EXPIRES_TODAY
        action = ItemAction.FREEZE_NOW if ing.freezable else ItemAction.COOK_TODAY
    elif days_left <= settings.use_soon_days:
        status = ItemStatus.USE_SOON
        if ing.freezable and days_left <= 1:
            action = ItemAction.FREEZE_NOW
        elif item.opened_at is None and item.date_type == DateType.BEST_BEFORE and \
                settings.donate_min_days_left <= days_left <= settings.donate_max_days_left:
            action = ItemAction.DONATE_SEALED
        else:
            action = ItemAction.PLAN_INTO_MEAL
    else:
        status, action = ItemStatus.FRESH, ItemAction.NO_ACTION
    return ExpiryView(item_id=item.item_id, household_id=item.household_id, ingredient=item.ingredient,
                      display_name=item.display_name, category=ing.category, quantity=item.quantity, unit=item.unit,
                      storage=item.storage, date_type=item.date_type, printed_date=item.printed_date,
                      effective_expiry=expiry, expiry_basis=basis, days_left=days_left,  # type: ignore[arg-type]
                      status=status, recommended_action=action, value_at_risk=lot_value(item))


def slot_types(meals_per_day: int) -> list[MealType]:
    return {1: [MealType.DINNER], 2: [MealType.LUNCH, MealType.DINNER],
            3: [MealType.BREAKFAST, MealType.LUNCH, MealType.DINNER]}[meals_per_day]


def plan_meals(store: PantryStore, req: PlanRequest, today: date) -> PlanResponse:
    start = req.start_date or today
    lots = []
    for iid in store.by_household[req.household_id]:
        it = store.items[iid]
        ing = store.ingredients[it.ingredient]
        view = assess(it, ing, start)
        if view.status == ItemStatus.PAST_USE_BY_DISCARD or view.recommended_action == ItemAction.DISCARD:
            continue
        lots.append({"item": it, "ing": ing, "remaining": it.quantity, "expiry": view.effective_expiry,
                     "usable_until": usable_until(it, ing), "used": 0.0})
    horizon_end = start + timedelta(days=req.days - 1)
    at_risk_initial = [l for l in lots if l["expiry"] <= horizon_end + timedelta(days=1)
                       and not (l["item"].storage == Storage.FREEZER and l["item"].frozen_at)]
    initial_risk_value = sum((lot_value(l["item"]) for l in at_risk_initial), Decimal("0"))

    restrictions = set(req.dietary_restrictions)
    candidates = [r for r in store.recipes.values()
                  if restrictions.issubset(set(r.diet_tags))
                  and not (set(req.exclude_allergens) & set(r.allergens))
                  and (req.max_prep_minutes is None or r.prep_minutes <= req.max_prep_minutes)]
    meals: list[PlannedMeal] = []
    unfilled: list[dict[str, Any]] = []
    used_recipes: dict[str, int] = defaultdict(int)
    shopping: dict[str, dict[str, Any]] = {}

    for d in range(req.days):
        day = start + timedelta(days=d)
        for meal_type in slot_types(req.meals_per_day):
            best = None
            for recipe in (r for r in candidates if r.meal_type == meal_type):
                scale = req.servings / recipe.servings
                rescue = 0.0
                value = Decimal("0")
                shop_cost = Decimal("0")
                allocations: list[tuple[dict[str, Any], float]] = []
                missing: list[dict[str, Any]] = []
                for ri in recipe.ingredients:
                    ing = store.ingredients[ri.ingredient]
                    need = ri.quantity * scale
                    if ing.unit == "pcs":
                        need = math.ceil(need - 1e-9)
                    pool = sorted((l for l in lots if l["item"].ingredient == ri.ingredient and l["remaining"] > 1e-9
                                   and l["usable_until"] >= day), key=lambda l: (l["expiry"], l["item"].item_id))
                    for lot in pool:
                        if need <= 1e-9:
                            break
                        take = min(lot["remaining"], need)
                        days_left = (lot["expiry"] - day).days
                        urgency = 10.0 / (1 + max(0, days_left)) if days_left <= 7 else 0.2
                        rescue += urgency * (take / max(ri.quantity * scale, 1e-9))
                        value += lot_value(lot["item"], take)
                        allocations.append((lot, take))
                        need -= take
                    if need > 1e-9 and not ri.optional:
                        shop_cost += Decimal(str(round(need, 4))) * ing.price_per_unit
                        missing.append({"ingredient": ri.ingredient, "quantity": round(need, 2), "unit": ing.unit})
                calorie_penalty = 0.0
                if req.calorie_target_per_serving:
                    deviation = abs(recipe.kcal_per_serving - req.calorie_target_per_serving) / req.calorie_target_per_serving
                    calorie_penalty = max(0.0, deviation - 0.2) * 30
                score = (rescue * 10 + float(value) - float(shop_cost) * settings.shopping_cost_weight
                         - used_recipes[recipe.recipe_id] * settings.repeat_penalty - calorie_penalty)
                if best is None or score > best[0]:
                    best = (score, recipe, allocations, missing, rescue)
            if best is None:
                unfilled.append({"date": day.isoformat(), "meal_type": meal_type.value,
                                 "reason": "NO_RECIPE_MATCHES_CONSTRAINTS"})
                continue
            score, recipe, allocations, missing, rescue = best
            uses: list[LotUse] = []
            for lot, take in allocations:
                lot["remaining"] -= take
                lot["used"] += take
                uses.append(LotUse(item_id=lot["item"].item_id, ingredient=lot["item"].ingredient,
                                   quantity=round(take, 2), unit=lot["item"].unit, effective_expiry=lot["expiry"],
                                   days_left_on_meal_day=(lot["expiry"] - day).days, value=lot_value(lot["item"], take)))
            for m in missing:
                line = shopping.setdefault(m["ingredient"], {"qty": 0.0, "needed_by": day})
                line["qty"] += m["quantity"]
                line["needed_by"] = min(line["needed_by"], day)
            used_recipes[recipe.recipe_id] += 1
            meals.append(PlannedMeal(date=day, meal_type=meal_type, recipe_id=recipe.recipe_id, recipe_name=recipe.name,
                                     servings=req.servings, prep_minutes=recipe.prep_minutes,
                                     kcal_per_serving=recipe.kcal_per_serving, rescue_score=round(rescue, 3),
                                     uses_from_pantry=uses, missing_ingredients=missing))

    shopping_lines: list[ShoppingLine] = []
    for key, line in sorted(shopping.items(), key=lambda kv: kv[1]["needed_by"]):
        ing = store.ingredients[key]
        packs = max(1, math.ceil(line["qty"] / ing.typical_pack_size - 1e-9))
        cost = money(Decimal(str(packs * ing.typical_pack_size)) * ing.price_per_unit)
        shopping_lines.append(ShoppingLine(ingredient=key, name=ing.name, quantity_needed=round(line["qty"], 2),
                                           unit=ing.unit, packs_to_buy=packs, pack_size=ing.typical_pack_size,
                                           estimated_cost=cost, needed_by=line["needed_by"]))
    rescued_value = Decimal("0")
    rescued_items = 0
    still: list[AtRiskItem] = []
    for lot in at_risk_initial:
        if lot["used"] > 0:
            rescued_items += 1
            rescued_value += lot_value(lot["item"], lot["used"])
        if lot["remaining"] > 1e-9:
            ing = lot["ing"]
            suggestion = ItemAction.FREEZE_NOW if ing.freezable else (
                ItemAction.DONATE_SEALED if lot["item"].opened_at is None and lot["item"].date_type == DateType.BEST_BEFORE
                else ItemAction.COOK_TODAY)
            still.append(AtRiskItem(item_id=lot["item"].item_id, display_name=lot["item"].display_name,
                                    remaining_quantity=round(lot["remaining"], 2), unit=lot["item"].unit,
                                    effective_expiry=lot["expiry"], value=lot_value(lot["item"], lot["remaining"]),
                                    suggestion=suggestion))
    still_value = sum((s.value for s in still), Decimal("0"))
    reduction = float(rescued_value / initial_risk_value * 100) if initial_risk_value > 0 else 0.0
    return PlanResponse(
        plan_id=req.plan_id, idempotent_replay=False, household_id=req.household_id, start_date=start, meals=meals,
        unfilled_slots=unfilled, shopping_list=shopping_lines,
        shopping_total=money(sum((s.estimated_cost for s in shopping_lines), Decimal("0"))),
        value_rescued=money(rescued_value), value_still_at_risk=money(still_value), items_rescued=rescued_items,
        items_still_at_risk=sorted(still, key=lambda s: s.effective_expiry), waste_reduction_pct=round(reduction, 1))


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: PantryStore
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.store = PantryStore(parse_rows(Ingredient, raw, "ingredients"), parse_rows(Recipe, raw, "recipes"),
                              parse_rows(PantryItem, raw, "pantry_items"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d items, %d recipes, %d households", len(state.store.items), len(state.store.recipes),
                len(state.store.by_household))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    return {"status": "ok", "version": settings.app_version, "pantry_items": len(state.store.items),
            "recipes": len(state.store.recipes), "households": len(state.store.by_household),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/pantry/expiring", response_model=ExpiringPage, tags=["pantry"])
def expiring(
    _: Annotated[str, Depends(require_api_key)],
    household_id: Annotated[str | None, Query(max_length=40)] = None,
    within_days: Annotated[int, Query(ge=0, le=60)] = 3,
    include_expired: Annotated[bool, Query()] = True,
    storage: Annotated[list[Storage] | None, Query()] = None,
    category: Annotated[list[str] | None, Query()] = None,
    status: Annotated[list[ItemStatus] | None, Query()] = None,
    action: Annotated[list[ItemAction] | None, Query()] = None,
    as_of: Annotated[date | None, Query()] = None,
    sort_by: Annotated[Literal["expiry", "value"], Query()] = "expiry",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ExpiringPage:
    today = as_of or utcnow().date()
    if household_id and household_id not in state.store.by_household:
        raise api_error(404, "HOUSEHOLD_NOT_FOUND", "No pantry items for this household.")
    storages = set(storage) if storage else None
    cats = {c.upper() for c in category} if category else None
    statuses = set(status) if status else None
    actions = set(action) if action else None
    rows: list[ExpiryView] = []
    with state.store.lock:
        ids = state.store.by_household[household_id] if household_id else list(state.store.items)
        for iid in ids:
            it = state.store.items[iid]
            v = assess(it, state.store.ingredients[it.ingredient], today)
            if v.days_left > within_days:
                continue
            if v.days_left < 0 and not include_expired:
                continue
            if v.status == ItemStatus.FROZEN:
                continue
            if storages and v.storage not in storages:
                continue
            if cats and v.category not in cats:
                continue
            if statuses and v.status not in statuses:
                continue
            if actions and v.recommended_action not in actions:
                continue
            rows.append(v)
    if sort_by == "value":
        rows.sort(key=lambda v: (-v.value_at_risk, v.days_left))
    else:
        rows.sort(key=lambda v: (v.days_left, -v.value_at_risk))
    by_status = {s.value: 0 for s in ItemStatus}
    by_action = {a.value: 0 for a in ItemAction}
    for v in rows:
        by_status[v.status.value] += 1
        by_action[v.recommended_action.value] += 1
    window, meta = paginate(rows, page, page_size)
    return ExpiringPage(
        as_of=today, data=window, pagination=meta,
        totals={"value_at_risk": str(money(sum((v.value_at_risk for v in rows if v.days_left >= 0), Decimal("0")))),
                "value_already_lost": str(money(sum((v.value_at_risk for v in rows
                                                     if v.recommended_action == ItemAction.DISCARD), Decimal("0")))),
                "by_status": by_status, "by_action": by_action})


@app.post("/api/v1/meals/plan", response_model=PlanResponse, tags=["meals"])
def meal_plan(req: PlanRequest, actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    cached = state.idempotency.get(str(req.plan_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    if req.days > settings.max_plan_days:
        raise api_error(422, "PLAN_TOO_LONG", f"Plans may cover at most {settings.max_plan_days} days.")
    today = utcnow().date()
    if req.start_date and not (today - timedelta(days=1) <= req.start_date <= today + timedelta(days=14)):
        raise api_error(422, "START_DATE_OUT_OF_RANGE", "start_date must be within the next 14 days.")
    with state.store.lock:
        if req.household_id not in state.store.by_household:
            raise api_error(404, "HOUSEHOLD_NOT_FOUND", "No pantry items for this household.")
        response = plan_meals(state.store, req, today)
    state.idempotency.put(str(req.plan_id), response)
    logger.info("plan %s household=%s meals=%d rescued=%s actor=%s", req.plan_id, req.household_id, len(response.meals),
                response.value_rescued, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
