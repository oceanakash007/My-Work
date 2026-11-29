# Grocery Budgeting & Receipt Parsing Assistant (Enterprise Edition)

A high-performance FastAPI + Pydantic v2 microservice backend for a "scan as you shop" budgeting application. It decodes mobile camera barcodes and receipt OCR passes, turns them into accurately priced cart lines, applies complex loyalty promotions, evaluates multi-jurisdiction sales tax with exact decimal math, manages distributed shopping sessions, and predicts budget overruns before the shopper reaches the cash register.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `grocery_retail_catalog.json`: 500 validated SKUs with IFPS PLUs, UPC check digits, CRV bottle deposits, dietary attributes, and store vs. manufacturer loyalty promotions. Standard library only. |
| `app.py` | The FastAPI enterprise service: Inverted Trigram search, cart pricing, tax bases, OCR fuzzy recovery, delta revisions, OpenTelemetry tracing, and JWT/RBAC auth. |
| `test_suite.py` | Comprehensive verification test suite covering all 9 core enterprise capabilities. |
| `requirements.txt` | Locked dependency manifest (FastAPI, Pydantic v2, Redis, PyJWT, OpenTelemetry). |

---

## 1. Enterprise Architecture Blueprint

```
┌──────────────────────────── MOBILE CLIENT (iOS / Android) ────────────────────────────┐
│                                                                                       │
│  Camera ─► Barcode decoder (ML Kit / VisionKit) ─► Scan buffer (SQLite, offline-first)│
│  Receipt photo ─► On-device OCR ─► Line parser (code, ocr_raw_text, qty)              │
│                                     │                                                 │
│               Outbox queue (idempotent, whole-cart or revision delta_sync)            │
└─────────────────────────────────────┼─────────────────────────────────────────────────┘
                                      │ HTTPS + Bearer JWT or X-API-Key (TLS 1.3)
                                      ▼
┌──────────────────────────── GROCERY BUDGET SERVICE ──────────────────────────────────┐
│                                                                                       │
│  Middleware: request-id ─► OpenTelemetry tracer ─► timing ─► security headers ─► CORS │
│  Auth & Security: JWT Bearer / API-Key ─► Distributed Token-Bucket Rate Limiter       │
│                                                                                       │
│  ┌────────────────────────┐  ┌─────────────────────┐  ┌─────────────────────────────┐ │
│  │ CatalogRepository      │  │ PricingEngine       │  │ BudgetForecaster            │ │
│  │ Trigram Inverted Index │─►│ Promo: Store vs Mfr │─►│ Projection + Alerts         │ │
│  │ Attribute Bitsets      │  │ TaxResolver (Hot Fix)│ │ Dietary-Safe Substitutions  │ │
│  │ OcrFuzzyMatcher        │  │ Mix-Match Meal Deals│  │ Bottle Deposits & Bag Fees  │ │
│  └────────────────────────┘  └─────────────────────┘  └─────────────────────────────┘ │
│                ▲                       ▲                             ▲                │
│                │                       │                             │                │
│       grocery_retail_catalog.json  Tax Overrides             Redis / In-Memory Store   │
│                                                              (SETEX, revisions, TTL)  │
└───────────────────────────────────────────────────────────────────────────────────────┘
```

### Core Architecture Components

| Component | Responsibility | Key Guarantees |
|---|---|---|
| **`TrigramInvertedIndex`** | Full-text & attribute indexing | Sub-millisecond text search across 50,000–500,000 SKUs using 3-character n-grams, Jaccard similarity, and bitset filtering for categories, brands, and dietary tags. |
| **`OcrFuzzyMatcher`** | Optical scan repair | Recovers character-confused barcodes (`O` $\leftrightarrow$ `0`, `I`/`l` $\leftrightarrow$ `1`, `S` $\leftrightarrow$ `5`) and matches degraded receipt text descriptions against catalog product names with confidence scoring. |
| **`PricingEngine`** | Promotions, bundles & tax | Evaluates single-SKU promos, cross-SKU combo bundles ("Meal Deals"), and enforces retail tax law: store loyalty discounts reduce the taxable base, while manufacturer coupons leave the full shelf price taxable. |
| **`TaxResolver`** | Multi-jurisdiction tax | Computes sales tax across 6 tax classes with runtime hot-patch override support (`GROCERY_TAX_RATE_OVERRIDES`). |
| **`BudgetForecaster`** | Proactive budget intelligence | Predicts trip total using: $\text{Current} + \sum(\text{Planned}) + (\text{Additional} \times \text{Average Cost})$. Recommends dietary-safe substitutions that strictly preserve user dietary requirements (`GLUTEN_FREE`, `VEGAN`, etc.). |
| **`RedisSessionStore`** | Distributed session state | Atomic session checkouts via Redis `SETEX` with sliding TTL, revision tracking (`cart_version`), and fallback to thread-safe in-memory store. |

---

## 2. Key Enterprise Improvements Implemented

### A. Architecture & Scalability
* **Distributed State Store (Redis)**: `SessionStore` and `RateLimiter` support distributed Redis storage (`GROCERY_REDIS_URL="redis://localhost:6379/0"`), enabling horizontal scaling across multiple Uvicorn worker processes or Kubernetes pods. Falls back to a thread-safe in-memory store when Redis is not configured.
* **Search Beyond 500 SKUs**: Replaced linear scanning with an in-memory **Inverted Trigram and Attribute Index**, providing sub-millisecond retrieval, Jaccard relevance ranking, and multi-attribute intersection filtering across hundreds of thousands of items.

### B. Retail Pricing & Tax Edge Cases
* **Store vs. Manufacturer Coupons**: Added `funded_by: "STORE" | "MANUFACTURER"` to promotions. Under standard retail sales tax law (e.g. California Reg. 1700, NY Tax Law § 1101), manufacturer-funded coupons do not reduce the sales tax base (tax is calculated on the full gross shelf price), whereas store-funded discounts reduce the taxable base.
* **Cross-SKU Bundles ("Meal Deals" / Mix & Match)**: Implemented `CrossSkuBundlePromo` and bundle evaluation in `PricingEngine`. Automatically identifies qualifying combinations (e.g., 1 Deli Sandwich + 1 Beverage + 1 Snack for $6.99) and items them in `applied_bundles`.
* **Bottle Deposits & Environmental Fees**: Modeled itemized California Redemption Value (CRV) bottle deposits (`bottle_deposit_fee`) and retail bag fees (`bag_count`, `bag_fee_rate`), which are tracked separately and legally exempt from sales tax.

### C. OCR & Scanner Resilience
* **Fuzzy OCR Matcher**: Handles degraded optical scans by correcting common character substitutions (`0/O`, `1/I/l`, `5/S`, `8/B`, `2/Z`) and matching receipt line text descriptions (`ocr_raw_text`) using trigram similarity against catalog product names when barcodes are unreadable.
* **Delta Cart Syncing**: Added `delta_sync: CartDeltaSync` protocol with `base_version`, `added_items`, `updated_items`, and `removed_codes`. Minimizes cellular bandwidth while rejecting stale revisions with `409 CART_VERSION_MISMATCH`.

### D. Personalization & Dietary Safety
* **Dietary-Aware Substitutes**: All catalog items carry verified `dietary_flags` (`GLUTEN_FREE`, `VEGAN`, `VEGETARIAN`, `DAIRY_FREE`, `NUT_FREE`, `KOSHER`, `ORGANIC`). The substitution engine guarantees that a gluten-free or dairy-free product will never be replaced by a non-compliant alternative.

### E. Observability & Security
* **Distributed Tracing**: OpenTelemetry tracing instruments every pipeline phase (`cart.session_checkout`, `cart.resolve_and_aggregate`, `cart.price_lines`, `forecaster.project`, `forecaster.suggestions`) and injects `X-Trace-ID` and W3C `traceparent` headers.
* **JWT Bearer Authentication & RBAC**: Supports signed JWT tokens (`HS256`) with role-based access control (`shopper`, `store_associate`, `admin`) alongside static `X-API-Key` headers.

---

## 3. Endpoints

| Method | Endpoint | Description | Auth Required |
|---|---|---|---|
| `GET` | `/health` | Liveness/readiness probe, catalog stats, and distributed state status | No |
| `POST` | `/api/v1/auth/token` | Issue signed JWT token for a given `user_id` and `role` | No |
| `GET` | `/api/v1/auth/me` | Inspect currently authenticated user profile and scopes | Yes (Bearer / API-Key) |
| `GET` | `/api/v1/catalog` | Filterable, paginated catalog search with trigram relevance & dietary filters | Yes (Bearer / API-Key) |
| `POST` | `/api/v1/cart/calculate` | Cart calculation, promotion evaluation, tax, budget projection, and delta sync | Yes (Bearer / API-Key) |

---

## 4. Running & Verification

### Running the Test Suite
```bash
# Run the 9 enterprise capability test suites
uv run python test_suite.py
```

### Running the Microservice
```bash
# Start the FastAPI service
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

### Interactive Documentation
Open [http://localhost:8000/docs](http://localhost:8000/docs) in your browser for the Swagger UI.
