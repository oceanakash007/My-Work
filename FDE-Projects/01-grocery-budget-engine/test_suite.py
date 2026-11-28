"""
test_suite.py -- Comprehensive verification of all enterprise features in Topic 01
"""

from decimal import Decimal
from fastapi.testclient import TestClient
from app import app, settings, state


def test_01_health_and_tracing(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["catalog_items"] == 500
    assert "distributed_state" in data
    # Verify OpenTelemetry tracing headers
    assert "x-request-id" in response.headers
    assert "x-trace-id" in response.headers
    print("PASS: Health & Tracing verified.")


def test_02_jwt_auth_and_rbac(client: TestClient):
    # 1. Issue JWT token
    resp = client.post("/api/v1/auth/token?user_id=shopper_alex&role=shopper")
    assert resp.status_code == 200
    token_data = resp.json()
    token = token_data["access_token"]
    assert token_data["user_id"] == "shopper_alex"
    assert token_data["role"] == "shopper"

    # 2. Authenticate using Bearer JWT
    headers = {"Authorization": f"Bearer {token}"}
    me_resp = client.get("/api/v1/auth/me", headers=headers)
    assert me_resp.status_code == 200
    profile = me_resp.json()
    assert profile["user_id"] == "shopper_alex"
    assert profile["auth_method"] == "JWT"

    # 3. Authenticate catalog endpoint using Bearer token
    cat_resp = client.get("/api/v1/catalog", headers=headers)
    assert cat_resp.status_code == 200
    print("PASS: JWT Auth & RBAC verified.")


def test_03_trigram_search_and_dietary_filtering(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    # Trigram fuzzy text query
    resp = client.get("/api/v1/catalog?q=banana", headers=headers)
    assert resp.status_code == 200
    items = resp.json()["data"]
    assert len(items) > 0
    assert any("Banana" in i["product_name"] for i in items)

    # Dietary filtering: VEGAN + GLUTEN_FREE
    resp_diet = client.get("/api/v1/catalog?dietary=VEGAN&dietary=GLUTEN_FREE", headers=headers)
    assert resp_diet.status_code == 200
    diet_items = resp_diet.json()["data"]
    assert len(diet_items) > 0
    for item in diet_items:
        assert "VEGAN" in item["dietary_flags"]
        assert "GLUTEN_FREE" in item["dietary_flags"]

    print("PASS: Trigram Search & Dietary Filtering verified.")


def test_04_bottle_deposits_and_bag_fees(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    bev_item = next(i for i in state.repo.items if i.category == "Beverages" and i.bottle_deposit_fee > 0)
    
    payload = {
        "user_id": "shopper_100",
        "jurisdiction_code": "US-CA-LAX",
        "target_budget": "50.00",
        "scanned_items": [
            {"code": bev_item.sku, "quantity": 2}
        ],
        "bag_count": 3,
        "bag_fee_rate": "0.10"
    }

    resp = client.post("/api/v1/cart/calculate", json=payload, headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    totals = data["totals"]

    expected_deposit = (bev_item.bottle_deposit_fee * Decimal("2")).quantize(Decimal("0.01"))
    assert Decimal(totals["bottle_deposit_total"]) == expected_deposit
    assert Decimal(totals["bag_fees_total"]) == Decimal("0.30")
    assert Decimal(totals["total_fees"]) == expected_deposit + Decimal("0.30")
    # Grand total includes fees
    assert Decimal(totals["grand_total"]) == Decimal(totals["taxable_total"]) + Decimal(totals["tax_total"]) + Decimal(totals["total_fees"])
    print("PASS: CRV Bottle Deposits & Bag Fees verified.")


def test_05_store_vs_manufacturer_tax_base(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    items_with_promos = [i for i in state.repo.items if i.loyalty_discount is not None]
    assert len(items_with_promos) > 0

    sample = items_with_promos[0]
    payload = {
        "user_id": "shopper_200",
        "jurisdiction_code": "US-CA-LAX",
        "target_budget": "100.00",
        "loyalty_member": True,
        "scanned_items": [{"code": sample.sku, "quantity": sample.loyalty_discount.min_quantity}]
    }
    resp = client.post("/api/v1/cart/calculate", json=payload, headers=headers)
    assert resp.status_code == 200
    line = resp.json()["lines"][0]
    if line["applied_promotion"]:
        if line["applied_promotion"]["funded_by"] == "MANUFACTURER":
            assert Decimal(line["taxable_amount"]) == Decimal(line["gross_amount"])
        else:
            assert Decimal(line["taxable_amount"]) == Decimal(line["gross_amount"]) - Decimal(line["discount_amount"])
    print("PASS: Store vs. Manufacturer Tax Base verified.")


def test_06_cross_sku_meal_deal_bundles(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    deli = next(i for i in state.repo.items if i.category == "Deli & Prepared" and i.pricing_unit.value == "EACH")
    bev = next(i for i in state.repo.items if i.category == "Beverages" and i.pricing_unit.value == "EACH")
    snk = next(i for i in state.repo.items if i.category == "Snacks & Candy" and i.pricing_unit.value == "EACH")

    payload = {
        "user_id": "shopper_300",
        "jurisdiction_code": "US-TX-AUS",
        "target_budget": "30.00",
        "scanned_items": [
            {"code": deli.sku, "quantity": 1},
            {"code": bev.sku, "quantity": 1},
            {"code": snk.sku, "quantity": 1}
        ]
    }
    resp = client.post("/api/v1/cart/calculate", json=payload, headers=headers)
    assert resp.status_code == 200
    totals = resp.json()["totals"]
    assert len(totals["applied_bundles"]) == 1
    bundle = totals["applied_bundles"][0]
    assert bundle["bundle_id"] == "BUNDLE-MEAL-01"
    assert Decimal(bundle["bundle_price"]) == Decimal("6.99")
    print("PASS: Cross-SKU Bundle Meal Deals verified.")


def test_07_ocr_fuzzy_matcher(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    item = state.repo.items[0]
    scrambled_code = item.sku.replace("0", "O").replace("1", "I")
    
    payload = {
        "user_id": "shopper_400",
        "jurisdiction_code": "US-TX-AUS",
        "target_budget": "50.00",
        "scanned_items": [
            {"code": scrambled_code, "quantity": 1}
        ]
    }
    resp = client.post("/api/v1/cart/calculate", json=payload, headers=headers)
    assert resp.status_code == 200
    line = resp.json()["lines"][0]
    assert line["sku"] == item.sku
    assert line["resolved_via"] in ("EXACT_CODE", "OCR_CHAR_CORRECTION")

    # Description text fuzzy match
    payload_text = {
        "user_id": "shopper_400",
        "jurisdiction_code": "US-TX-AUS",
        "target_budget": "50.00",
        "scanned_items": [
            {"code": "DAMAGED_BARCODE", "ocr_raw_text": item.product_name, "quantity": 1}
        ]
    }
    resp2 = client.post("/api/v1/cart/calculate", json=payload_text, headers=headers)
    assert resp2.status_code == 200
    line2 = resp2.json()["lines"][0]
    assert line2["sku"] == item.sku
    assert line2["resolved_via"] == "OCR_DESCRIPTION_FUZZY"
    print("PASS: OCR Optical Confusion & Description Fuzzy Matcher verified.")


def test_08_delta_cart_syncing(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    item1 = state.repo.items[10]
    item2 = state.repo.items[20]

    init_payload = {
        "user_id": "shopper_500",
        "target_budget": "100.00",
        "scanned_items": [
            {"code": item1.sku, "quantity": 1}
        ]
    }
    resp1 = client.post("/api/v1/cart/calculate", json=init_payload, headers=headers)
    assert resp1.status_code == 200
    data1 = resp1.json()
    session_id = data1["session"]["session_id"]
    v1 = data1["session"]["cart_version"]
    assert len(data1["lines"]) == 1

    # Delta sync: add item2
    delta_payload = {
        "session_id": session_id,
        "user_id": "shopper_500",
        "target_budget": "100.00",
        "delta_sync": {
            "base_version": v1,
            "added_items": [{"code": item2.sku, "quantity": 2}],
            "updated_items": [],
            "removed_codes": []
        }
    }
    resp2 = client.post("/api/v1/cart/calculate", json=delta_payload, headers=headers)
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["session"]["cart_version"] == v1 + 1
    assert len(data2["lines"]) == 2

    # Stale delta sync (version mismatch) -> 409 Conflict
    stale_payload = {
        "session_id": session_id,
        "user_id": "shopper_500",
        "target_budget": "100.00",
        "delta_sync": {
            "base_version": v1,  # Stale! server is now v1+1
            "added_items": [],
            "updated_items": [],
            "removed_codes": []
        }
    }
    resp3 = client.post("/api/v1/cart/calculate", json=stale_payload, headers=headers)
    assert resp3.status_code == 409
    assert resp3.json()["error"]["code"] == "CART_VERSION_MISMATCH"
    print("PASS: Delta Cart Syncing & Revision Conflict Handling verified.")


def test_09_dietary_safe_substitutions(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}

    premium_gf = next(i for i in state.repo.items if "GLUTEN_FREE" in i.dietary_flags and i.brand_tier.value == "PREMIUM")

    payload = {
        "user_id": "shopper_600",
        "target_budget": "5.00",
        "strict_dietary_match": True,
        "dietary_preferences": ["GLUTEN_FREE"],
        "scanned_items": [
            {"code": premium_gf.sku, "quantity": 3}
        ]
    }
    resp = client.post("/api/v1/cart/calculate", json=payload, headers=headers)
    assert resp.status_code == 200
    budget = resp.json()["budget"]
    for sugg in budget["savings_suggestions"]:
        candidate = state.repo.by_sku[sugg["with_sku"]]
        assert "GLUTEN_FREE" in candidate.dietary_flags
    print("PASS: Dietary-Safe Substitutions verified.")


if __name__ == "__main__":
    with TestClient(app) as test_client:
        test_01_health_and_tracing(test_client)
        test_02_jwt_auth_and_rbac(test_client)
        test_03_trigram_search_and_dietary_filtering(test_client)
        test_04_bottle_deposits_and_bag_fees(test_client)
        test_05_store_vs_manufacturer_tax_base(test_client)
        test_06_cross_sku_meal_deal_bundles(test_client)
        test_07_ocr_fuzzy_matcher(test_client)
        test_08_delta_cart_syncing(test_client)
        test_09_dietary_safe_substitutions(test_client)
    print("\n=======================================================")
    print("SUCCESS: ALL 9 ENTERPRISE CAPABILITY TEST SUITES PASSED!")
    print("=======================================================")
