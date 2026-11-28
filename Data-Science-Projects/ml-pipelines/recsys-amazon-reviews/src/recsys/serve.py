"""Recommendation service built on the precomputed similar-items table.

    uvicorn recsys.serve:app --port 8000
    curl localhost:8000/similar/B000000012?k=5
    curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
         -d '{"items": ["B000000012", "B000000345"], "k": 10}'

Serving is a table lookup, so latency does not depend on the number of users.
Unknown items fall back to the most popular items, and the response says so.
"""
from __future__ import annotations

import os
from functools import lru_cache

import joblib
import numpy as np
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

MODEL_PATH = os.environ.get("RECSYS_MODEL_PATH", "models/model.joblib")
app = FastAPI(title="Customers also bought", version="1.0.0")


class Basket(BaseModel):
    items: list[str] = Field(min_length=1, max_length=200, description="Item ids the customer has bought or is viewing")
    k: int = Field(10, ge=1, le=100)


class Recommendation(BaseModel):
    item_id: str
    score: float


class Response(BaseModel):
    recommendations: list[Recommendation]
    source: str                       # "personalised" or "popular_fallback"
    unknown_items: list[str]
    model: str


@lru_cache(maxsize=1)
def bundle() -> dict:
    b = joblib.load(MODEL_PATH)
    b["index"] = {item: i for i, item in enumerate(b["item_ids"])}
    return b


def recommend(items: list[str], k: int) -> Response:
    b = bundle()
    known = [b["index"][i] for i in items if i in b["index"]]
    unknown = [i for i in items if i not in b["index"]]
    recs, source = [], "personalised"
    if known:
        scores = np.asarray(b["neighbors"][known].sum(axis=0)).ravel()
        scores[known] = 0.0                                   # never recommend what they already have
        top = np.argsort(-scores, kind="stable")[:k]
        recs = [(int(i), float(scores[i])) for i in top if scores[i] > 0]
    if not recs:
        source = "popular_fallback"
        recs = [(int(i), 0.0) for i in b["popular"] if int(i) not in set(known)][:k]
    return Response(
        recommendations=[Recommendation(item_id=str(b["item_ids"][i]), score=s) for i, s in recs],
        source=source, unknown_items=unknown, model=f"{b['model']} v{b['version']}")


@app.get("/health")
def health() -> dict:
    b = bundle()
    return {"status": "ok", "items": len(b["item_ids"]), "model": b["model"]}


@app.get("/similar/{item_id}", response_model=Response)
def similar(item_id: str, k: int = Query(10, ge=1, le=100)) -> Response:
    """Customers who bought this item also bought..."""
    return recommend([item_id], k)


@app.post("/recommend", response_model=Response)
def recommend_for_basket(basket: Basket) -> Response:
    """Recommendations for a set of items (a basket or a purchase history)."""
    return recommend(basket.items, basket.k)
