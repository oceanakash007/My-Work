"""Real-time scoring service.

    uvicorn fraud.serve:app --port 8000
    curl -X POST localhost:8000/score -H 'content-type: application/json' -d '{
      "step": 10, "type": "TRANSFER", "amount": 181000, "nameOrig": "C1", "nameDest": "C2",
      "oldbalanceOrg": 181000, "oldbalanceDest": 0}'

Only pre-authorisation fields are accepted, so the service cannot be fed
post-transaction balances by mistake. Account history comes from the caller
(in production: a feature store keyed on account id); it defaults to "no
history" when omitted.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import build_features

MODEL_PATH = os.environ.get("FRAUD_MODEL_PATH", "models/model.joblib")
app = FastAPI(title="Fraud scoring", version="1.0.0")


class Transaction(BaseModel):
    step: int = Field(ge=0, description="Hours since the start of the log")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    nameOrig: str
    nameDest: str
    oldbalanceOrg: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    dest_prior_count: float = Field(0, ge=0)
    dest_prior_amount: float = Field(0, ge=0)
    orig_prior_count: float = Field(0, ge=0)
    orig_prior_amount: float = Field(0, ge=0)


class Score(BaseModel):
    fraud_score: float
    threshold: float
    alert: bool
    model_version: str


@lru_cache(maxsize=1)
def bundle() -> dict:
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": bundle()["version"]}


@app.post("/score", response_model=Score)
def score(txn: Transaction) -> Score:
    b = bundle()
    X = build_features(pd.DataFrame([txn.model_dump()]), b["feature_set"])
    p = float(b["model"].predict_proba(X)[:, 1][0])
    return Score(fraud_score=p, threshold=b["threshold"], alert=p >= b["threshold"],
                 model_version=b["version"])
