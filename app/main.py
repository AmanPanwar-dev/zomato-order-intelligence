import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from guardrails.input_guard import check_harmful, check_injection
from guardrails.output_guard import clean_output
from mlops.monitoring import metrics, record_error, record_request

ETA_VERSION = "eta-lasso-v1"
CANCEL_VERSION = "cancel-xgboost-v1"
REFUSAL = "I don't have information about that. Please contact support."
state = {}


@asynccontextmanager
async def lifespan(app):
    state["eta"] = joblib.load("models/eta_pipeline.joblib")
    state["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    state["threshold"] = json.load(open("models/cancel_threshold.json"))["threshold"]
    try:
        from app import assistant
        assistant._load()
        state["assistant"] = assistant
    except Exception:
        state["assistant"] = None          # support endpoint will refuse
    yield


app = FastAPI(title="Zomato order intelligence", lifespan=lifespan)


class Order(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def to_frame(order: Order):
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato order intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    from src.features import CATEGORICAL, NUMERIC
    return {"models": {"eta": ETA_VERSION, "cancel_risk": CANCEL_VERSION},
            "threshold": state["threshold"],
            "request_fields": list(Order.model_fields),
            "model_features": NUMERIC + CATEGORICAL}


@app.post("/predict/eta")
def predict_eta(order: Order):
    t0 = time.perf_counter()
    try:
        minutes = float(state["eta"].predict(to_frame(order))[0])
    except Exception:
        record_error((time.perf_counter() - t0) * 1000)
        raise
    # a regression gives no probability, so confidence is null for the ETA
    record_request("/predict/eta", ETA_VERSION, round(minutes, 3), None, (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": minutes, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    t0 = time.perf_counter()
    try:
        p = float(state["cancel"].predict_proba(to_frame(order))[0, 1])
    except Exception:
        record_error((time.perf_counter() - t0) * 1000)
        raise
    t = state["threshold"]
    flag = int(p >= t)
    record_request("/predict/cancel-risk", CANCEL_VERSION, flag, round(max(p, 1 - p), 4),
                   (time.perf_counter() - t0) * 1000, flag=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": t, "model_version": CANCEL_VERSION}


@app.get("/metrics")
def get_metrics():
    return {"total_predictions": metrics.total, "total_errors": metrics.errors,
            "flagged_share_last_100": metrics.flagged_share(), "latency_ms": metrics.percentiles()}


@app.post("/support/ask")
def support_ask(q: Question):
    t0 = time.perf_counter()

    def done(resp, confidence=None):
        record_request("/support/ask", "support-stub-v1",
                       "refused" if resp["refused"] else "answered", confidence,
                       (time.perf_counter() - t0) * 1000)
        return resp

    blocked, l1, l2 = check_injection(q.question)
    decisions = {"injection_blocked": blocked, "level1": l1, "level2": l2}
    if blocked:
        return done({"answer": "I can't help with that request.", "refused": True, "sources": [],
                     "guardrails": decisions})
    action, reply = check_harmful(q.question)
    decisions["harmful_action"] = action
    if action != "allow":
        return done({"answer": reply, "refused": True, "sources": [], "guardrails": decisions})
    if state.get("assistant") is None:
        return done({"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions})
    res = state["assistant"].answer(q.question)
    decisions["similarity"] = round(float(res["similarity"]), 4)
    return done({"answer": clean_output(res["answer"]), "refused": res["refused"],
                 "sources": res["sources"], "guardrails": decisions}, round(float(res["similarity"]), 4))