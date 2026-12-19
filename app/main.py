import json
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from guardrails.input_guard import check_harmful, check_injection
from guardrails.output_guard import clean_output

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
    minutes = float(state["eta"].predict(to_frame(order))[0])
    return {"eta_minutes": minutes, "model_version": ETA_VERSION}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    p = float(state["cancel"].predict_proba(to_frame(order))[0, 1])
    t = state["threshold"]
    return {"cancel_probability": p, "flag": int(p >= t), "threshold": t, "model_version": CANCEL_VERSION}


@app.post("/support/ask")
def support_ask(q: Question):
    blocked, l1, l2 = check_injection(q.question)
    decisions = {"injection_blocked": blocked, "level1": l1, "level2": l2}
    if blocked:
        return {"answer": "I can't help with that request.", "refused": True, "sources": [],
                "guardrails": decisions}
    action, reply = check_harmful(q.question)
    decisions["harmful_action"] = action
    if action != "allow":
        return {"answer": reply, "refused": True, "sources": [], "guardrails": decisions}
    if state.get("assistant") is None:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    res = state["assistant"].answer(q.question)
    decisions["similarity"] = round(float(res["similarity"]), 4)
    return {"answer": clean_output(res["answer"]), "refused": res["refused"],
            "sources": res["sources"], "guardrails": decisions}