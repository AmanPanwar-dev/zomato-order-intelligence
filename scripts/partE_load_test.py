import os

import pandas as pd
from fastapi.testclient import TestClient

import src.features  # noqa: F401
from app.main import app
from mlops.monitoring import LOG_PATH, metrics

FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
          "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used"]
test = pd.read_csv("data/test.csv").dropna(subset=FIELDS)
test = test[test["weather"].isin(["clear", "rain", "heavy_rain"])].head(50)


def body(row):
    d = {k: row[k] for k in FIELDS}
    for k in ("restaurant_id", "items", "promo_used"):
        d[k] = int(d[k])
    for k in ("order_value_inr", "distance_km", "prep_time_min", "rider_load"):
        d[k] = float(d[k])
    return d


if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)                              # start with a clean diary
rows = [body(r) for _, r in test.iterrows()]
with TestClient(app) as client:
    for i in range(200):                             # 100 ETA + 100 cancel-risk requests
        path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        assert client.post(path, json=rows[i % len(rows)]).status_code == 200
    snapshot = client.get("/metrics").json()

p = metrics.percentiles()
sample = open(LOG_PATH, encoding="utf-8").read().splitlines()[:20]
text = ["## Structured logging and latency (200 simulated requests)", "",
        f"- Counter: total predictions = {metrics.total}, total errors = {metrics.errors}.",
        f"- Gauge: share flagged among the last 100 cancel-risk predictions = {metrics.flagged_share():.2f}.",
        "", "| percentile | latency (ms) |", "|---|---|"]
text += [f"| {k} | {v:.2f} |" for k, v in p.items()]
text += ["", "The P99 matters more than the average because it shows what the slowest 1 in 100 "
         "customers experience, and an average can hide those bad waits.", "",
         "20 sample lines from logs/predictions.jsonl (no request bodies, no personal data):", "", "```"]
text += sample + ["```"]
os.makedirs("reports/partE_parts", exist_ok=True)
open("reports/partE_parts/1_logging.md", "w", encoding="utf-8").write("\n".join(text) + "\n")
with open("docs/verification_log.md", "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(text) + "\n")
print("\n".join(text))