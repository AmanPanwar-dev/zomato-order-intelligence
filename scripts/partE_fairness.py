import json
import os

import joblib
import numpy as np
import pandas as pd

import src.features  # noqa: F401

test = pd.read_csv("data/test.csv")
train = pd.read_csv("data/train.csv")
pipe = joblib.load("models/cancel_pipeline.joblib")
t = json.load(open("models/cancel_threshold.json"))["threshold"]
prob = pipe.predict_proba(test)[:, 1]
test["flag"] = (prob >= t).astype(int)

rows = []
for city, g in test.groupby("city"):
    tp = int(((g.flag == 1) & (g.cancelled == 1)).sum())
    fp = int(((g.flag == 1) & (g.cancelled == 0)).sum())
    pos, neg = int((g.cancelled == 1).sum()), int((g.cancelled == 0).sum())
    rows.append(dict(city=city, orders=len(g), positives=pos, selection=g.flag.mean(),
                     tpr=tp / pos if pos else float("nan"), fpr=fp / neg,
                     precision=tp / (tp + fp) if tp + fp else float("nan")))
df = pd.DataFrame(rows)
sel_ratio = df.selection.min() / df.selection.max()

lines = ["## Fairness by city (cancel-risk model at the chosen threshold, test set)", "",
         f"Threshold: {t:.2f}.", "",
         "| city | orders | real cancellations | selection rate | true-positive rate | false-positive rate | precision |",
         "|---|---|---|---|---|---|---|"]
lines += [f"| {r.city} | {r.orders} | {r.positives} | {r.selection:.4f} | {r.tpr:.4f} | {r.fpr:.4f} | {r.precision:.4f} |"
          for r in df.itertuples()]
lines += ["", f"- Demographic parity difference (max - min selection rate): {df.selection.max() - df.selection.min():.4f}",
          f"- Equal-opportunity difference (max - min true-positive rate): {df.tpr.max() - df.tpr.min():.4f}",
          f"- Selection ratio (min / max): {sel_ratio:.4f} ({'FLAGGED, below 0.80' if sel_ratio < 0.8 else 'not flagged'})"]

# human-oversight bands: three risk bands from the probability
low, high = t, 0.75
bands = [("no action", prob < low), ("proactive confirmation message", (prob >= low) & (prob < high)),
         ("human support call", prob >= high)]
lines += ["", f"## Human oversight policy (bands from the cost threshold {t:.2f} and an upper band at {high:.2f})", "",
          "| band | action | orders per 1,000 | real cancellation rate | cost note |", "|---|---|---|---|---|"]
for name, m in bands:
    n = int(m.sum())
    rate = test.cancelled[m].mean() if n else float("nan")
    lines.append(f"| {name} | {name} | {1000 * n / len(test):.1f} | {rate:.3f} | "
                 f"a call or message costs INR 15 each; a missed cancellation costs INR 120 |")

os.makedirs("reports/partE_parts", exist_ok=True)
open("reports/partE_parts/3_fairness.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))