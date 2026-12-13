import os
import pandas as pd
from src.cleaning import clean_orders

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
log = []
df = clean_orders(raw, log)

# checks: the script stops with an error if any of these is false
assert not df.duplicated().any()
assert set(df["city"]) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
assert (df["items"] >= 1).all()
assert (df["distance_km"].dropna() > 0).all()
assert df["order_ts"].notna().all()
assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all()
assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

lines = ["# Part A data audit", "", "| step | rows | missing cells |", "|---|---|---|"]
lines += [f"| {n} | {r} | {m} |" for n, r, m in log]
os.makedirs("reports", exist_ok=True)
with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("cleaned rows:", len(df))