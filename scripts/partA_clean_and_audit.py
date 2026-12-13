import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, count_row, flag_outliers, impute_train_test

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

# split first, so nothing is learned from the test set
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["cancelled"])

train, test = flag_outliers(train, test)
log += [count_row(train, "outlier flag: train"), count_row(test, "outlier flag: test")]
train.to_csv("data/train.csv", index=False, lineterminator="\n")
test.to_csv("data/test.csv", index=False, lineterminator="\n")

train_imp, test_imp = impute_train_test(train, test)
log += [count_row(train_imp, "imputed: train"), count_row(test_imp, "imputed: test")]
train_imp.to_csv("data/train_imputed.csv", index=False, lineterminator="\n")
test_imp.to_csv("data/test_imputed.csv", index=False, lineterminator="\n")

lines = ["# Part A data audit", "", "| step | rows | missing cells |", "|---|---|---|"]
lines += [f"| {n} | {r} | {m} |" for n, r, m in log]
lines += ["", "Outlier limits, medians and the mode are learned from the training set only.",
          f"Rows flagged as value outliers: train {train['is_value_outlier'].sum()}, "
          f"test {test['is_value_outlier'].sum()} (rows are kept)."]
os.makedirs("reports", exist_ok=True)
with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("cleaned rows:", len(df))