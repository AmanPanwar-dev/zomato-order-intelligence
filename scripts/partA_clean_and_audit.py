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

# ---- combine the tables (training data only) ----
data = pd.read_csv("data/train_imputed.csv")
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns="city")

merged = data.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] != "left_only").all()
assert (merged["_merge_customer"] != "left_only").all()

by_city_weather = merged.groupby(["city", "weather"]).agg(
    mean_minutes=("delivery_time_min", "mean"),
    orders=("order_id", "count"),
    cancel_rate=("cancelled", "mean"),
).reset_index()

slow = merged.assign(over_60=merged["delivery_time_min"] > 60)
pct_over_60 = slow.groupby("city").agg(percent_over_60=("over_60", "mean")).reset_index()
pct_over_60["percent_over_60"] *= 100


def to_table(t):
    lines = ["| " + " | ".join(t.columns) + " |", "|---" * len(t.columns) + "|"]
    for row in t.round(3).itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


text = ("\n## Delivery by city and weather\n\n" + to_table(by_city_weather)
        + "\n\n## Orders taking over 60 minutes\n\n" + to_table(pct_over_60) + "\n")
with open("reports/partA_data_audit.md", "a") as f:
    f.write(text)
print(text)

# ---- NumPy check: the same answers, calculated another way ----
import numpy as np

minutes = data["delivery_time_min"].to_numpy()
city = data["city"].to_numpy(dtype=str)
weather = data["weather"].to_numpy(dtype=str)
cities, weathers = np.unique(city), np.unique(weather)

in_city = city[:, None] == cities            # True/False: is this order in this city?
in_weather = weather[:, None] == weathers    # True/False: did it have this weather?

np_pct = 100 * (in_city & (minutes > 60)[:, None]).sum(axis=0) / in_city.sum(axis=0)
cell = in_city[:, :, None] & in_weather[:, None, :]
np_matrix = (cell * minutes[:, None, None]).sum(axis=0) / cell.sum(axis=0)

pd_pct = pct_over_60.set_index("city").loc[cities, "percent_over_60"].to_numpy()
pd_matrix = by_city_weather.pivot(index="city", columns="weather", values="mean_minutes")
pd_matrix = pd_matrix.loc[cities, weathers].to_numpy()

gap = max(np.abs(np_pct - pd_pct).max(), np.abs(np_matrix - pd_matrix).max())
assert gap <= 1e-6
result = f"NumPy and pandas agree. Largest difference: {gap:.2e}"
print(result)

with open("docs/partA_notes.md", encoding="utf-8") as f:
    notes = f.read()
with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write("\n## NumPy check\n\n" + result + "\n\n" + notes + "\n")


# ---- exploring the training data ----
skew = pd.DataFrame(
    [(c, data[c].skew(), np.log(data[c]).skew())
     for c in ["delivery_time_min", "order_value_inr"]],
    columns=["column", "skew_before_log", "skew_after_log"],
)

# leave out ID numbers, the target itself, and things known only after the order
skip = ["order_id", "customer_id", "restaurant_id", "delivery_time_min", "cancelled", "refund_issued"]
corr = merged.select_dtypes("number").drop(columns=skip).corrwith(merged["delivery_time_min"])
top3 = corr.loc[corr.abs().sort_values(ascending=False).index[:3]]
top3 = top3.rename_axis("feature").reset_index(name="correlation")

# data quality: count the defects in the original file (copies removed)
d = raw.drop_duplicates()
bad_values = (d["items"] == 0) | (d["distance_km"] < 0)
blank = d[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().any(axis=1)
blank = blank | (d["weather"] == "NA")
messy = (d["order_ts"].str.contains("/")
         | ~d["city"].isin(list(cities))
         | d["order_value_inr"].astype(str).str.startswith("INR"))
late = ~df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")

quality = pd.DataFrame([
    ("accuracy", "0 items or negative distance", bad_values.sum(), "step 4"),
    ("completeness", "blank cells and the text NA", blank.sum(), "step 2 marks NA; filled after the split"),
    ("consistency", "two date formats, city spellings, values as text", messy.sum(), "steps 2 and 3"),
    ("timeliness", "dates outside the window (none found)", late.sum(), "no fix needed"),
], columns=["dimension", "defect", "rows_affected", "fixed_by"])

text = ("\n## Skewness\n\n" + to_table(skew)
        + "\n\n## Top 3 features linked to delivery time\n\n" + to_table(top3)
        + "\n\n## Data quality\n\n" + to_table(quality) + "\n")
with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write(text)
print(text)
