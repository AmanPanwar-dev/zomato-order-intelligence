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

# ---- four hypothesis tests (training data only) ----
from scipy import stats

alpha = 0.05
out = ["", "## Hypothesis tests (significance level 0.05)"]


def report(title, h0, h1, name, stat, p):
    verdict = "reject H0" if p < alpha else "fail to reject H0"
    out.extend(["", "### " + title, "", "- H0: " + h0, "- H1: " + h1,
                f"- {name} statistic = {stat:.4f}, p-value = {p:.3g}",
                "- Result: " + verdict])


clear = data.loc[data["weather"] == "clear", "delivery_time_min"]
rain = data.loc[data["weather"] == "rain", "delivery_time_min"]

# test 1: is the data bell-shaped, and do clear and rain differ?
normal = True
for label, group in [("clear", clear), ("rain", rain)]:
    s, p = stats.shapiro(group.sample(500, random_state=42))
    report("Normality: " + label, "delivery time is normal", "it is not normal", "Shapiro-Wilk W", s, p)
    normal = normal and p >= alpha

if normal:
    s, p = stats.ttest_ind(clear, rain)
    report("Test 1: clear vs rain", "mean times are equal", "mean times differ", "t-test t", s, p)
    out.append("- Why this test: both samples looked normal.")
else:
    s, p = stats.mannwhitneyu(clear, rain)
    report("Test 1: clear vs rain", "neither group tends to have longer times",
           "one group tends to have longer times", "Mann-Whitney U", s, p)
    out.append("- Why this test: at least one sample was not normal.")

# test 2: do the five cities differ?
groups = [g["delivery_time_min"] for _, g in data.groupby("city")]
if normal:
    s, p = stats.f_oneway(*groups)
    report("Test 2: cities", "all city means are equal", "at least one differs", "ANOVA F", s, p)
else:
    s, p = stats.kruskal(*groups)
    report("Test 2: cities", "all cities have the same distribution",
           "at least one city differs", "Kruskal-Wallis H", s, p)

# test 3: are payment mode and cancellation linked?
observed = pd.crosstab(data["payment_mode"], data["cancelled"])
s, p, dof, expected = stats.chi2_contingency(observed)
report("Test 3: payment and cancellation", "they are independent", "they are related", "Chi-square", s, p)
expected = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
for label, table in [("Observed counts", observed), ("Expected counts", expected)]:
    table = table.rename(columns={0: "completed", 1: "cancelled"}).reset_index()
    out.extend(["", label, "", to_table(table)])
out.extend(["", "A link does not prove that payment mode causes cancellation, "
                "because something else could be behind both."])

# test 4: 95 percent confidence interval
mean = data["delivery_time_min"].mean()
margin = 1.96 * data["delivery_time_min"].std() / np.sqrt(len(data))
out.extend(["", "### Test 4: 95% confidence interval", "",
            f"Mean = {mean:.3f} minutes, interval = {mean - margin:.3f} to {mean + margin:.3f}.",
            "If we repeated the sampling many times, about 95% of intervals built this way "
            "would contain the true mean.",
            "Type I error (test 1): saying clear and rain differ when they really do not.",
            "Type II error (test 1): missing a real difference between clear and rain."])

if os.path.exists("docs/partA_decisions.md"):
    with open("docs/partA_decisions.md", encoding="utf-8") as f:
        out.extend(["", f.read()])

text = "\n".join(out) + "\n"
with open("reports/partA_data_audit.md", "a", encoding="utf-8") as f:
    f.write(text)
print(text)
