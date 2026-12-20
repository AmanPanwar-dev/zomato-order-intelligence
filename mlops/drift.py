import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL = {}


def psi_from_shares(expected, actual):
    e = np.where(expected == 0, 1e-4, expected)
    a = np.where(actual == 0, 1e-4, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_psi(ref, new):
    ref, new = ref.dropna().to_numpy(), new.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))     # duplicate edges dropped
    bins = len(edges) - 1
    if bins < 2:
        return 0.0, max(bins, 1)                                   # single bin: PSI is 0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(new, edges)[0] / len(new)
    return psi_from_shares(e, a), bins


def weather_psi(ref, new):
    cats = ["clear", "rain", "heavy_rain", "missing"]
    def shares(s):
        s = s.fillna("missing").replace("NA", "missing")
        return np.array([(s == c).mean() for c in cats])
    return psi_from_shares(shares(ref), shares(new))


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi < 0.2 else "significant drift")


def shifted_copy(test):
    t = test.copy()
    t["distance_km"] = t["distance_km"] + 4
    target = int(round(0.25 * len(t)))
    have = int((t["weather"] == "heavy_rain").sum())
    others = t.index[t["weather"] != "heavy_rain"].to_numpy()
    others = others.copy()
    rng = np.random.default_rng(42)
    pick = rng.choice(others, size=target - have, replace=False)
    t.loc[pick, "weather"] = "heavy_rain"
    return t, have, target


def drift_table(ref, new):
    rows = []
    for c in NUMERIC:
        psi, bins = numeric_psi(ref[c], new[c])
        p = ks_2samp(ref[c].dropna(), new[c].dropna()).pvalue
        rows.append((c + (f" ({NOT_MODEL[c]})" if c in NOT_MODEL else ""), bins, p, psi, flag(psi)))
    w = weather_psi(ref["weather"], new["weather"])
    rows.append(("weather (4 categories)", 4, float("nan"), w, flag(w)))
    return rows


def to_md(rows):
    out = ["| input | bins | KS p-value | PSI | flag |", "|---|---|---|---|---|"]
    out += [f"| {n} | {b} | {p:.4g} | {s:.4f} | {f} |" for n, b, p, s, f in rows]
    return out


if __name__ == "__main__":
    train = pd.read_csv("data/train.csv", keep_default_na=False, na_values=[""])
    test = pd.read_csv("data/test.csv", keep_default_na=False, na_values=[""])
    shifted, have, target = shifted_copy(test)
    text = ["## Drift detection (reference = data/train.csv)", "",
            f"Weather missing: train {int(train['weather'].isna().sum())} of {len(train)}, "
            f"test {int(test['weather'].isna().sum())} of {len(test)}.", "",
            "### (a) Test set versus training set", ""] + to_md(drift_table(train, test))
    text += ["", f"### (b) Shifted test set (distance +4 km; heavy rain {have} -> {target} of {len(test)} rows)", ""]
    text += to_md(drift_table(train, shifted))
    import os
    if os.path.exists("docs/partE_notes.md"):
        text += ["", open("docs/partE_notes.md", encoding="utf-8").read()]
    open("reports/partE_parts/2_drift.md", "w", encoding="utf-8").write("\n".join(text) + "\n")
    print("\n".join(text))