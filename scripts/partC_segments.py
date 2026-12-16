import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
cust = pd.read_csv("data/customers.csv")
cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[cols])


def dunn_index(X, labels):
    """Smallest distance between points of different clusters / largest distance inside one cluster."""
    groups = [X[labels == k] for k in np.unique(labels)]
    max_inside = max(pdist(g).max() for g in groups if len(g) > 1)
    min_between = min(cdist(groups[i], groups[j]).min()
                      for i in range(len(groups)) for j in range(i + 1, len(groups)))
    return min_between / max_inside


rows = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    rows.append((k, km.inertia_, dunn_index(Z, km.labels_)))

lines = ["# Part C: customer intelligence", "",
         "## K-Means on the four standardised behaviour columns (10 initialisations, seed 42)", "",
         "| K | within-cluster sum of squares | Dunn index |", "|---|---|---|"]
lines += [f"| {k} | {w:.1f} | {d:.4f} |" for k, w, d in rows]

# ---- chosen K = 3: segment profiles and PCA ----
from sklearn.decomposition import PCA

K = 3
km3 = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
cust["segment"] = km3.labels_

profile = cust.groupby("segment")[cols].mean()
profile.insert(0, "customers", cust.groupby("segment").size())

lines += ["", "## Segment profiles (K = 3, original unscaled means)", "",
          "| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share |",
          "|---|---|---|---|---|---|"]
for seg, r in profile.iterrows():
    lines.append(f"| {seg} | {int(r['customers'])} | {r['monthly_orders']:.2f} | "
                 f"{r['avg_order_value_inr']:.1f} | {r['promo_share']:.3f} | {r['late_night_share']:.3f} |")

pca = PCA(random_state=42).fit(Z)
ratios = pca.explained_variance_ratio_
assert abs(ratios.sum() - 1) < 1e-6
n95 = int(np.argmax(np.cumsum(ratios) >= 0.95) + 1)
lines += ["", "## PCA on the four standardised features", "",
          "| component | explained variance ratio | cumulative |", "|---|---|---|"]
cum = np.cumsum(ratios)
lines += [f"| PC{i + 1} | {r:.4f} | {c:.4f} |" for i, (r, c) in enumerate(zip(ratios, cum))]
lines += ["", f"Components needed to keep 95% of the variance: **{n95}**. "
          f"The ratios sum to {ratios.sum():.6f}.", "",
          "## Cluster centroids in the first two PCA coordinates", "",
          "| segment | PC1 | PC2 |", "|---|---|---|"]
cent2 = pca.transform(km3.cluster_centers_)[:, :2]
lines += [f"| {i} | {c[0]:.3f} | {c[1]:.3f} |" for i, c in enumerate(cent2)]

# ---- anomaly detection: three methods scored against anomaly_truth.csv ----
from sklearn.ensemble import IsolationForest

orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
feat5 = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[feat5] = orders[feat5].fillna(orders[feat5].median())      # median fill, as the brief says

truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
is_true = orders["order_id"].isin(truth_ids).to_numpy()


def score(flag):
    tp = int((flag & is_true).sum())
    n_flag = int(flag.sum())
    prec = tp / n_flag if n_flag else 0.0
    rec = tp / is_true.sum()
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return n_flag, tp, prec, rec, f1


value = orders["order_value_inr"]
z_flag = (np.abs((value - value.mean()) / value.std()) > 3).to_numpy()
q1, q3 = value.quantile(0.25), value.quantile(0.75)
iqr_flag = ((value < q1 - 1.5 * (q3 - q1)) | (value > q3 + 1.5 * (q3 - q1))).to_numpy()


def iso_flag(contamination):
    iso = IsolationForest(contamination=contamination, random_state=42).fit(orders[feat5])
    return iso.predict(orders[feat5]) == -1


head = ["| method | flagged | true positives | precision | recall | F1 |", "|---|---|---|---|---|---|"]


def row(label, flag):
    n, tp, p, r, f = score(flag)
    return f"| {label} | {n} | {tp} | {p:.4f} | {r:.4f} | {f:.4f} |"


lines += ["", "## Anomaly detection on cleaned orders (train + test together)", "",
          f"{len(orders)} orders; {int(is_true.sum())} of the 120 injected anomalies are still present after cleaning "
          "(a few were removed by the impossible-value rule).", ""] + head
lines += [row("z-score (|z| > 3) on order value", z_flag),
          row("IQR rule on order value", iqr_flag),
          row("isolation forest (contamination 0.01)", iso_flag(0.01))]
lines += ["", "## Isolation forest: sensitivity to contamination", ""] + head
lines += [row(f"contamination {c}", iso_flag(c)) for c in (0.005, 0.01, 0.02)]
print("\n".join(lines[-22:]))

# ---- item-based collaborative filtering ----
from sklearn.model_selection import train_test_split

ratings = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
sparsity = 1 - len(ratings) / (N_USERS * N_ITEMS)


def reco_fit(df):
    """Learn user means and restaurant-restaurant similarities from the given ratings only."""
    R = np.zeros((N_USERS, N_ITEMS))
    M = np.zeros((N_USERS, N_ITEMS), dtype=bool)
    R[df["user_id"] - 1, df["restaurant_id"] - 1] = df["rating"]
    M[df["user_id"] - 1, df["restaurant_id"] - 1] = True
    counts = M.sum(axis=1)
    means = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), 0.0)
    C = np.where(M, R - means[:, None], 0.0)                   # mean-centred; unrated = 0
    denom = np.outer(np.linalg.norm(C, axis=0), np.linalg.norm(C, axis=0))
    S = np.divide(C.T @ C, denom, out=np.zeros((N_ITEMS, N_ITEMS)), where=denom > 0)
    np.fill_diagonal(S, 0.0)
    return dict(M=M, counts=counts, means=means, C=C, S=S, global_mean=df["rating"].mean())


def reco_predict(model, u, i):
    """u and i are 0-based positions."""
    if model["counts"][u] == 0:
        return model["global_mean"]
    rated = np.where(model["M"][u])[0]
    sims = model["S"][i, rated]
    keep = sims > 0
    if not keep.any():
        return model["means"][u]
    cand, s = rated[keep], sims[keep]
    top = np.lexsort((cand, -s))[:10]                           # highest similarity, ties: smaller id
    cand, s = cand[top], s[top]
    return model["means"][u] + (s * model["C"][u, cand]).sum() / np.abs(s).sum()


reco_train, reco_test = train_test_split(ratings, test_size=0.2, random_state=42)
reco_model = reco_fit(reco_train)
u_idx, i_idx = reco_test["user_id"].to_numpy() - 1, reco_test["restaurant_id"].to_numpy() - 1
actual = reco_test["rating"].to_numpy()
item_pred = np.array([reco_predict(reco_model, u, i) for u, i in zip(u_idx, i_idx)])
rmse_global = float(np.sqrt(np.mean((actual - reco_model["global_mean"]) ** 2)))
rmse_item = float(np.sqrt(np.mean((actual - item_pred) ** 2)))

# final lists: refit on all ratings, skip restaurants the user already rated
reco_full = reco_fit(ratings)
lines += ["", "## Restaurant recommender (item-based collaborative filtering)", "",
          f"Rating matrix: {N_USERS} users x {N_ITEMS} restaurants, {len(ratings)} ratings, sparsity {sparsity:.4f}.",
          "Neighbour rule: the user's rated restaurants with positive similarity to the target, at most 10 "
          "(highest similarity, ties to the smaller restaurant_id). Prediction = user mean + "
          "sum(similarity x centred rating) / sum(|similarity|). No neighbour: user mean. "
          "No training rating: global training mean.", "",
          "| predictor | test RMSE (20% held-out ratings) |", "|---|---|",
          f"| global mean | {rmse_global:.4f} |", f"| item-based | {rmse_item:.4f} |", "",
          f"Item-based is {'lower' if rmse_item < rmse_global else 'NOT lower'} than the global mean.", "",
          "## Top 5 restaurants for users 1, 2 and 3 (refit on all ratings)", ""]
for user in (1, 2, 3):
    u = user - 1
    unrated = np.where(~reco_full["M"][u])[0]
    scored = sorted(((round(float(reco_predict(reco_full, u, i)), 6), int(i) + 1) for i in unrated),
                    key=lambda t: (-t[0], t[1]))[:5]
    lines += [f"User {user} ({int(reco_full['counts'][u])} ratings):", "",
              "| rank | restaurant_id | predicted rating |", "|---|---|---|"]
    lines += [f"| {r} | {rid} | {p:.4f} |" for r, (p, rid) in enumerate(scored, 1)] + [""]
print("\n".join(lines[-45:]))

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partC_notes.md"):
    with open("docs/partC_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))