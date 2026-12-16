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

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partC_notes.md"):
    with open("docs/partC_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))