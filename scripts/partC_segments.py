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

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partC_notes.md"):
    with open("docs/partC_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))