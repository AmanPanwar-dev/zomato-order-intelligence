import os
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, make_preprocessing

np.random.seed(42)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
target = "cancelled"
y_train, y_test = train[target], test[target]
freq_counts = train["restaurant_id"].value_counts().to_dict()

# ---- framing and imbalance ----
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_train)
dummy_acc = accuracy_score(y_test, dummy.predict(test))
no_skill = y_test.mean()

# ---- leakage demo: plain logistic regression with and without the two leaky columns ----
prep = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessing(drop_first=True)),
])
X_tr, X_te = prep.fit_transform(train), prep.transform(test)
leaky = ["refund_issued", "delivery_time_min"]
Xl_tr = np.column_stack([X_tr, train[leaky].to_numpy()])
Xl_te = np.column_stack([X_te, test[leaky].to_numpy()])
leaky_auc = roc_auc_score(y_test, LogisticRegression(max_iter=5000).fit(Xl_tr, y_train).predict_proba(Xl_te)[:, 1])
clean_model = LogisticRegression(max_iter=5000).fit(X_tr, y_train)
clean_auc = roc_auc_score(y_test, clean_model.predict_proba(X_te)[:, 1])
clean_pr = average_precision_score(y_test, clean_model.predict_proba(X_te)[:, 1])

lines = [
    "# Stage 2: cancellation-risk model", "",
    "Positive class: cancelled = 1 (the order was cancelled).", "",
    "## Class counts", "",
    "| set | completed (0) | cancelled (1) | cancel rate |", "|---|---|---|---|",
    f"| train | {(y_train == 0).sum()} | {(y_train == 1).sum()} | {y_train.mean():.4f} |",
    f"| test | {(y_test == 0).sum()} | {(y_test == 1).sum()} | {y_test.mean():.4f} |", "",
    "## Lazy baselines (test set)", "",
    "| item | value |", "|---|---|",
    f"| accuracy of a 'never cancelled' dummy | {dummy_acc:.4f} |",
    f"| PR-AUC of a no-skill classifier (= positive rate) | {no_skill:.4f} |", "",
    "## Leakage demonstration (plain logistic regression, test ROC-AUC)", "",
    "| features | test ROC-AUC |", "|---|---|",
    f"| with refund_issued and delivery_time_min (leaky) | {leaky_auc:.4f} |",
    f"| without them (leak-free) | {clean_auc:.4f} |", "",
    f"Leak-free plain logistic regression, test PR-AUC: {clean_pr:.4f}.", "",
    "Both columns are removed from here on. refund_issued is recorded after the order outcome, "
    "and delivery_time_min exists only once the order is delivered; neither is known at order time.",
    "prep_time_min and rider_load stay, with the same decision as in Stage 1 (known when the estimate is shown).",
]

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partB_cancel_notes.md"):
    with open("docs/partB_cancel_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))