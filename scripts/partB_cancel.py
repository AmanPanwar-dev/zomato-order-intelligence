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

# ---- logistic regression: default and class-weighted, at the 0.5 cut-off ----
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score


def scores_at_half(model, label):
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    # the same scores worked out by hand from the four cells
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    assert abs(precision - precision_score(y_test, pred, zero_division=0)) < 1e-12
    assert abs(recall - recall_score(y_test, pred)) < 1e-12
    assert abs(f1 - f1_score(y_test, pred, zero_division=0)) < 1e-12
    return prob, pred, (label, tn, fp, fn, tp, precision, recall, f1)


default_model = clean_model                      # plain logistic regression, default settings
weighted_model = LogisticRegression(max_iter=5000, class_weight="balanced").fit(X_tr, y_train)
prob_d, pred_d, row_d = scores_at_half(default_model, "default")
prob_w, pred_w, row_w = scores_at_half(weighted_model, "class weights")

# five test orders: class prediction versus probability
order = np.argsort(-prob_d)
picks = [order[i] for i in (0, 10, 40, 400, 2000)]

lines += ["", "## Logistic regression at the 0.5 cut-off (test set)", "",
          "| version | TN | FP | FN | TP | precision | recall | F1 |", "|---|---|---|---|---|---|---|---|"]
for r in (row_d, row_w):
    lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]:.4f} | {r[6]:.4f} | {r[7]:.4f} |")
lines += ["", "Precision, recall and F1 were also computed by hand from the confusion-matrix cells "
          "and asserted equal to the library values.", "",
          "## Class prediction versus probability (five test orders, default model)", "",
          "| order_id | predicted probability | class predicted at 0.5 | actual |", "|---|---|---|---|"]
for i in picks:
    lines.append(f"| {test['order_id'].iloc[i]} | {prob_d[i]:.4f} | {pred_d[i]} | {y_test.iloc[i]} |")
print("hand-computed precision, recall and F1 match the library: OK")

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partB_cancel_notes.md"):
    with open("docs/partB_cancel_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))