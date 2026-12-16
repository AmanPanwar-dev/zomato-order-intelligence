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

# ---- five approaches compared with stratified 5-fold cross-validation ----
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
ratio = (y_train == 0).sum() / (y_train == 1).sum()


def front(drop_first):
    return [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessing(drop_first=drop_first))]


approaches = {
    "a) Logistic, default": Pipeline(front(True) + [("model", LogisticRegression(max_iter=5000))]),
    "b) Logistic, class weights": Pipeline(front(True) + [
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
    # the sampler sits inside the imblearn pipeline, so it only touches each training fold
    "c) Logistic + SMOTE": ImbPipeline(front(True) + [
        ("smote", SMOTE(random_state=42)), ("model", LogisticRegression(max_iter=5000))]),
    "d) Random forest, class weights": Pipeline(front(False) + [
        ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                                         n_jobs=-1, random_state=42))]),
    "e) XGBoost, scale_pos_weight": Pipeline(front(False) + [
        ("model", XGBClassifier(scale_pos_weight=ratio, n_estimators=200, max_depth=3, learning_rate=0.05,
                                random_state=42, n_jobs=-1))]),
}
metrics = {"precision": "precision", "recall": "recall", "f1": "f1",
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = {}
for name, pipe_ in approaches.items():
    res = cross_validate(pipe_, train, y_train, cv=skf, scoring=metrics, n_jobs=1)
    cv_rows[name] = {m: res[f"test_{m}"].mean() for m in metrics}
    cv_rows[name]["pr_auc_std"] = res["test_pr_auc"].std()

ranked = sorted(cv_rows.items(), key=lambda kv: -kv[1]["pr_auc"])
best_name = ranked[0][0]
gap = ranked[0][1]["pr_auc"] - ranked[1][1]["pr_auc"]
fold_std = ranked[0][1]["pr_auc_std"]

lines += ["", "## Five approaches: stratified 5-fold cross-validation on the training set", "",
          "Same folds for every approach (shuffle=True, random_state=42). SMOTE runs only inside each training fold.", "",
          "| approach | precision | recall | F1 | PR-AUC | PR-AUC std (folds) | ROC-AUC |", "|---|---|---|---|---|---|---|"]
for name, r in cv_rows.items():
    lines.append(f"| {name} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
                 f"{r['pr_auc']:.4f} | {r['pr_auc_std']:.4f} | {r['roc_auc']:.4f} |")
lines += ["", f"Best by mean PR-AUC: **{best_name}**.",
          f"Gap between the two best means: {gap:.4f}; fold standard deviation of the best: {fold_std:.4f}. "
          + ("This is a near-tie (gap smaller than one fold standard deviation), but the stated rule still picks the top mean."
             if gap < fold_std else "The gap is larger than one fold standard deviation.")]
print("\n".join(lines[-14:]))

# ---- decision tree: unpruned vs pruned, Gini by hand, rules ----
from sklearn.tree import DecisionTreeClassifier, export_text

tree_front = Pipeline(front(False))
Xt_tr = tree_front.fit_transform(train)
Xt_te = tree_front.transform(test)
tree_cols = tree_front.named_steps["prep"].get_feature_names_out()

deep = DecisionTreeClassifier(criterion="gini", random_state=42).fit(Xt_tr, y_train)
pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30,
                                random_state=42).fit(Xt_tr, y_train)


def pr(model, X, y):
    return average_precision_score(y, model.predict_proba(X)[:, 1])


deep_tr, deep_te = pr(deep, Xt_tr, y_train), pr(deep, Xt_te, y_test)
prun_tr, prun_te = pr(pruned, Xt_tr, y_train), pr(pruned, Xt_te, y_test)

# Gini impurity of the root node by hand: 1 - sum of squared class shares
p1 = y_train.mean()
gini_hand = 1 - ((1 - p1) ** 2 + p1 ** 2)
gini_lib = deep.tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
print(f"root Gini by hand = {gini_hand:.6f}, library = {gini_lib:.6f}: OK")

rules = export_text(pruned, feature_names=list(tree_cols), max_depth=4)
lines += ["", "## Decision tree: unpruned versus pruned (PR-AUC)", "",
          "| tree | train PR-AUC | test PR-AUC | gap (train minus test) |", "|---|---|---|---|",
          f"| unpruned (no depth limit, {deep.get_depth()} levels deep) | {deep_tr:.4f} | {deep_te:.4f} | {deep_tr - deep_te:.4f} |",
          f"| pruned (max_depth=4, min_samples_leaf=30) | {prun_tr:.4f} | {prun_te:.4f} | {prun_tr - prun_te:.4f} |",
          "", f"Root Gini impurity by hand = {gini_hand:.6f}; library = {gini_lib:.6f}; they match to within 1e-9.",
          "", "Pruned tree rules (depth at most 4):", "", "```", rules, "```"]

# ---- choose the cut-off by business cost ----
import json
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

COST_FN, COST_FP = 120, 15
best_pipe = approaches[best_name]

# out-of-fold probabilities on the training set (same folds as before)
oof = cross_val_predict(clone(best_pipe), train, y_train, cv=skf, method="predict_proba")[:, 1]


def cost_per_1000(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return 1000 * (COST_FN * fn + COST_FP * fp) / len(y), (tn, fp, fn, tp)


grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = [(t, cost_per_1000(y_train, oof, t)[0]) for t in grid]
chosen_t = min(sweep, key=lambda s: s[1])[0]          # lowest cost; ties go to the lower threshold

final_cancel = clone(best_pipe).fit(train, y_train)
prob_test = final_cancel.predict_proba(test)[:, 1]
os.makedirs("models", exist_ok=True)
import joblib
joblib.dump(final_cancel, "models/cancel_pipeline.joblib", compress=3)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": float(chosen_t), "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP}, f)
size_mb = os.path.getsize("models/cancel_pipeline.joblib") / 1e6

lines += ["", "## Choosing the cut-off by business cost", "",
          "Cost = (120 x missed cancellations + 15 x false alarms) / orders x 1000, in INR per 1,000 orders. "
          "The cut-off is chosen on out-of-fold training predictions only.", "",
          f"Model: {best_name}. Chosen threshold: **{chosen_t:.2f}**.", "",
          "Cost sweep (every 5th threshold shown; the code checked all 91 from 0.05 to 0.95):", "",
          "| threshold | training out-of-fold cost (INR per 1,000 orders) |", "|---|---|"]
lines += [f"| {t:.2f} | {c:.1f} |" for t, c in sweep if int(round(t * 100)) % 5 == 0]
lines += ["", "## Test set at the chosen cut-off versus 0.5", "",
          "| cut-off | TN | FP | FN | TP | precision | recall | cost (INR per 1,000 orders) |",
          "|---|---|---|---|---|---|---|---|"]
for t in (chosen_t, 0.5):
    c, (tn, fp, fn, tp) = cost_per_1000(y_test, prob_test, t)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    lines.append(f"| {t:.2f} | {tn} | {fp} | {fn} | {tp} | {prec:.4f} | {tp / (tp + fn):.4f} | {c:.1f} |")
lines += ["", f"Test PR-AUC of the final model: {average_precision_score(y_test, prob_test):.4f}.",
          f"models/cancel_pipeline.joblib: {size_mb:.2f} MB. models/cancel_threshold.json saved."]
print("\n".join(lines[-22:]))

# ---- SHAP explanations for the XGBoost model ----
import shap

xgb_front = Pipeline(final_cancel.steps[:-1])           # build_features + preprocessing, already fitted
xgb_model = final_cancel.named_steps["model"]
X_shap = xgb_front.transform(test)
shap_names = xgb_front.named_steps["prep"].get_feature_names_out()

explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(X_shap)
base = float(np.ravel(explainer.expected_value)[0])
margin = xgb_model.predict(X_shap, output_margin=True)   # raw log-odds score

global_top5 = pd.Series(np.abs(sv).mean(axis=0), index=shap_names).nlargest(5)

order_by_risk = np.argsort(-prob_test)
chosen_rows = {"highest risk": order_by_risk[0],
               "near the median": order_by_risk[len(order_by_risk) // 2],
               "lowest risk": order_by_risk[-1]}

lines += ["", "## SHAP: which clues drive the cancellation score", "",
          "Top 5 features by mean absolute SHAP value (test set):", "",
          "| rank | feature | mean abs SHAP |", "|---|---|---|"]
lines += [f"| {i + 1} | {n} | {v:.4f} |" for i, (n, v) in enumerate(global_top5.items())]
lines += ["", "## Three test orders explained", ""]
for label, i in chosen_rows.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, "SHAP additivity failed"
    top3 = pd.Series(sv[i], index=shap_names).sort_values(key=np.abs, ascending=False).head(3)
    lines += [f"**{label}** (order_id {test['order_id'].iloc[i]}, probability {prob_test[i]:.4f}, "
              f"actual cancelled = {y_test.iloc[i]})", "",
              f"- base value {base:.4f} + sum of SHAP {sv[i].sum():.4f} = {total:.4f}; "
              f"model raw output {margin[i]:.4f} (assertion passed)"]
    lines += [f"- {n}: {v:+.4f}" for n, v in top3.items()] + [""]
print("SHAP additivity assertion passed for all three orders")
print("\n".join(lines[-26:]))

# ---- keep this block LAST: it adds your own notes to the report ----
if os.path.exists("docs/partB_cancel_notes.md"):
    with open("docs/partB_cancel_notes.md", encoding="utf-8") as f:
        lines += ["", f.read()]
os.makedirs("reports", exist_ok=True)
with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))