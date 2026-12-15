import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features, eta_split, make_preprocessing

np.random.seed(42)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
target = "delivery_time_min"


def rmse(actual, guess):
    return float(np.sqrt(mean_squared_error(actual, guess)))


# counts from training orders only; they travel inside the pipeline
freq_counts = train["restaurant_id"].value_counts().to_dict()


def make_linear():
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessing(drop_first=True)),
        ("model", LinearRegression()),
    ])


# baseline: guess the training average for every order
baseline_guess = train[target].mean()
baseline_test_rmse = rmse(test[target], np.full(len(test), baseline_guess))
target_rmse = 0.7 * baseline_test_rmse

# practice quiz: fit on 80% of train, check on the other 20%
fit_part, val_part = eta_split(train)
baseline_val_rmse = rmse(val_part[target], np.full(len(val_part), fit_part[target].mean()))
linear = make_linear().fit(fit_part, fit_part[target])
linear_val_rmse = rmse(val_part[target], linear.predict(val_part))

# check the linear design has full rank
full = make_linear()
X = full[:-1].fit_transform(train)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))

lines = [
    "# Stage 1: delivery-time (ETA) model", "",
    "Target: delivery_time_min. Problem: regression. Success metric: RMSE (minutes).", "",
    "| item | value |", "|---|---|",
    f"| baseline (train mean = {baseline_guess:.2f} min), test RMSE | {baseline_test_rmse:.3f} |",
    f"| success target: test RMSE at most | {target_rmse:.3f} (30% below baseline) |",
    f"| baseline RMSE on practice quiz | {baseline_val_rmse:.3f} |",
    f"| linear regression RMSE on practice quiz | {linear_val_rmse:.3f} |",
    f"| design matrix rank / columns incl. intercept | {rank} / {X.shape[1] + 1} |",
]
with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- k-nearest neighbours (choose k by 5-fold cross-validation) ----
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

cv = KFold(n_splits=5, shuffle=True, random_state=42)


def make_knn(k):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessing(drop_first=False)),
        ("model", KNeighborsRegressor(n_neighbors=k)),
    ])


knn_rows = []
for k in range(3, 32, 2):
    scores = cross_val_score(make_knn(k), train, train[target], cv=cv,
                             scoring="neg_root_mean_squared_error")
    knn_rows.append((k, -scores.mean(), scores.std()))
best_k = min(knn_rows, key=lambda row: row[1])[0]
knn_val_rmse = rmse(val_part[target], make_knn(best_k).fit(fit_part, fit_part[target]).predict(val_part))

# ---- the linear model's three biggest coefficients ----
names = linear.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(linear.named_steps["model"].coef_, index=names)
top3 = coefs.loc[coefs.abs().sort_values(ascending=False).index[:3]]

more = ["", "## k-nearest neighbours: 5-fold cross-validation", "",
        "| k | mean RMSE | std across folds |", "|---|---|---|"]
more += [f"| {k} | {m:.3f} | {s:.3f} |" for k, m, s in knn_rows]
more += ["", f"Best k = {best_k}. RMSE on practice quiz with this k: {knn_val_rmse:.3f}.",
         "", "## Linear regression: three largest coefficients", "",
         "| feature | coefficient |", "|---|---|"]
more += [f"| {n} | {c:.3f} |" for n, c in top3.items()]
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n".join(more) + "\n")
print("\n".join(more))

# ---- Ridge, Lasso, ElasticNet (choose alpha by cross-validation) ----
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV


def make_reg(model):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessing(drop_first=True)),
        ("model", model),
    ])


grids = {
    "Ridge": (Ridge(), np.logspace(-3, 3, 10)),
    "Lasso": (Lasso(max_iter=20000), np.logspace(-4, 1, 10)),
    "ElasticNet": (ElasticNet(l1_ratio=0.5, max_iter=20000), np.logspace(-4, 1, 10)),
}
reg_rows, chosen = [], {}
for name, (est, grid) in grids.items():
    search = GridSearchCV(make_reg(est), {"model__alpha": grid}, cv=cv,
                          scoring="neg_root_mean_squared_error")
    search.fit(train, train[target])
    best_alpha = search.best_params_["model__alpha"]
    refit = make_reg(est.set_params(alpha=best_alpha)).fit(fit_part, fit_part[target])
    val = rmse(val_part[target], refit.predict(val_part))
    reg_rows.append((name, best_alpha, -search.best_score_, val))
    chosen[name] = search.best_estimator_

# which clues did Lasso switch off?
lasso_names = chosen["Lasso"].named_steps["prep"].get_feature_names_out()
lasso_coefs = chosen["Lasso"].named_steps["model"].coef_
zeroed = [n for n, c in zip(lasso_names, lasso_coefs) if c == 0]

more = ["", "## Regularisation: alpha chosen by 5-fold cross-validation", "",
        "Grid: 10 values on a log scale (Ridge 0.001 to 1000, others 0.0001 to 10).", "",
        "| model | best alpha | cross-validated RMSE | practice-quiz RMSE |", "|---|---|---|---|"]
more += [f"| {n} | {a:.4g} | {c:.3f} | {v:.3f} |" for n, a, c, v in reg_rows]
more += ["", f"Lasso set {len(zeroed)} of {len(lasso_coefs)} coefficients exactly to zero.",
         "A zeroed dummy means that category is no different from its baseline category.", ""]
more += ["- " + n for n in zeroed] if zeroed else ["- (none)"]
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n".join(more) + "\n")
print("\n".join(more))

    # ---- random forest and XGBoost (trees) ----
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

tree_prep = Pipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("prep", make_preprocessing(drop_first=False)),
])
X_fit = tree_prep.fit_transform(fit_part)      # learns only from the 80% part
X_val = tree_prep.transform(val_part)
y_fit, y_val = fit_part[target], val_part[target]
tree_names = tree_prep.named_steps["prep"].get_feature_names_out()

forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                               n_jobs=-1, random_state=42).fit(X_fit, y_fit)
forest_val_rmse = rmse(y_val, forest.predict(X_val))
forest_val_r2 = r2_score(y_val, forest.predict(X_val))

xgb = XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                   early_stopping_rounds=30, random_state=42, n_jobs=-1)
xgb.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
xgb_val_rmse = rmse(y_val, xgb.predict(X_val))

impurity = pd.Series(forest.feature_importances_, index=tree_names).nlargest(5)
perm = permutation_importance(forest, X_val, y_val, n_repeats=5, random_state=42, n_jobs=-1)
permutation = pd.Series(perm.importances_mean, index=tree_names).nlargest(5)

more = ["", "## Tree models (fit on 80% part, checked on the 20% practice quiz)", "",
        "| model | practice-quiz RMSE | note |", "|---|---|---|",
        f"| Random forest (200 trees, min_samples_leaf=10) | {forest_val_rmse:.3f} | |",
        f"| XGBoost | {xgb_val_rmse:.3f} | best iteration = {xgb.best_iteration} |",
        "", "Random forest R-squared:", "",
        "| out-of-bag R2 | practice-quiz R2 |", "|---|---|",
        f"| {forest.oob_score_:.4f} | {forest_val_r2:.4f} |",
        "", "## Random forest: top 5 features by two methods", "",
        "| rank | impurity importance | value | permutation importance | value |", "|---|---|---|---|---|"]
for i in range(5):
    more.append(f"| {i + 1} | {impurity.index[i]} | {impurity.iloc[i]:.4f} | "
                f"{permutation.index[i]} | {permutation.iloc[i]:.4f} |")
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n".join(more) + "\n")
print("\n".join(more))

# ---- tuning, experiment log, final model ----
import hashlib
import json
import joblib
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

scoring = "neg_root_mean_squared_error"


def make_pipe(model, drop_first):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessing(drop_first=drop_first)),
        ("model", model),
    ])


runs = []

# 1) fixed settings chosen earlier
alpha_of = {n: a for n, a, _, _ in reg_rows}
fixed = [
    ("Linear regression", make_pipe(LinearRegression(), True), {}),
    ("kNN", make_pipe(KNeighborsRegressor(n_neighbors=best_k), False), {"k": best_k}),
    ("Ridge", make_pipe(Ridge(alpha=alpha_of["Ridge"]), True), {"alpha": alpha_of["Ridge"]}),
    ("Lasso", make_pipe(Lasso(alpha=alpha_of["Lasso"], max_iter=20000), True),
     {"alpha": alpha_of["Lasso"]}),
    ("ElasticNet", make_pipe(ElasticNet(alpha=alpha_of["ElasticNet"], l1_ratio=0.5, max_iter=20000), True),
     {"alpha": alpha_of["ElasticNet"], "l1_ratio": 0.5}),
]
for name, pipe_, params in fixed:
    s = cross_val_score(pipe_, train, train[target], cv=cv, scoring=scoring)
    runs.append(dict(model=name, pipe=pipe_, params=params, cv_mean=-s.mean(), cv_std=s.std(),
                     notes="fixed settings from earlier steps"))


def add_search(name, search, note):
    search.fit(train, train[target])
    res = search.cv_results_
    for params, m, s in zip(res["params"], res["mean_test_score"], res["std_test_score"]):
        p = clone(search.estimator).set_params(**params)
        runs.append(dict(model=name, pipe=p, params={k.replace("model__", ""): v for k, v in params.items()},
                         cv_mean=-m, cv_std=s, notes=note))


# 2) exhaustive grid search: random forest (no early stopping anywhere in cross-validation)
add_search("Random forest", GridSearchCV(
    make_pipe(RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42), False),
    {"model__max_depth": [8, 12, None], "model__min_samples_leaf": [5, 10]},
    cv=cv, scoring=scoring, refit=False), "grid search")

# 3) randomised search: XGBoost, 20 sampled configurations
add_search("XGBoost", RandomizedSearchCV(
    make_pipe(XGBRegressor(random_state=42, n_jobs=-1), False),
    {"model__n_estimators": randint(100, 500), "model__learning_rate": uniform(0.03, 0.14),
     "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
     "model__min_child_weight": randint(1, 10)},
    n_iter=20, cv=cv, scoring=scoring, random_state=42, refit=False), "randomised search")

# practice-quiz error for every run: fit on the 80% part only
for r in runs:
    r["val"] = rmse(val_part[target], clone(r["pipe"]).fit(fit_part, fit_part[target]).predict(val_part))

# choose by cross-validation error; the test set plays no part
best = min(runs, key=lambda r: r["cv_mean"])
final = clone(best["pipe"]).fit(train, train[target])
test_pred = final.predict(test)                    # the one and only test evaluation
test_rmse = rmse(test[target], test_pred)
test_mae = float(mean_absolute_error(test[target], test_pred))
test_r2 = float(r2_score(test[target], test_pred))

data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()


def as_json(params):
    return json.dumps(params, default=lambda o: o.item() if hasattr(o, "item") else str(o))


rows = [dict(run_id=f"R{i:02d}", model=r["model"], data_version=data_version,
             params_json=as_json(r["params"]), cv_rmse_mean=round(r["cv_mean"], 4),
             cv_rmse_std=round(r["cv_std"], 4), val_rmse=round(r["val"], 4),
             test_rmse=None, test_mae=None, test_r2=None, notes=r["notes"])
        for i, r in enumerate(runs, 1)]
rows.append(dict(run_id="FINAL", model=best["model"], data_version=data_version,
                 params_json=as_json(best["params"]), cv_rmse_mean=round(best["cv_mean"], 4),
                 cv_rmse_std=round(best["cv_std"], 4), val_rmse=round(best["val"], 4),
                 test_rmse=round(test_rmse, 4), test_mae=round(test_mae, 4), test_r2=round(test_r2, 4),
                 notes="chosen by lowest cv_rmse_mean; refit on the whole training set"))
os.makedirs("experiments", exist_ok=True)
pd.DataFrame(rows).to_csv("experiments/experiment_log.csv", index=False, lineterminator="\n")

# save the model, check it loads and predicts five test rows
os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
model_hash = hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest()
check = joblib.load("models/eta_pipeline.joblib").predict(test.head(5))

top5 = sorted(runs, key=lambda r: r["cv_mean"])[:5]
more = ["", "## Experiment log and final model", "",
        f"{len(runs)} runs plus one FINAL row are in experiments/experiment_log.csv.",
        f"data_version (SHA-256 of data/train.csv): {data_version}", "",
        "Five best runs by cross-validation RMSE:", "",
        "| model | settings | cv RMSE | practice-quiz RMSE |", "|---|---|---|---|"]
more += [f"| {r['model']} | {as_json(r['params'])} | {r['cv_mean']:.3f} | {r['val']:.3f} |" for r in top5]
more += ["", f"Chosen model: {best['model']} {as_json(best['params'])}.", "",
         "| FINAL (test set, used once) | value |", "|---|---|",
         f"| test RMSE | {test_rmse:.3f} |", f"| test MAE | {test_mae:.3f} |",
         f"| test R-squared | {test_r2:.4f} |",
         f"| baseline test RMSE | {baseline_test_rmse:.3f} |",
         f"| reduction vs baseline | {100 * (1 - test_rmse / baseline_test_rmse):.1f}% (target: at least 30%) |",
         f"| 30% target met | {'yes' if test_rmse <= target_rmse else 'NO'} |", "",
         f"models/eta_pipeline.joblib: {size_mb:.2f} MB, SHA-256 {model_hash}",
         "A model file must never be loaded from an untrusted source, because loading can run code.",
         f"First five test predictions from the reloaded file: {[round(float(v), 1) for v in check]}"]
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n".join(more) + "\n")
print("\n".join(more))

# ---- leakage register, residuals and segment errors (test set, reporting only) ----
register = [
    "", "## Leakage register: columns of orders.csv", "",
    "| column | used? | reason |", "|---|---|---|",
    "| order_id | no | just an identifier, it carries no information about the order |",
    "| customer_id | no | an identifier; customer details are not used in this model |",
    "| restaurant_id | joined | used to attach restaurant details and the restaurant order count |",
    "| delivery_time_min | no | it is the target we predict |",
    "| cancelled | no | known only after the order ends, so it would be cheating |",
    "| refund_issued | no | recorded after the order outcome, so it would be cheating |",
    "| prep_time_min | yes | see the decision below |",
    "| rider_load | yes | see the decision below |",
    "| all other columns | yes | known when the order is placed |",
    "",
    "**Decision for prep_time_min:** kept. We treat it as the kitchen's prep-time estimate, "
    "which is available once the restaurant accepts the order, and we show the delivery time "
    "after that point. If the estimate had to be shown before the restaurant accepts, this "
    "column would have to be removed and the model retrained.",
    "",
    "**Decision for rider_load:** kept. The number of orders already assigned to the rider is "
    "known when a rider is assigned, and we show the estimate after that point.",
    "",
    "The serving feature list in Part E follows these two decisions.",
]

resid = test[target].to_numpy() - test_pred          # actual minus predicted
seg = test.assign(resid=resid)
labels = ["short (up to 3 km)", "medium (3 to 6 km)", "long (over 6 km)"]
seg["band"] = pd.cut(seg["distance_km"], bins=[0, 3, 6, np.inf], labels=labels)


def seg_row(label, g):
    r = g["resid"].to_numpy()
    return f"| {label} | {len(g)} | {np.sqrt(np.mean(r ** 2)):.3f} | {r.std(ddof=1):.3f} |"


head = ["| group | orders | RMSE (min) | residual std (min) |", "|---|---|---|---|"]
more = register + ["", "## Residuals on the test set (actual minus predicted)", "",
                   f"Mean = {resid.mean():.3f} minutes, standard deviation = {resid.std(ddof=1):.3f} minutes.",
                   "", "## RMSE by city", ""] + head
more += [seg_row(c, g) for c, g in seg.groupby("city")]
more += ["", "## RMSE by distance band (cut points 3 km and 6 km)", ""] + head
more += [seg_row(b, seg[seg["band"] == b]) for b in labels]
more += [seg_row("distance missing", seg[seg["distance_km"].isna()])]
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n".join(more) + "\n")
print("\n".join(more))

# ---- keep this block LAST: it adds your own notes to the report ----
with open("docs/partB_eta_notes.md", encoding="utf-8") as f:
    notes = f.read()
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n" + notes + "\n")



