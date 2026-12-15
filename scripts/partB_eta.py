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

# ---- keep this block LAST: it adds your own notes to the report ----
with open("docs/partB_eta_notes.md", encoding="utf-8") as f:
    notes = f.read()
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write("\n" + notes + "\n")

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

