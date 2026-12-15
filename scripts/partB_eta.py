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