import argparse
import os
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

import src.features  # noqa: F401

MIN_MINORITY_SHARE = 0.05     # configurable: see the note in the report
EXPECTED_FEATURES = 35


def data_gate(train_path, min_minority=MIN_MINORITY_SHARE):
    reasons = []
    train = pd.read_csv(train_path)
    front = Pipeline(joblib.load("models/cancel_pipeline.joblib").steps[:-1])
    X = front.transform(train)                      # uses the saved imputation, scaling, encoding
    if np.isnan(X).any():
        reasons.append("missing values remain after the pipeline's imputation")
    if X.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {X.shape[1]} but expected {EXPECTED_FEATURES}")
    if set(train["cancelled"].unique()) - {0, 1}:
        reasons.append("cancelled is not binary")
    names = front.named_steps["prep"].get_feature_names_out()
    constant = [n for n, s in zip(names, np.nanstd(X, axis=0)) if s < 1e-12]
    if constant:
        reasons.append("constant feature(s): " + ", ".join(constant))
    share = train["cancelled"].mean()
    if share < min_minority:
        reasons.append(f"minority-class share {share:.4f} is below {min_minority}")
    return reasons


def model_gate():
    reasons = []
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib").predict(test)
    rmse = float(np.sqrt(np.mean((test["delivery_time_min"] - eta) ** 2)))
    base = float(np.sqrt(np.mean((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)))
    if rmse > 0.7 * base:
        reasons.append(f"ETA test RMSE {rmse:.3f} is not 30% below baseline {base:.3f}")
    prob = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
    if np.isnan(prob).any():
        reasons.append("cancel probabilities contain NaN")
    else:
        pr, rate = average_precision_score(test["cancelled"], prob), test["cancelled"].mean()
        if pr < 2 * rate:
            reasons.append(f"cancel PR-AUC {pr:.4f} is below twice the positive rate {rate:.4f}")
    return reasons


def output_gate():
    reasons = []
    test = pd.read_csv("data/test.csv")
    eta = joblib.load("models/eta_pipeline.joblib").predict(test)
    if not (eta > 0).all():
        reasons.append("some ETA predictions are not positive")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    t = __import__("json").load(open("models/cancel_threshold.json"))["threshold"]
    labels = set((cancel.predict_proba(test)[:, 1] >= t).astype(int))
    if not labels <= {0, 1}:
        reasons.append("cancel-risk labels are not only 0 or 1")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--demo-fail", action="store_true",
                    help="use a copy of the training data in which distance_km is constant")
    args = ap.parse_args()
    path = args.train
    if args.demo_fail:
        df = pd.read_csv("data/train.csv")
        df["distance_km"] = 5.0
        path = os.path.join(tempfile.mkdtemp(), "train_constant.csv")
        df.to_csv(path, index=False)
    results = {"data-quality gate": data_gate(path), "model gate": model_gate(), "output gate": output_gate()}
    failed = False
    for name, reasons in results.items():
        print(f"{name}: {'PASS' if not reasons else 'FAIL'}")
        for r in reasons:
            print("   reason:", r)
        failed = failed or bool(reasons)
    print("EXIT STATUS:", 1 if failed else 0)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()