"""V2 calibration: Platt scaling on top of the tuned model. Fit on day 29, check on day 30.

Usage (from repo root): python -m src.calibrate <avazu.duckdb>   # needs results/tuning.json
"""
import json
import os
import sys

import duckdb
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import TEST_DAY, VALID_DAY, fit_encoders, transform
from src.tune import calibration, fit_and_score, scores


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(p, y):
    """Learn a, b in: calibrated = sigmoid(a * logit(p) + b). Two numbers, so little room to overfit."""
    return LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)  # C huge = no regularization


def apply_platt(platt, p):
    return platt.predict_proba(logit(p).reshape(-1, 1))[:, 1]


if __name__ == "__main__":
    best = json.load(open("results/tuning.json"))["best"]["params"]
    df = duckdb.connect(sys.argv[1], read_only=True).execute("SELECT * FROM ctr").df()
    df["hour_of_day"] = df["hour"] % 100
    day = df["hour"] // 100
    train, valid, test = df[day < VALID_DAY], df[day == VALID_DAY], df[day == TEST_DAY]

    # Same model as tune.py's final fit (deterministic: random_state=42).
    counts, onehot = fit_encoders(train)
    X_valid, X_test = transform(valid, counts, onehot), transform(test, counts, onehot)
    model, _ = fit_and_score(best, transform(train, counts, onehot), train["click"], X_valid, valid["click"])

    # Calibrator learns on day 29 only. (Day 29 also picked the tree count: a small reuse, stated as a limit.)
    platt = fit_platt(model.predict_proba(X_valid)[:, 1], valid["click"])
    raw = model.predict_proba(X_test)[:, 1]
    cal = apply_platt(platt, raw)

    out = {"platt_a": float(platt.coef_[0][0]), "platt_b": float(platt.intercept_[0]),
           "actual_ctr": float(test["click"].mean())}
    for name, p in [("raw", raw), ("platt", cal)]:
        out[name] = {**scores(test["click"], p), "mean_predicted": float(p.mean()),
                     "buckets": calibration(test["click"], p)}
        print(f"{name:5s} AUC={out[name]['auc']:.4f} logloss={out[name]['logloss']:.4f} "
              f"mean predicted={p.mean():.4f} (actual {out['actual_ctr']:.4f})")
    for r, c in zip(out["raw"]["buckets"], out["platt"]["buckets"]):
        print(f"  raw {r['mean_predicted']:.3f} -> platt {c['mean_predicted']:.3f}   actual {c['actual_ctr']:.3f}")

    with open("results/calibration.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote results/calibration.json")

    # The agent's predict_ctr tool loads this file: tuned model + its encoders + the Platt step.
    os.makedirs("models", exist_ok=True)
    joblib.dump({"name": "lightgbm_v2_tuned_platt", "model": model, "counts": counts,
                 "onehot": onehot, "platt": platt}, "models/best_ctr_model.joblib")
    print("saved models/best_ctr_model.joblib")
