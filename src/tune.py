"""V2: tune LightGBM with random search, scored on expanding time folds. Test day 30 is used ONCE.

Usage (from repo root): python -m src.tune <avazu.duckdb> [n_trials]   # writes results/tuning.json
"""
import json
import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss, roc_auc_score

from src.features import TEST_DAY, fit_encoders, time_folds, transform

VALID_DAYS = [141027, 141028, 141029]
N_TRIALS = 60  # 1 - 0.95**60 ≈ 95% chance at least one trial lands in the top 5% of settings
MAX_TREES = 2000
SCHEDULE = {"learning_rate": 0.05, "n_estimators": MAX_TREES}  # early stopping picks the real count
COMMON = {"random_state": 42, "verbose": -1, "n_jobs": 12}
V1_TEST = {"auc": 0.693, "logloss": 0.4172}  # V1 = LightGBM defaults (lr 0.1, 100 trees), from train.py


def sample_params(rng):
    """One random trial. Log scale where the knob's effect spans orders of magnitude."""
    return {
        "num_leaves": int(np.exp(rng.uniform(np.log(15), np.log(255)))),  # more = more overfit
        "min_child_samples": int(np.exp(rng.uniform(np.log(20), np.log(500)))),  # more = less overfit
        "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),  # lambda_l2
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),  # feature_fraction
    }


def scores(y, p):
    return {"auc": float(roc_auc_score(y, p)), "logloss": float(log_loss(y, p))}


def fit_and_score(params, X_train, y_train, X_valid, y_valid):
    """Early stopping on AUC only (first_metric_only), watching the validation day.
    That makes the fold score slightly optimistic, but equally for every trial; test day stays clean."""
    model = LGBMClassifier(**COMMON, **SCHEDULE, **params)
    model.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid, eval_metric="auc",
              callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
    result = scores(y_valid, model.predict_proba(X_valid)[:, 1])
    result["trees"] = int(model.best_iteration_)
    result["hit_max_trees"] = result["trees"] >= MAX_TREES  # True = stopping never kicked in
    return model, result


def fit_v1(X_train, y_train, X_valid, y_valid):
    """Exactly V1: LightGBM defaults, no early stopping. Baseline for the gain split."""
    model = LGBMClassifier(**COMMON).fit(X_train, y_train)
    return scores(y_valid, model.predict_proba(X_valid)[:, 1])


def build_fold(df, day, train_days, valid_day):
    """Encoders are refit on each fold's train days, so the validation day never leaks into counts."""
    train, valid = df[day.isin(train_days)], df[day == valid_day]
    counts, onehot = fit_encoders(train)
    return (transform(train, counts, onehot), train["click"],
            transform(valid, counts, onehot), valid["click"])


def calibration(y, p, buckets=10):
    """Predicted vs actual CTR per bucket of predictions. Bids use p directly, so p must be honest."""
    groups = pd.DataFrame({"y": y.to_numpy(), "p": p}).groupby(pd.qcut(p, buckets, duplicates="drop"),
                                                               observed=True)
    return [{"mean_predicted": float(g["p"].mean()), "actual_ctr": float(g["y"].mean()), "rows": len(g)}
            for _, g in groups]


def summarize(name, fold_scores):
    aucs = [s["auc"] for s in fold_scores]
    return {"name": name, "folds": fold_scores, "mean_auc": float(np.mean(aucs)),
            "std_auc": float(np.std(aucs)),
            "mean_logloss": float(np.mean([s["logloss"] for s in fold_scores]))}


if __name__ == "__main__":
    n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else N_TRIALS
    df = duckdb.connect(sys.argv[1], read_only=True).execute("SELECT * FROM ctr").df()
    df["hour_of_day"] = df["hour"] % 100
    day = df["hour"] // 100
    days = sorted(int(d) for d in day.unique() if d < TEST_DAY)  # test day is never offered to CV

    folds = time_folds(days, VALID_DAYS)
    data = [build_fold(df, day, t, v) for t, v in folds]  # featurize once, reuse for every trial

    # Two baselines on the same folds split the gain: V1 -> new schedule -> searched knobs.
    v1 = summarize("v1_defaults", [fit_v1(*d) for d in data])
    schedule = summarize("defaults_lr0.05_early_stop", [fit_and_score({}, *d)[1] for d in data])
    for b in (v1, schedule):
        print(f"{b['name']:28s} mean AUC {b['mean_auc']:.4f} ± {b['std_auc']:.4f}")

    rng = np.random.default_rng(42)
    trials = []
    for i in range(n_trials):
        start = time.time()
        params = sample_params(rng)
        t = summarize(f"trial_{i}", [fit_and_score(params, *d)[1] for d in data])
        t["params"] = params
        trials.append(t)
        flag = "  HIT MAX TREES" if any(f["hit_max_trees"] for f in t["folds"]) else ""
        print(f"trial {i:2d} mean AUC {t['mean_auc']:.4f} ± {t['std_auc']:.4f} "
              f"({time.time() - start:.0f}s){flag}  {params}")

    top5 = sorted(trials, key=lambda t: t["mean_auc"], reverse=True)[:5]
    best = top5[0]
    lead = best["mean_auc"] - top5[1]["mean_auc"] if len(top5) > 1 else float("nan")
    print(f"\nBEST {best['name']}: {best['mean_auc']:.4f} ± {best['std_auc']:.4f}  "
          f"lead over #2: {lead:.4f} ({'tie: lead < std' if lead < best['std_auc'] else 'clear win'})")

    if n_trials != N_TRIALS:
        sys.exit("smoke run: stopping before the test day, so day 30 is still unseen")

    # The one look at TEST: train on 21-28, early-stop on 29 (same data as V1), score day 30.
    train, valid, test = df[day <= 141028], df[day == 141029], df[day == TEST_DAY]
    counts, onehot = fit_encoders(train)
    model, _ = fit_and_score(best["params"], transform(train, counts, onehot), train["click"],
                             transform(valid, counts, onehot), valid["click"])
    p_test = model.predict_proba(transform(test, counts, onehot))[:, 1]
    test_tuned = scores(test["click"], p_test)
    print(f"TEST tuned: AUC={test_tuned['auc']:.4f} logloss={test_tuned['logloss']:.4f}  "
          f"(V1: {V1_TEST['auc']} / {V1_TEST['logloss']})")
    calib = calibration(test["click"], p_test)
    for c in calib:
        print(f"  predicted {c['mean_predicted']:.3f}  actual {c['actual_ctr']:.3f}  ({c['rows']} rows)")

    os.makedirs("results", exist_ok=True)
    with open("results/tuning.json", "w") as f:
        json.dump({"folds": [{"train_days": t, "valid_day": v} for t, v in folds],
                   "schedule": SCHEDULE, "baselines": [v1, schedule], "trials": trials,
                   "top5": [t["name"] for t in top5], "best": best, "lead_over_2nd": lead,
                   "test_tuned": test_tuned, "test_v1": V1_TEST, "test_calibration": calib},
                  f, indent=2)
    print("wrote results/tuning.json")
