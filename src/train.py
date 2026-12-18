"""Train and evaluate V1 models. Choose on VALIDATION; touch TEST only for the final number.

Usage (from repo root): python -m src.train <avazu.duckdb>
"""
import os
import sys

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import fit_encoders, load_split, transform


def report(name, y, p):
    pred = (p >= 0.5).astype(int)  # default 0.5 threshold; only ~17% of rows are clicks
    print(f"{name}: AUC={roc_auc_score(y, p):.4f} logloss={log_loss(y, p):.4f} "
          f"precision={precision_score(y, pred, zero_division=0):.3f} "
          f"recall={recall_score(y, pred):.3f}")


if __name__ == "__main__":
    train, valid, test = load_split(sys.argv[1])
    counts, onehot = fit_encoders(train)
    X_train, X_valid = transform(train, counts, onehot), transform(valid, counts, onehot)
    y_train, y_valid = train["click"], valid["click"]

    # Baseline: always predict the train click rate.
    report("constant", y_valid, np.full(len(y_valid), y_train.mean()))

    # Scaling matters for logistic regression: the log-count columns are on a bigger scale than 0/1 columns.
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    lr.fit(X_train, y_train)
    report("logreg", y_valid, lr.predict_proba(X_valid)[:, 1])

    # Trees split on thresholds, so no scaling is needed. Default settings (tuning is V2).
    gbm = LGBMClassifier(random_state=42, verbose=-1)
    gbm.fit(X_train, y_train)
    report("lightgbm", y_valid, gbm.predict_proba(X_valid)[:, 1])

    # Pick the winner on VALIDATION AUC, then look at TEST exactly once.
    models = {"logreg": lr, "lightgbm": gbm}
    best = max(models, key=lambda m: roc_auc_score(y_valid, models[m].predict_proba(X_valid)[:, 1]))
    X_test = transform(test, counts, onehot)
    report(f"TEST ({best})", test["click"], models[best].predict_proba(X_test)[:, 1])

    # Save model + encoders together: predict_ctr needs both to featurize raw rows.
    os.makedirs("models", exist_ok=True)
    joblib.dump({"name": best, "model": models[best], "counts": counts, "onehot": onehot},
                "models/best_ctr_model.joblib")
    print("saved models/best_ctr_model.joblib")
