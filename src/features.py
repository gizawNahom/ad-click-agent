"""Split Avazu by time and encode features. Everything is LEARNED on train days only.

Split (by day, never random):  days 21-28 train | day 29 validation | day 30 test
"""
import duckdb
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

TRAIN_LAST_DAY, VALID_DAY, TEST_DAY = 141028, 141029, 141030

DROP = ["id", "device_ip"]  # id: no meaning. device_ip: ~84% of values appear once.
ONEHOT = ["banner_pos", "site_category", "app_category", "device_type",
          "device_conn_type", "C1", "C15", "C16", "C18"]  # few distinct values
FREQ = ["site_id", "site_domain", "app_id", "app_domain", "device_id",
        "device_model", "C14", "C17", "C19", "C20", "C21"]  # many distinct values


def load_split(db_path):
    df = duckdb.connect(db_path, read_only=True).execute("SELECT * FROM ctr").df()
    day = df["hour"] // 100
    df["hour_of_day"] = df["hour"] % 100
    train = df[day <= TRAIN_LAST_DAY]
    valid = df[day == VALID_DAY]
    test = df[day == TEST_DAY]
    return train, valid, test


def time_folds(days, valid_days):
    """Expanding-window folds: each validation day trains on ALL days strictly before it.

    time_folds([21..29], [27, 28, 29]) -> [([21..26], 27), ([21..27], 28), ([21..28], 29)]
    """
    days = sorted(days)
    folds = []
    for v in valid_days:
        if v not in days:
            raise ValueError(f"validation day {v} is not in the data")
        train_days = [d for d in days if d < v]
        if not train_days:
            raise ValueError(f"validation day {v} has no earlier days to train on")
        folds.append((train_days, v))
    return folds


def fit_encoders(train):
    """Learn from train only: value counts for FREQ columns, categories for ONEHOT."""
    counts = {c: train[c].value_counts() for c in FREQ}
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    onehot.fit(train[ONEHOT].astype(str))
    return counts, onehot


def transform(df, counts, onehot):
    """Values never seen in train get count 0 (log1p(0) = 0)."""
    freq = pd.DataFrame({f"{c}_freq": np.log1p(df[c].map(counts[c]).fillna(0)) for c in FREQ})
    oh = pd.DataFrame(onehot.transform(df[ONEHOT].astype(str)),
                      columns=onehot.get_feature_names_out(), index=df.index)
    return pd.concat([freq, oh, df[["hour_of_day"]]], axis=1)


if __name__ == "__main__":
    import sys
    train, valid, test = load_split(sys.argv[1])
    counts, onehot = fit_encoders(train)
    for name, d in [("train", train), ("valid", valid), ("test", test)]:
        X = transform(d, counts, onehot)
        print(name, X.shape, "click_rate", round(d["click"].mean(), 4))
