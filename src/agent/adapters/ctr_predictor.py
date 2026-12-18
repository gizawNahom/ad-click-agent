"""predict_ctr tool: scores one real impression from the out-of-time test day."""
import duckdb
import joblib
import pandas as pd

from src.calibrate import apply_platt
from src.features import TEST_DAY, transform

TRAIN_CLICK_RATE = 0.1706  # click rate on train days (21-28) of the 1% sample


class PredictCtrTool:
    name = "predict_ctr"
    description = (
        "Predict the click probability of one impression from the test day (day 30). "
        "Find an `id` with run_sql first (hour >= 14103000)."
    )
    parameters = {
        "properties": {"id": {"type": "string", "description": "id of a day-30 row in ctr"}},
        "required": ["id"],
    }

    def __init__(self, fetch_row, score, test_day=TEST_DAY, base_rate=TRAIN_CLICK_RATE):
        self.fetch_row = fetch_row  # id -> row dict, or None
        self.score = score  # row dict -> probability
        self.test_day = test_day
        self.base_rate = base_rate

    def run(self, args: dict) -> dict:
        row = self.fetch_row(str(args["id"]))
        if row is None:
            return {"error": "No impression with that id in the ctr table."}
        if row["hour"] // 100 != self.test_day:
            return {"error": "predict_ctr only scores test-day rows (hour >= 14103000)."}
        return {
            "probability": round(self.score(row), 4),
            "base_rate": self.base_rate,
            "note": "Out-of-time row. Test AUC 0.715: treat as a ranking score, "
            "not an exact probability.",
        }


def build_ctr_predictor(db_path="data/avazu.duckdb", model_path="models/best_ctr_model.joblib"):
    """Wire the real DB and the saved model into the tool."""
    saved = joblib.load(model_path)
    con = duckdb.connect(db_path, read_only=True)

    def fetch_row(impression_id):
        df = con.execute("SELECT * FROM ctr WHERE id = ?", [impression_id]).df()
        return None if df.empty else df.iloc[0].to_dict()

    def score(row):
        df = pd.DataFrame([row]).infer_objects()  # one row, numeric dtypes restored
        df["hour_of_day"] = df["hour"] % 100
        X = transform(df, saved["counts"], saved["onehot"])
        p = saved["model"].predict_proba(X)[:, 1]
        if saved.get("platt") is not None:  # V2 file has a calibrator; the V1 file does not
            p = apply_platt(saved["platt"], p)
        return float(p[0])

    return PredictCtrTool(fetch_row, score)
