import os

import duckdb
import pytest

from src.agent.adapters.ctr_predictor import PredictCtrTool, build_ctr_predictor

ROWS = {"a": {"hour": 14103005}, "b": {"hour": 14102805}}


def make_tool():
    return PredictCtrTool(ROWS.get, lambda row: 0.123456, test_day=141030, base_rate=0.17)


def test_scores_a_test_day_row():
    result = make_tool().run({"id": "a"})
    assert result["probability"] == 0.1235 and result["base_rate"] == 0.17
    assert "ranking score" in result["note"]


def test_unknown_id_returns_error():
    assert "No impression" in make_tool().run({"id": "zzz"})["error"]


def test_non_test_day_row_is_refused():
    assert "test-day" in make_tool().run({"id": "b"})["error"]


def test_numeric_id_is_accepted_as_string():
    tool = PredictCtrTool({"1": {"hour": 14103000}}.get, lambda row: 0.5, 141030, 0.17)
    assert tool.run({"id": 1})["probability"] == 0.5


@pytest.mark.skipif(not (os.path.exists("models/best_ctr_model.joblib") and os.path.exists("data/avazu.duckdb")),
                    reason="model or data not here")
def test_real_wiring_scores_a_real_test_row():
    tool = build_ctr_predictor()
    row_id = duckdb.connect("data/avazu.duckdb", read_only=True).execute(
        "SELECT id FROM ctr WHERE hour >= 14103000 LIMIT 1").fetchone()[0]
    assert 0 < tool.run({"id": row_id})["probability"] < 1
