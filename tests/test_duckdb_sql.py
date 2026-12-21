"""Adapter tests: a real, tiny DuckDB file in a temp dir. Still fast."""
import duckdb
import pytest

from src.agent.adapters.duckdb_sql import RunSqlTool


@pytest.fixture
def tool(tmp_path):
    path = str(tmp_path / "t.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE ctr AS SELECT i AS id FROM range(120) t(i)")
    con.close()
    return RunSqlTool(db_path=path, max_rows=50, timeout_seconds=1)


def test_returns_rows(tool):
    result = tool.run({"query": "SELECT COUNT(*) AS n FROM ctr"})
    assert result == {"columns": ["n"], "rows": [[120]], "truncated": False, "note": ""}


def test_caps_rows_and_flags_truncation(tool):
    result = tool.run({"query": "SELECT * FROM ctr"})
    assert len(result["rows"]) == 50 and result["truncated"] is True


def test_exactly_max_rows_is_not_truncated(tool):
    assert tool.run({"query": "SELECT * FROM ctr LIMIT 50"})["truncated"] is False


def test_write_is_refused_and_table_survives(tool):
    assert "read-only" in tool.run({"query": "DROP TABLE ctr"})["error"]
    assert tool.run({"query": "SELECT COUNT(*) FROM ctr"})["rows"] == [[120]]


def test_file_access_is_blocked(tool):
    assert "disabled" in tool.run({"query": "SELECT * FROM read_csv('/etc/passwd')"})["error"]


def test_model_cannot_unlock_settings(tool):
    assert "error" in tool.run({"query": "SET enable_external_access=true"})


def test_bad_sql_returns_error_text(tool):
    assert "error" in tool.run({"query": "SELEC oops"})


def test_slow_query_times_out(tool):
    result = tool.run({"query": "SELECT COUNT(*) FROM range(10000000000) a, range(1000000) b"})
    assert "timed out" in result["error"]


def test_works_when_another_connection_keeps_the_database_open(tool):
    other = duckdb.connect(tool.db_path, read_only=True)  # like predict_ctr's connection
    try:
        assert tool.run({"query": "SELECT COUNT(*) FROM ctr"})["rows"] == [[120]]
        assert tool.run({"query": "SELECT COUNT(*) FROM ctr"})["rows"] == [[120]]
    finally:
        other.close()


def test_decimal_results_become_floats_so_they_can_be_sent_as_json(tool):
    result = tool.run({"query": "SELECT SUM(id) * 0.5 AS total FROM ctr"})  # DECIMAL in DuckDB
    assert result["rows"] == [[3570.0]] and type(result["rows"][0][0]) is float
