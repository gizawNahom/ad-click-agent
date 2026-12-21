"""run_sql tool: free SQL on DuckDB, made safe by limits the DB itself enforces."""
import threading
from decimal import Decimal

import duckdb


class RunSqlTool:
    name = "run_sql"
    description = (
        "Run one read-only SQL query on the DuckDB table `ctr`. "
        "At most 50 rows are returned, so aggregate (GROUP BY, COUNT) in SQL."
    )
    parameters = {
        "properties": {"query": {"type": "string", "description": "A SQL SELECT query"}},
        "required": ["query"],
    }

    def __init__(self, db_path="data/avazu.duckdb", max_rows=50, timeout_seconds=10):
        self.db_path = db_path
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.con = self._open_readonly()  # once: DuckDB settings belong to the shared instance

    def run(self, args: dict) -> dict:
        """Never raises: errors come back as text for the model."""
        con = self.con.cursor()  # one cursor per query, so each can be interrupted alone
        timer = threading.Timer(self.timeout_seconds, con.interrupt)  # cancels the query
        timer.start()
        try:
            return self._fetch(con, args["query"])
        except duckdb.InterruptException:
            return {"error": f"Query timed out after {self.timeout_seconds}s. Simplify it."}
        except Exception as e:  # bad SQL, write attempt, blocked file access...
            return {"error": str(e)[:500]}
        finally:
            timer.cancel()
            con.close()

    def _open_readonly(self):
        con = duckdb.connect(self.db_path, read_only=True)  # DB refuses writes
        con.execute("SET enable_external_access=false")  # no read_csv('/etc/...')
        con.execute("SET lock_configuration=true")  # model cannot undo the line above
        return con

    def _fetch(self, con, query: str) -> dict:
        cursor = con.execute(query)
        rows = cursor.fetchmany(self.max_rows + 1)  # one extra row shows we cut
        truncated = len(rows) > self.max_rows
        return {
            "columns": [c[0] for c in cursor.description],
            "rows": [[_plain(v) for v in r] for r in rows[: self.max_rows]],
            "truncated": truncated,
            "note": f"Only the first {self.max_rows} rows are returned." if truncated else "",
        }


def _plain(value):
    """SUM(x) * 0.5 gives a Decimal, which cannot be sent to the model as JSON. A float can."""
    return float(value) if isinstance(value, Decimal) else value
