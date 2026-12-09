"""Sample ~1% of Avazu train rows, sort by hour, store in DuckDB.

Usage: python -I src/sample_avazu.py <train.gz> <out.duckdb> [percent]

Sampling is random per row (Bernoulli) so every hour is represented.
The TRAIN/TEST split happens later and is by time, never random.
"""
import sys

import duckdb

src, out = sys.argv[1], sys.argv[2]
pct = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

con = duckdb.connect(out)
con.execute("DROP TABLE IF EXISTS ctr")
# id overflows a normal int, and we never do math on it, so read it as text.
# hour looks like 14102100 = 2014-10-21 00:00 (YYMMDDHH).
con.execute(f"""
    CREATE TABLE ctr AS
    SELECT * FROM read_csv('{src}', types={{'id': 'VARCHAR', 'hour': 'BIGINT'}})
    USING SAMPLE {pct}% (bernoulli, 42)
    ORDER BY hour
""")
n, rate = con.execute("SELECT count(*), avg(click) FROM ctr").fetchone()
print(f"rows={n} click_rate={rate:.4f}")
