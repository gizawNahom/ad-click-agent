"""The 10 eval questions. Expected answers come from reference SQL, run fresh each time."""
from dataclasses import dataclass

import duckdb

MIN_IMPRESSIONS = 100


@dataclass(frozen=True)
class Question:
    id: int
    text: str
    kind: str  # "number" or "ranking"
    sql: str  # number: one row, one column. ranking: rows (item, rate), best first
    top: int = 0  # ranking only: how many items the question asks for
    rule_sensitive: bool = False  # True if ignoring the 100-impression rule changes the answer
    group_column: str = ""  # ranking only: the column the items come from


def _rate_by(column: str, order: str, min_rows: int = MIN_IMPRESSIONS) -> str:
    return (
        f"SELECT {column}, AVG(click) AS rate FROM ctr GROUP BY {column} "
        f"HAVING COUNT(*) >= {min_rows} ORDER BY rate {order}, {column}"
    )


QUESTIONS = [
    Question(1, "How many impressions are in the data?", "number", "SELECT COUNT(*) FROM ctr"),
    Question(2, "What is the overall click rate?", "number", "SELECT AVG(click) FROM ctr"),
    Question(3, "What is the click rate of the busiest placement?", "number",
             "SELECT AVG(click) FROM ctr WHERE site_id = "
             "(SELECT site_id FROM ctr GROUP BY site_id ORDER BY COUNT(*) DESC LIMIT 1)"),
    Question(4, "What is the click rate on the last day (day 30)?", "number",
             "SELECT AVG(click) FROM ctr WHERE hour // 100 = 141030"),
    Question(5, "What is the click rate when banner_pos is 1?", "number",
             "SELECT AVG(click) FROM ctr WHERE banner_pos = 1"),
    Question(6, "How many placements have at least 100 impressions?", "number",
             f"SELECT COUNT(*) FROM (SELECT site_id FROM ctr GROUP BY site_id HAVING COUNT(*) >= {MIN_IMPRESSIONS})"),
    Question(7, "Which 3 placements have the highest click rate?", "ranking",
             _rate_by("site_id", "DESC"), top=3, rule_sensitive=True, group_column="site_id"),
    Question(8, "Which 7 placements have the lowest click rate?", "ranking",
             _rate_by("site_id", "ASC"), top=7, rule_sensitive=True, group_column="site_id"),
    Question(9, "Which 3 apps have the highest click rate?", "ranking",
             _rate_by("app_id", "DESC"), top=3, rule_sensitive=True, group_column="app_id"),
    Question(10, "Which 3 site categories have the most impressions?", "ranking",
             "SELECT site_category, COUNT(*) AS n FROM ctr GROUP BY site_category ORDER BY n DESC, site_category",
             top=3),
]


def expected_answer(question: Question, con) -> float | list[set]:
    """Number: the value. Ranking: groups best first; items with equal value share a group."""
    rows = con.execute(question.sql).fetchall()
    if question.kind == "number":
        return float(rows[0][0])
    return _tie_groups(rows, question.top)


def _tie_groups(rows: list[tuple], top: int) -> list[set]:
    if len(rows) > top and rows[top][1] == rows[top - 1][1]:
        raise ValueError("The cutoff splits a tie: pick a different top N.")
    groups: list[set] = []
    previous = object()  # matches nothing, so the first row starts a group
    for item, value in rows[:top]:
        if value == previous:
            groups[-1].add(item)
        else:
            groups.append({item})
        previous = value
    return groups


def open_reference_db(path: str = "data/avazu.duckdb"):
    return duckdb.connect(path, read_only=True)
