import json

from src.ui.trace_view import fold_label, last_question_lines, steps_of, timeline_html

USAGE = {"input_tokens": 1000, "output_tokens": 100, "thinking_tokens": 0}


def line(kind, seconds, **extra):
    return {"question_id": "a", "kind": kind, "seconds": seconds, "usage": None, **extra}


TRACE = [
    line("question", None),
    line("llm", 1.6, usage=USAGE, tool_call={"name": "run_sql", "args": {}}),
    line("tool", 0.04, name="run_sql", args={"query": "SELECT 1"}, result={"columns": ["x"], "rows": [[1]]}),
    line("llm", 1.9, usage=USAGE, tool_call=None),
]


def test_each_step_starts_when_the_previous_one_ended():
    steps = steps_of(TRACE)
    assert [s["label"] for s in steps] == ["model call 1", "run_sql", "model call 2"]
    assert [round(s["start"], 2) for s in steps] == [0.0, 1.6, 1.64]


def test_tool_steps_have_no_cost_and_model_steps_do():
    steps = steps_of(TRACE)
    assert steps[1]["cost"] is None
    assert steps[0]["cost"] > 0


def test_fold_label_counts_tools_and_total_time():
    assert fold_label(steps_of(TRACE)) == "Used 1 tool · 3.5 s"
    assert fold_label(steps_of([TRACE[0], TRACE[3]])) == "Answered directly · 1.9 s"


def test_timeline_has_one_bar_per_step():
    assert timeline_html(steps_of(TRACE)).count("position:absolute") == 3


def test_last_question_lines_keeps_only_the_newest_question(tmp_path):
    path = tmp_path / "trace.jsonl"
    old = {**line("question", None), "question_id": "old"}
    path.write_text("\n".join(json.dumps(l) for l in [old, *TRACE]) + "\n")
    assert [l["question_id"] for l in last_question_lines(path)] == ["a"] * 4
