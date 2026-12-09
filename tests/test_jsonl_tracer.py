"""JSONL tracer adapter: real files in pytest's tmp_path."""
import datetime
import json

from src.agent.adapters.jsonl_tracer import JsonlTracer
from src.agent.domain import TraceEvent, Usage


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make(path):
    ids = iter(["q1", "q2"])
    return JsonlTracer(path, new_id=lambda: next(ids), now=lambda: "T")


def test_one_line_per_event_grouped_by_question(tmp_path):
    path = tmp_path / "sub" / "trace.jsonl"  # folder is created
    tracer = make(path)
    tracer.record(TraceEvent("question", 0, {"question": "a"}))
    tracer.record(TraceEvent("llm", 1, {"text": "x"}, 0.12345, Usage(10, 2, 3)))
    tracer.record(TraceEvent("question", 0, {"question": "b"}))
    got = lines(path)
    assert [line["question_id"] for line in got] == ["q1", "q1", "q2"]
    assert got[1] == {
        "ts": "T", "question_id": "q1", "step": 1, "kind": "llm", "seconds": 0.123,
        "usage": {"input_tokens": 10, "output_tokens": 2, "thinking_tokens": 3}, "text": "x",
    }


def test_values_json_cannot_encode_become_strings(tmp_path):
    tracer = make(tmp_path / "t.jsonl")
    tracer.record(TraceEvent("tool", 1, {"result": {"day": datetime.date(2014, 10, 30)}}))
    assert lines(tmp_path / "t.jsonl")[0]["result"] == {"day": "2014-10-30"}


def test_default_id_and_time(tmp_path):
    tracer = JsonlTracer(tmp_path / "t.jsonl")
    tracer.record(TraceEvent("question", 0, {}))
    line = lines(tmp_path / "t.jsonl")[0]
    assert len(line["question_id"]) == 8 and line["ts"].endswith("+00:00")
