"""Trace report: pure functions over plain dicts, no files except one tmp_path test."""
import pytest

from src.trace_report import cost_usd, format_summary, read_lines, summarize


def usage(i, o, t=0):
    return {"input_tokens": i, "output_tokens": o, "thinking_tokens": t}


def line(qid, kind, seconds=None, u=None, **data):
    return {"question_id": qid, "kind": kind, "seconds": seconds, "usage": u, **data}


TRACE = [
    line("a", "question", question="lowest ctr?"),
    line("a", "llm", 1.5, usage(700, 60), tool_call={"name": "run_sql"}),
    line("a", "tool", 0.05),
    line("a", "llm", 2.0, usage(1000, 300, 40), tool_call=None),
    line("b", "question", question="busiest?"),
    line("b", "llm_error", 0.2),
]


def test_one_summary_per_question_with_totals():
    a, b = summarize(TRACE)
    assert a == {"question": "lowest ctr?", "llm_calls": 2, "tool_calls": 1, "input_tokens": 1700,
                 "output_tokens": 360, "thinking_tokens": 40, "seconds": pytest.approx(3.55),
                 "outcome": "answered"}
    assert (b["outcome"], b["llm_calls"]) == ("llm_error", 0)


def test_give_up_and_unfinished_outcomes():
    give_up = summarize([line("c", "question", question="q"), line("c", "give_up")])
    unfinished = summarize([line("d", "question", question="q")])
    assert give_up[0]["outcome"] == "give_up" and unfinished[0]["outcome"] == "unfinished"


def test_cost_bills_thinking_as_output():
    # 1M input at $0.30, plus (0.5M output + 0.5M thinking) at $2.50
    s = {"input_tokens": 1_000_000, "output_tokens": 500_000, "thinking_tokens": 500_000}
    assert cost_usd(s) == pytest.approx(2.80)


def test_format_and_read(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"question_id": "a", "kind": "question", "seconds": null, "usage": null, "question": "q"}\n')
    text = format_summary(summarize(read_lines(path))[0])
    assert "'q': unfinished" in text and "est. $0.00000" in text
