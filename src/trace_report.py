"""Reads traces/trace.jsonl and prints tokens and estimated cost per question.

Run:  .venv/bin/python -m src.trace_report            (every question)
      .venv/bin/python -m src.trace_report --last     (only the last one)

Cost is what the run WOULD cost on the paid tier. We use the free tier, so we pay $0.
"""
import json
import sys
from pathlib import Path

# Gemini 3.5 Flash-Lite, standard paid tier, USD per 1M tokens.
# Prices as of 2026-12-09, source https://aistudio.google.com/docs/pricing
PRICE_INPUT = 0.30
PRICE_OUTPUT = 2.50  # thinking tokens are billed at the output price


def read_lines(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def summarize(lines: list[dict]) -> list[dict]:
    """One summary per question_id, in the order questions started."""
    by_question: dict[str, dict] = {}
    for line in lines:
        s = by_question.setdefault(line["question_id"], _empty())
        _add(s, line)
    return list(by_question.values())


def _empty() -> dict:
    return {"question": "", "llm_calls": 0, "tool_calls": 0, "input_tokens": 0,
            "output_tokens": 0, "thinking_tokens": 0, "seconds": 0.0, "outcome": "unfinished"}


def _add(s: dict, line: dict) -> None:
    kind = line["kind"]
    if kind == "question":
        s["question"] = line["question"]
    if kind == "llm":
        s["llm_calls"] += 1
        if line["tool_call"] is None:
            s["outcome"] = "answered"
    if kind == "tool":
        s["tool_calls"] += 1
    if kind in ("llm_error", "give_up"):
        s["outcome"] = kind
    for name in ("input_tokens", "output_tokens", "thinking_tokens"):
        s[name] += (line["usage"] or {}).get(name, 0)
    s["seconds"] += line["seconds"] or 0.0


def cost_usd(s: dict) -> float:
    paid_output = s["output_tokens"] + s["thinking_tokens"]
    return (s["input_tokens"] * PRICE_INPUT + paid_output * PRICE_OUTPUT) / 1_000_000


def format_summary(s: dict) -> str:
    return (
        f"{s['question'][:60]!r}: {s['outcome']}, {s['llm_calls']} LLM + {s['tool_calls']} tool calls, "
        f"tokens in {s['input_tokens']} / out {s['output_tokens']} / thinking {s['thinking_tokens']}, "
        f"{s['seconds']:.1f} s, est. ${cost_usd(s):.5f} (free tier: $0)"
    )


if __name__ == "__main__":
    summaries = summarize(read_lines("traces/trace.jsonl"))
    for s in summaries[-1:] if "--last" in sys.argv else summaries:
        print(format_summary(s))
