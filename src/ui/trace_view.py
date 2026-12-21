"""Turns one question's trace lines into what the UI shows.

steps_of, fold_label and timeline_html are plain functions (unit tested).
show_fold is the only part that draws with Streamlit.
"""
import html

import pandas as pd
import streamlit as st

from src.main import TRACE_PATH
from src.trace_report import cost_usd, read_lines, summarize

MODEL_COLOR, TOOL_COLOR = "#7AA2F7", "#E8A33D"


def last_question_lines(path=TRACE_PATH) -> list[dict]:
    """The lines of the question just asked: the file's last question_id."""
    lines = read_lines(path)
    last_id = lines[-1]["question_id"]
    return [line for line in lines if line["question_id"] == last_id]


def steps_of(lines: list[dict]) -> list[dict]:
    """One step per model call or tool call. A step starts when the one before it ended."""
    steps, start, model_calls = [], 0.0, 0
    for line in lines:
        if line["kind"] not in ("llm", "tool"):
            continue
        if line["kind"] == "llm":
            model_calls += 1
            label = f"model call {model_calls}"
        else:
            label = line["name"]
        seconds = line["seconds"] or 0.0
        cost = cost_usd(line["usage"]) if line["usage"] else None
        steps.append({"label": label, "kind": line["kind"], "seconds": seconds, "start": start, "cost": cost})
        start += seconds
    return steps


def fold_label(steps: list[dict]) -> str:
    tools = sum(1 for s in steps if s["kind"] == "tool")
    total = sum(s["seconds"] for s in steps)
    what = f"Used {tools} tool{'s' if tools != 1 else ''}" if tools else "Answered directly"
    return f"{what} · {total:.1f} s"


def timeline_html(steps: list[dict]) -> str:
    total = sum(s["seconds"] for s in steps) or 1.0
    rows = []
    for s in steps:
        color = MODEL_COLOR if s["kind"] == "llm" else TOOL_COLOR
        left = s["start"] / total * 100
        width = max(s["seconds"] / total * 100, 1.0)  # a tiny step still shows as a sliver
        cost = f" · ${s['cost']:.4f}" if s["cost"] is not None else ""
        rows.append(
            '<div style="display:grid;grid-template-columns:110px 1fr 150px;gap:12px;align-items:center;margin:6px 0">'
            f'<span>{html.escape(s["label"])}</span>'
            '<span style="position:relative;height:8px;background:#2E2D35;border-radius:4px">'
            f'<span style="position:absolute;top:0;bottom:0;left:{left:.1f}%;width:{width:.1f}%;'
            f'background:{color};border-radius:4px"></span></span>'
            f'<span style="text-align:right;opacity:.7">{s["seconds"]:.2f} s{cost}</span></div>'
        )
    return "".join(rows)


def show_tool(line: dict) -> None:
    st.markdown(f"**{line['name']}**")
    result = line["result"]
    if line["name"] == "run_sql":
        st.code(line["args"].get("query", ""), language="sql")
    if "error" in result:  # e.g. the read-only database refused a DROP
        st.error(result["error"])
    elif line["name"] == "run_sql":
        st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]), hide_index=True)
    elif line["name"] == "search_docs":
        for chunk in result["chunks"]:
            st.caption(f"{chunk['source']} · match {chunk['score']}")
            st.write(chunk["text"])
    else:
        st.json({"args": line["args"], "result": result})


def show_fold(lines: list[dict]) -> None:
    steps = steps_of(lines)
    with st.expander(fold_label(steps)):
        st.markdown(timeline_html(steps), unsafe_allow_html=True)
        for line in lines:
            if line["kind"] == "tool":
                show_tool(line)
        s = summarize(lines)[0]
        st.caption(
            f"{s['input_tokens']:,} tokens in · {s['output_tokens']:,} out · {s['seconds']:.1f} s · "
            f"est. ${cost_usd(s):.4f} at paid rates (free tier: $0)"
        )
