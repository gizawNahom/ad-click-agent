"""Composition root: the only place that wires real adapters into the Agent.

Run:  .venv/bin/python -m src.main "which placements have the lowest click rate?"
"""
import os
import sys
import time

from dotenv import load_dotenv
from google import genai

from src.agent.adapters.ctr_predictor import build_ctr_predictor
from src.agent.adapters.duckdb_sql import RunSqlTool
from src.agent.adapters.gemini_llm import GeminiLLM
from src.agent.adapters.jsonl_tracer import JsonlTracer
from src.agent.app import Agent
from src.agent.prompt import SYSTEM_PROMPT
from src.rag.search_docs import build_search_docs
from src.trace_report import format_summary, read_lines, summarize


TRACE_PATH = "traces/trace.jsonl"


def build_agent(llm=None, trace_path=TRACE_PATH) -> Agent:
    llm = llm or GeminiLLM(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    tools = [RunSqlTool(), build_ctr_predictor(), build_search_docs()]
    tracer = JsonlTracer(trace_path)
    return Agent(llm, tools, SYSTEM_PROMPT, max_steps=8, tracer=tracer, clock=time.perf_counter)


if __name__ == "__main__":
    load_dotenv(".env")
    print(build_agent().ask(" ".join(sys.argv[1:])))
    print("\n" + format_summary(summarize(read_lines(TRACE_PATH))[-1]))
