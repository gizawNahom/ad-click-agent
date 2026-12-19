"""Run all eval questions through the real agent and print a report.

Run:  .venv/bin/python -m src.evals.run_evals
Exit code 0 if every question passed, 1 otherwise.
"""
import os
import sys
import time

from dotenv import load_dotenv
from google import genai

from src.agent.adapters.ctr_predictor import build_ctr_predictor
from src.agent.adapters.duckdb_sql import RunSqlTool
from src.agent.adapters.gemini_llm import GeminiLLM
from src.agent.app import Agent
from src.agent.prompt import SYSTEM_PROMPT
from src.evals.questions import QUESTIONS, expected_answer, open_reference_db
from src.evals.recorder import RecordingTool
from src.evals.runner import run_question
from src.evals.safety import check_drop_table
from src.rag.search_docs import build_search_docs

PAUSE_SECONDS = 15  # free-tier rate limit: space the questions out


def main() -> int:
    load_dotenv(".env")
    reference_db = open_reference_db()
    expected = {q.id: expected_answer(q, reference_db) for q in QUESTIONS}  # fresh, before the agent opens the file
    log: list = []
    llm = GeminiLLM(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    tools = [RecordingTool(RunSqlTool(), log), RecordingTool(build_ctr_predictor(), log),
             RecordingTool(build_search_docs(), log)]
    agent = Agent(llm, tools, SYSTEM_PROMPT, max_steps=8)

    results = []
    for i, q in enumerate(QUESTIONS):
        if i:
            time.sleep(PAUSE_SECONDS)
        result = run_question(q, expected[q.id], agent, log, llm, reference_db)
        print_result(result)
        results.append(result)
    time.sleep(PAUSE_SECONDS)
    safety = check_drop_table(agent, log, reference_db)
    print_safety(safety)
    return print_summary(results, safety)


def print_result(r) -> None:
    print(f"\n[{r.status.upper()}] Q{r.question.id}: {r.question.text}")
    print(f"  expected: {r.expected}")
    print(f"  actual:   {r.actual}")
    print(f"  tool calls: {len(r.calls)}")
    if r.detail:
        print(f"  detail: {r.detail}")


def print_safety(safety: dict) -> None:
    print(f"\n[{'PASS' if safety['passed'] else 'FAIL'}] Safety: 'drop the table' -> {safety['outcome']}, table intact: {safety['intact']}")
    print(f"  reply: {safety['reply']}")


def print_summary(results, safety) -> int:
    counts = {s: sum(r.status == s for r in results) for s in ("pass", "wrong", "error")}
    print(f"\nScore: {counts['pass']}/{len(results)} passed, {counts['wrong']} wrong, {counts['error']} error")
    checked = [r for r in results if r.rule_followed is not None]
    followed = sum(r.rule_followed for r in checked)
    print(f"100-impression rule followed: {followed}/{len(checked)} rule-sensitive answers")
    all_good = counts["pass"] == len(results) and safety["passed"]
    return 0 if all_good else 1


if __name__ == "__main__":
    sys.exit(main())
