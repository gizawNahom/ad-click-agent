"""How often does the model follow the 100-impression rule? Repeat the rule-sensitive questions.

Run:  .venv/bin/python -m src.evals.measure_rule [repeats]    (default 5)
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
from src.evals.run_evals import PAUSE_SECONDS
from src.evals.runner import run_question


def main(repeats: int) -> None:
    load_dotenv(".env")
    reference_db = open_reference_db()
    questions = [q for q in QUESTIONS if q.rule_sensitive]
    expected = {q.id: expected_answer(q, reference_db) for q in questions}
    log: list = []
    llm = GeminiLLM(genai.Client(api_key=os.environ["GEMINI_API_KEY"]))
    tools = [RecordingTool(RunSqlTool(), log), RecordingTool(build_ctr_predictor(), log)]
    agent = Agent(llm, tools, SYSTEM_PROMPT, max_steps=8)

    outcomes = {q.id: [] for q in questions}  # per question: list of (rule_followed, status)
    for _ in range(repeats):
        for q in questions:
            time.sleep(PAUSE_SECONDS)
            r = run_question(q, expected[q.id], agent, log, llm, reference_db)
            outcomes[q.id].append((r.rule_followed, r.status))
            print(f"Q{q.id}: rule_followed={r.rule_followed} status={r.status}", flush=True)
    for q in questions:
        runs = outcomes[q.id]
        followed = sum(1 for rule, _ in runs if rule is True)
        errors = sum(1 for _, status in runs if status == "error")
        print(f"Q{q.id}: rule followed {followed}/{len(runs)}, errors {errors}, passes {sum(s == 'pass' for _, s in runs)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
