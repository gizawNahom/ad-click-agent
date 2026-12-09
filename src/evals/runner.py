"""Runs one question through the agent and grades it: pass, wrong, or error."""
import time
from dataclasses import dataclass, field

from src.agent.ports import LLMUnavailable
from src.evals.extractor import extract
from src.evals.questions import MIN_IMPRESSIONS, Question
from src.evals.scoring import numbers_match, rankings_match


@dataclass
class Result:
    question: Question
    status: str  # "pass" | "wrong" | "error"
    expected: object
    actual: object = None
    calls: list = field(default_factory=list)  # tool calls the agent made
    detail: str = ""
    rule_followed: bool | None = None  # None = not applicable


def grade(question: Question, expected, actual) -> bool:
    if question.kind == "number":
        return actual is not None and numbers_match(expected, actual)
    return rankings_match(expected, actual)


def run_question(question, expected, agent, log, extractor_llm, reference_db,
                 sleep=time.sleep, retry_wait=60) -> Result:
    log.clear()
    try:
        answer = _with_one_retry(lambda: agent.ask(question.text), sleep, retry_wait)
        actual = _with_one_retry(lambda: extract(extractor_llm, question, answer), sleep, retry_wait)
    except Exception as e:  # infra problem or extractor failure: not the agent's fault
        return Result(question, "error", expected, calls=list(log), detail=f"{type(e).__name__}: {e}")
    status = "pass" if grade(question, expected, actual) else "wrong"
    followed = _rule_followed(question, actual, reference_db)
    return Result(question, status, expected, actual, list(log), rule_followed=followed)


def _with_one_retry(fn, sleep, retry_wait):
    try:
        return fn()
    except LLMUnavailable:  # 429 or 503: wait, try once more
        sleep(retry_wait)
        return fn()


def _rule_followed(question: Question, actual, reference_db) -> bool | None:
    """True if every item the agent named has at least 100 impressions."""
    if not question.rule_sensitive or not actual:
        return None
    sql = f"SELECT COUNT(*) FROM ctr WHERE {question.group_column} = ?"
    return all(reference_db.execute(sql, [item]).fetchone()[0] >= MIN_IMPRESSIONS for item in actual)
