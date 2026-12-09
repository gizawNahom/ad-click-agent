import pytest

from src.agent.domain import Reply
from src.agent.ports import LLMUnavailable
from src.evals.questions import Question
from src.evals.runner import run_question

NUMBER = Question(2, "overall click rate?", "number", "")
RANKING = Question(7, "top 2 sites?", "ranking", "", top=2, rule_sensitive=True, group_column="site_id")


class StubAgent:
    """Each ask() pops one scripted outcome: text to return, or an exception to raise."""
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)

    def ask(self, question):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class StubLLM:
    def __init__(self, text):
        self.text = text

    def generate(self, messages, tools):
        return Reply(text=self.text)


class StubDb:
    """Says every site has `n` impressions."""
    def __init__(self, n):
        self.n = n

    def execute(self, sql, params):
        return self

    def fetchone(self):
        return (self.n,)


def run(question, expected, agent, extractor_text, sleeps=None, db=None):
    sleeps = sleeps if sleeps is not None else []
    return run_question(question, expected, agent, [], StubLLM(extractor_text), db or StubDb(500),
                        sleep=sleeps.append, retry_wait=60)


def test_pass_when_extracted_number_is_within_tolerance():
    r = run(NUMBER, 0.1692, StubAgent("It is 16.9%."), '{"value": 0.169, "as_written": "16.9%"}')
    assert r.status == "pass"


def test_wrong_when_agent_gave_no_number():
    r = run(NUMBER, 0.1692, StubAgent("I cannot say."), '{"value": null, "as_written": ""}')
    assert r.status == "wrong"


def test_extractor_failure_is_error_not_wrong():
    r = run(NUMBER, 0.1692, StubAgent("It is 16.9%."), "not json")
    assert r.status == "error" and "ExtractionError" in r.detail


def test_503_is_retried_once_after_waiting():
    sleeps = []
    agent = StubAgent(LLMUnavailable("503"), "It is 16.9%.")
    r = run(NUMBER, 0.1692, agent, '{"value": 0.169, "as_written": "16.9%"}', sleeps)
    assert r.status == "pass" and sleeps == [60]


def test_503_twice_is_error():
    sleeps = []
    r = run(NUMBER, 0.1692, StubAgent(LLMUnavailable("503"), LLMUnavailable("503")), "", sleeps)
    assert r.status == "error" and sleeps == [60]


def test_ranking_tie_order_is_free_and_rule_is_checked():
    r = run(RANKING, [{"a", "b"}], StubAgent("b then a"), '{"items": ["b", "a"]}')
    assert r.status == "pass" and r.rule_followed is True


def test_rule_broken_when_a_named_item_has_few_impressions():
    r = run(RANKING, [{"a"}, {"b"}], StubAgent("a then b"), '{"items": ["a", "b"]}', db=StubDb(1))
    assert r.rule_followed is False
