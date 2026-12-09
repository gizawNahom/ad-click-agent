import pytest

from src.agent.adapters.resilient_llm import ResilientLLM
from src.agent.domain import Reply
from src.agent.ports import LLMUnavailable


class FlakyLLM:
    """Fails with `error` for the first `failures` calls, then answers."""

    def __init__(self, failures, answer="ok", error=LLMUnavailable("503")):
        self.failures, self.answer, self.error, self.calls = failures, answer, error, 0

    def generate(self, messages, tools):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return Reply(text=self.answer)


def build(primary, backup=None):
    waits = []
    llm = ResilientLLM(primary, backup or FlakyLLM(0, "backup"), sleep=waits.append)
    return llm, waits


def test_healthy_primary_is_used_without_waiting():
    llm, waits = build(FlakyLLM(0, "primary"))
    assert llm.generate([], []).text == "primary" and waits == []


def test_retries_with_growing_wait_then_succeeds():
    primary = FlakyLLM(2, "primary")
    llm, waits = build(primary)
    assert llm.generate([], []).text == "primary"
    assert primary.calls == 3 and waits == [1.0, 2.0]


def test_falls_back_after_retries_run_out():
    primary, backup = FlakyLLM(99), FlakyLLM(0, "backup")
    llm, _ = build(primary, backup)
    assert llm.generate([], []).text == "backup" and primary.calls == 3


def test_permanent_errors_are_not_retried_or_hidden():
    primary = FlakyLLM(99, error=ValueError("bad key"))
    llm, waits = build(primary)
    with pytest.raises(ValueError):
        llm.generate([], [])
    assert primary.calls == 1 and waits == []
