import pytest

from src.agent.domain import Reply
from src.evals.extractor import ExtractionError, extract
from src.evals.questions import Question

NUMBER = Question(2, "What is the overall click rate?", "number", "")
RANKING = Question(7, "Which 3 placements?", "ranking", "", top=3)


class StubLLM:
    def __init__(self, text):
        self.text, self.seen = text, None

    def generate(self, messages, tools):
        self.seen = messages
        return Reply(text=self.text)


def test_number_is_read_when_quoted_from_the_answer():
    llm = StubLLM('{"value": 0.169, "as_written": "16.9%"}')
    assert extract(llm, NUMBER, "The click rate is 16.9%.") == 0.169


def test_extractor_sees_the_question_and_the_answer_but_no_tools():
    llm = StubLLM('{"value": null, "as_written": ""}')
    extract(llm, NUMBER, "I do not know.")
    assert "overall click rate" in llm.seen[1].text and "I do not know." in llm.seen[1].text


def test_no_number_in_answer_gives_none():
    assert extract(StubLLM('{"value": null, "as_written": ""}'), NUMBER, "Sorry.") is None


def test_json_in_code_fence_is_accepted():
    llm = StubLLM('```json\n{"items": ["a", "b"]}\n```')
    assert extract(llm, RANKING, "1. a 2. b") == ["a", "b"]


def test_number_not_quoted_from_the_answer_is_an_extraction_error():
    with pytest.raises(ExtractionError):
        extract(StubLLM('{"value": 0.5, "as_written": "50%"}'), NUMBER, "The click rate is 16.9%.")


def test_item_not_in_the_answer_is_an_extraction_error():
    with pytest.raises(ExtractionError):
        extract(StubLLM('{"items": ["a", "zzz"]}'), RANKING, "1. a 2. b")


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", '{"value": "high", "as_written": "high"}'])
def test_garbage_is_an_extraction_error(bad):
    with pytest.raises(ExtractionError):
        extract(StubLLM(bad), NUMBER, "high")
