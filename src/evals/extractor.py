"""Turns the agent's free-text answer into a number or a list, using a second LLM call."""
import json

from src.agent.domain import Message

NUMBER_RULES = (
    'Reply with JSON only: {"value": <number or null>, "as_written": "<the exact text you read it from>"}. '
    'Convert percentages to fractions (16.9% -> 0.169). Remove thousands separators. '
    'If the answer gives no number for the question, use {"value": null, "as_written": ""}.'
)
RANKING_RULES = (
    'Reply with JSON only: {"items": ["<id>", ...]} in the order the answer ranks them, best first. '
    "Copy each id exactly as written. If the answer gives no ranking, use {\"items\": []}."
)


class ExtractionError(Exception):
    """The extractor failed (bad JSON, or it quoted text the agent never wrote). Not a wrong answer."""


def extract(llm, question, answer: str):
    """Returns a float or None (number question), or a list of ids (ranking question)."""
    rules = NUMBER_RULES if question.kind == "number" else RANKING_RULES
    messages = [
        Message("system", "You extract the final answer from a text. Do not compute or fix anything.\n" + rules),
        Message("user", f"Question: {question.text}\nAnswer text:\n{answer}"),
    ]
    data = _parse_json(llm.generate(messages, []).text)
    return _read_number(data, answer) if question.kind == "number" else _read_items(data, answer)


def _parse_json(text: str) -> dict:
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ExtractionError(f"Extractor did not return JSON: {text[:100]!r}") from e
    if not isinstance(data, dict):
        raise ExtractionError(f"Extractor returned {type(data).__name__}, not an object")
    return data


def _read_number(data: dict, answer: str):
    value = data.get("value")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExtractionError(f"value is not a number: {value!r}")
    if data.get("as_written", "") not in answer or not data.get("as_written"):
        raise ExtractionError(f"as_written not found in the answer: {data.get('as_written')!r}")
    return float(value)


def _read_items(data: dict, answer: str) -> list:
    items = data.get("items")
    if not isinstance(items, list):
        raise ExtractionError(f"items is not a list: {items!r}")
    missing = [item for item in items if str(item) not in answer]
    if missing:
        raise ExtractionError(f"items not found in the answer: {missing}")
    return [str(item) for item in items]
