"""No network: a fake client stands in for google.genai.Client."""
from types import SimpleNamespace

import pytest
from google.genai import errors

from src.agent.adapters.gemini_llm import GeminiLLM
from src.agent.domain import Message, ToolCall
from src.agent.ports import LLMUnavailable


class FakeClient:
    def __init__(self, response=None, error=None):
        self.sent = None
        self.models = SimpleNamespace(generate_content=self._generate)
        self.response, self.error = response, error

    def _generate(self, model, contents, config):
        self.sent = SimpleNamespace(model=model, contents=contents, config=config)
        if self.error:
            raise self.error
        return self.response


class FakeTool:
    name = "echo"
    description = "d"
    parameters = {"properties": {"x": {"type": "string"}}, "required": ["x"]}


CALL = ToolCall("echo", {"x": "1"}, provider_data=b"sig")
HISTORY = [
    Message("system", "SYS"),
    Message("user", "q"),
    Message("assistant", tool_call=CALL),
    Message("tool", tool_call=CALL, result={"got": "1"}),
    Message("assistant", "an earlier answer"),
]


def response_with(parts=None, text=None):
    candidates = [SimpleNamespace(content=SimpleNamespace(parts=parts))] if parts is not None else None
    return SimpleNamespace(candidates=candidates, text=text)


def call_part(name="echo", args=None, signature=b"sig"):
    return SimpleNamespace(function_call=SimpleNamespace(name=name, args=args), thought_signature=signature)


def reply_of(**kwargs):
    return GeminiLLM(FakeClient(response_with(**kwargs))).generate([Message("user", "q")], [])


def test_plain_text_becomes_a_final_reply():
    assert reply_of(text="hello").text == "hello"


def test_missing_text_becomes_empty_string():
    assert reply_of().text == ""


def test_function_call_becomes_a_tool_call_and_keeps_the_signature():
    reply = reply_of(parts=[call_part(args={"x": "1"})])
    assert reply.tool_call == ToolCall("echo", {"x": "1"})
    assert reply.tool_call.provider_data == b"sig"


def test_function_call_without_args_gets_empty_dict():
    assert reply_of(parts=[call_part(args=None)]).tool_call == ToolCall("echo", {})


def test_text_only_parts_become_a_final_reply():
    text_part = SimpleNamespace(function_call=None)
    assert reply_of(parts=[text_part], text="hi").text == "hi"


def test_response_without_parts_becomes_empty_text():
    assert reply_of(parts=None).text == ""
    assert GeminiLLM(FakeClient(response_with(parts=[]))).generate([Message("user", "q")], []).text == ""
    assert reply_of(parts=[]).text == ""


def test_history_is_translated_for_gemini():
    client = FakeClient(response_with(parts=[], text="ok"))
    GeminiLLM(client, model="m").generate(HISTORY, [FakeTool()])
    sent = client.sent
    assert sent.model == "m" and sent.config.system_instruction == "SYS"
    assert [c.role for c in sent.contents] == ["user", "model", "user", "model"]
    assert sent.contents[1].parts[0].function_call.name == "echo"
    assert sent.contents[1].parts[0].thought_signature == b"sig"
    assert sent.contents[2].parts[0].function_response.response == {"got": "1"}
    declaration = sent.config.tools[0].function_declarations[0]
    assert declaration.name == "echo"


@pytest.mark.parametrize("code", [429, 503])
def test_temporary_errors_become_llm_unavailable(code):
    client = FakeClient(error=errors.APIError(code, {"error": {"message": "x"}}))
    with pytest.raises(LLMUnavailable):
        GeminiLLM(client).generate([Message("user", "q")], [])


def test_other_errors_pass_through():
    client = FakeClient(error=errors.APIError(400, {"error": {"message": "bad"}}))
    with pytest.raises(errors.APIError):
        GeminiLLM(client).generate([Message("user", "q")], [])


def test_usage_is_copied_from_the_response():
    response = response_with(text="hi")
    response.usage_metadata = SimpleNamespace(
        prompt_token_count=120, candidates_token_count=7, thoughts_token_count=None
    )
    reply = GeminiLLM(FakeClient(response)).generate([Message("user", "q")], [])
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.thinking_tokens) == (120, 7, 0)


def test_no_usage_metadata_gives_none():
    assert reply_of(text="hi").usage is None
