"""Gemini adapter for the LLM port. Translates our types to the SDK's and back."""
from google.genai import errors, types

from src.agent.domain import Message, Reply, ToolCall, Usage
from src.agent.ports import LLMUnavailable

TEMPORARY_CODES = {429, 503}  # rate limited, overloaded


class GeminiLLM:
    def __init__(self, client, model="gemini-3.5-flash-lite"):
        self.client = client
        self.model = model

    def generate(self, messages, tools):
        config = self._config(messages, tools)
        response = self._call_api(self._contents(messages), config)
        return self._to_reply(response)

    def _config(self, messages, tools):
        system = "\n".join(m.text for m in messages if m.role == "system")
        declarations = [self._declaration(tool) for tool in tools]
        return types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    @staticmethod
    def _declaration(tool):
        schema = {"type": "object", **tool.parameters}
        return types.FunctionDeclaration(
            name=tool.name, description=tool.description, parameters=schema
        )

    def _contents(self, messages):
        return [self._content(m) for m in messages if m.role != "system"]

    @staticmethod
    def _content(m: Message):
        if m.role == "user":
            return types.Content(role="user", parts=[types.Part(text=m.text)])
        if m.role == "tool":
            part = types.Part.from_function_response(name=m.tool_call.name, response=m.result)
            return types.Content(role="user", parts=[part])
        if m.tool_call:  # assistant asked for a tool
            call = types.FunctionCall(name=m.tool_call.name, args=m.tool_call.args)
            part = types.Part(function_call=call, thought_signature=m.tool_call.provider_data)
            return types.Content(role="model", parts=[part])
        return types.Content(role="model", parts=[types.Part(text=m.text)])

    def _call_api(self, contents, config):
        try:
            return self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except errors.APIError as e:
            if e.code in TEMPORARY_CODES:
                raise LLMUnavailable(f"Gemini {e.code}") from e
            raise

    @classmethod
    def _to_reply(cls, response) -> Reply:
        usage = cls._usage(response)
        parts = response.candidates[0].content.parts if response.candidates else []
        call_part = next((p for p in parts or [] if p.function_call), None)
        if call_part:
            call = call_part.function_call  # Gemini 3 needs its thought_signature sent back
            tool_call = ToolCall(call.name, dict(call.args or {}), call_part.thought_signature)
            return Reply(tool_call=tool_call, usage=usage)
        return Reply(text=response.text or "", usage=usage)

    @staticmethod
    def _usage(response) -> Usage | None:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return None
        return Usage(
            input_tokens=meta.prompt_token_count or 0,
            output_tokens=meta.candidates_token_count or 0,
            thinking_tokens=meta.thoughts_token_count or 0,
        )
