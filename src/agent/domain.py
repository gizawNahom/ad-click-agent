"""Plain data the agent passes around. No I/O, no outside imports."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict
    provider_data: object = field(default=None, compare=False)  # opaque; the domain never reads it


@dataclass(frozen=True)
class Usage:
    """Tokens one LLM call used. Thinking tokens are billed like output tokens."""

    input_tokens: int
    output_tokens: int
    thinking_tokens: int = 0


@dataclass(frozen=True)
class Reply:
    """What the model returns: a final text, or a request to call one tool."""

    text: str = ""
    tool_call: ToolCall | None = None
    usage: Usage | None = None  # None when the provider does not report it

    @property
    def is_final(self) -> bool:
        return self.tool_call is None


@dataclass(frozen=True)
class Message:
    """One entry in the history. role: system | user | assistant | tool."""

    role: str
    text: str = ""
    tool_call: ToolCall | None = None
    result: dict | None = None


@dataclass(frozen=True)
class TraceEvent:
    """One thing that happened while answering. kind: question | llm | llm_error | tool | give_up."""

    kind: str
    step: int  # 0 for the question, then 1..max_steps
    data: dict
    seconds: float | None = None
    usage: Usage | None = None
