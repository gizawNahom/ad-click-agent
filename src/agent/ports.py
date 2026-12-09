"""What the agent needs from the outside world. Adapters implement these."""
from typing import Protocol

from src.agent.domain import Message, Reply, TraceEvent


class Tool(Protocol):
    name: str
    description: str
    parameters: dict  # JSON schema: {"properties": {...}, "required": [...]}

    def run(self, args: dict) -> dict: ...


class LLM(Protocol):
    def generate(self, messages: list[Message], tools: list[Tool]) -> Reply: ...


class Tracer(Protocol):
    def record(self, event: TraceEvent) -> None: ...


class LLMUnavailable(Exception):
    """Temporary provider failure (503 overloaded, 429 rate limit). Worth retrying."""
