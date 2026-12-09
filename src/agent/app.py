"""The facade: Agent.ask(question) is the only use case. Reads top-down."""
from typing import Callable

from src.agent.domain import Message, Reply, ToolCall, TraceEvent, Usage
from src.agent.ports import LLM, Tool, Tracer


class NoTrace:
    """Default tracer: drops every event."""

    def record(self, event: TraceEvent) -> None:
        pass


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: list[Tool],
        system_prompt: str,
        max_steps: int = 8,
        tracer: Tracer | None = None,
        clock: Callable[[], float] = lambda: 0.0,  # seconds; main.py passes time.perf_counter
    ):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tracer = tracer or NoTrace()
        self.clock = clock

    def ask(self, question: str) -> str:
        self._trace("question", 0, {"question": question, "system_prompt": self.system_prompt})
        messages = self._start(question)
        for step in range(1, self.max_steps + 1):
            reply = self._generate(messages, step)
            if reply.is_final:
                return reply.text
            messages += self._tool_turn(reply.tool_call, step)
        return self._give_up()

    def _start(self, question: str) -> list[Message]:
        return [Message("system", self.system_prompt), Message("user", question)]

    def _generate(self, messages: list[Message], step: int) -> Reply:
        started = self.clock()
        try:
            reply = self.llm.generate(messages, list(self.tools.values()))
        except Exception as e:
            self._trace("llm_error", step, {"error": repr(e)}, self.clock() - started)
            raise
        self._trace("llm", step, self._reply_data(reply, len(messages)), self.clock() - started, reply.usage)
        return reply

    @staticmethod
    def _reply_data(reply: Reply, messages_sent: int) -> dict:
        call = reply.tool_call
        tool_call = {"name": call.name, "args": call.args} if call else None
        return {"messages_sent": messages_sent, "text": reply.text, "tool_call": tool_call}

    def _tool_turn(self, call: ToolCall, step: int) -> list[Message]:
        started = self.clock()
        result = self._execute(call)
        data = {"name": call.name, "args": call.args, "result": result}
        self._trace("tool", step, data, self.clock() - started)
        return [Message("assistant", tool_call=call), Message("tool", tool_call=call, result=result)]

    def _give_up(self) -> str:
        self._trace("give_up", self.max_steps, {"reason": "step limit"})
        return f"I could not finish within {self.max_steps} steps."

    def _trace(self, kind: str, step: int, data: dict, seconds: float | None = None, usage: Usage | None = None):
        self.tracer.record(TraceEvent(kind, step, data, seconds, usage))

    def _execute(self, call: ToolCall) -> dict:
        tool = self.tools.get(call.name)
        if tool is None:
            return {"error": f"Unknown tool '{call.name}'. Available: {sorted(self.tools)}"}
        missing = self._missing_args(tool, call.args)
        if missing:
            return {"error": f"Missing arguments for '{call.name}': {missing}"}
        return self._run_safely(tool, call.args)

    @staticmethod
    def _missing_args(tool: Tool, args: dict) -> list[str]:
        return [name for name in tool.parameters.get("required", []) if name not in args]

    @staticmethod
    def _run_safely(tool: Tool, args: dict) -> dict:
        try:
            return tool.run(args)
        except Exception as e:
            return {"error": f"Tool '{tool.name}' failed: {e}"}
