"""Domain tests: hand-written stubs, no network, no DB, no mock library."""
import ast
import pathlib

import pytest

from src.agent.app import Agent
from src.agent.domain import Reply, ToolCall, Usage


class ScriptedLLM:
    """Returns the prepared replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []  # one snapshot of the history per call

    def generate(self, messages, tools):
        self.seen.append((list(messages), tools))
        return self.replies.pop(0)


class StubTool:
    name = "echo"
    description = "Returns its input"
    parameters = {"required": ["x"]}

    def run(self, args):
        return {"got": args["x"]}


class BrokenTool(StubTool):
    name = "broken"

    def run(self, args):
        raise RuntimeError("boom")


def make_agent(llm, max_steps=8):
    return Agent(llm, [StubTool(), BrokenTool()], "SYSTEM", max_steps)


def call(name, **args):
    return Reply(tool_call=ToolCall(name, args))


def last_tool_result(llm):
    return llm.seen[-1][0][-1].result


def test_final_answer_returns_without_tools():
    llm = ScriptedLLM(Reply(text="hi"))
    assert make_agent(llm).ask("q") == "hi"
    messages, tools = llm.seen[0]
    assert [m.role for m in messages] == ["system", "user"]
    assert {t.name for t in tools} == {"echo", "broken"}


def test_tool_result_is_sent_back_to_the_model():
    llm = ScriptedLLM(call("echo", x=1), Reply(text="done"))
    assert make_agent(llm).ask("q") == "done"
    assert [m.role for m in llm.seen[1][0]] == ["system", "user", "assistant", "tool"]
    assert last_tool_result(llm) == {"got": 1}


def test_unknown_tool_returns_error_to_model():
    llm = ScriptedLLM(call("nope"), Reply(text="ok"))
    make_agent(llm).ask("q")
    assert "Unknown tool 'nope'" in last_tool_result(llm)["error"]


def test_missing_argument_returns_error_to_model():
    llm = ScriptedLLM(call("echo"), Reply(text="ok"))
    make_agent(llm).ask("q")
    assert "Missing arguments" in last_tool_result(llm)["error"]


def test_tool_exception_returns_error_to_model():
    llm = ScriptedLLM(call("broken", x=1), Reply(text="ok"))
    make_agent(llm).ask("q")
    assert "boom" in last_tool_result(llm)["error"]


def test_step_limit_stops_the_loop():
    llm = ScriptedLLM(*[call("echo", x=1)] * 3)
    answer = make_agent(llm, max_steps=3).ask("q")
    assert answer == "I could not finish within 3 steps."
    assert len(llm.seen) == 3


def test_domain_imports_nothing_from_outside():
    allowed = {"dataclasses", "typing", "src"}
    for file in ["domain.py", "ports.py", "app.py"]:
        tree = ast.parse(pathlib.Path("src/agent", file).read_text())
        roots = {
            (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in (getattr(n, "names", None) or [None])
        }
        assert roots <= allowed, (file, roots - allowed)


# --- tracing ---------------------------------------------------------------

class ListTracer:
    def __init__(self):
        self.events = []

    def record(self, event):
        self.events.append(event)


class TickClock:
    """Each call is 1 second later than the last."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


class FailingLLM:
    def generate(self, messages, tools):
        raise RuntimeError("503")


def traced(llm, max_steps=8):
    tracer = ListTracer()
    agent = Agent(llm, [StubTool(), BrokenTool()], "SYSTEM", max_steps, tracer=tracer, clock=TickClock())
    return agent, tracer


def test_trace_has_question_llm_tool_llm_in_order():
    usage = Usage(100, 5, 20)
    llm = ScriptedLLM(Reply(tool_call=ToolCall("echo", {"x": 1}), usage=usage), Reply(text="done"))
    agent, tracer = traced(llm)
    agent.ask("q")
    assert [(e.kind, e.step) for e in tracer.events] == [("question", 0), ("llm", 1), ("tool", 1), ("llm", 2)]
    question, first, tool, last = tracer.events
    assert question.data == {"question": "q", "system_prompt": "SYSTEM"}
    assert first.data["tool_call"] == {"name": "echo", "args": {"x": 1}}
    assert first.data["messages_sent"] == 2 and last.data["messages_sent"] == 4
    assert first.usage == usage and first.seconds == 1.0
    assert tool.data == {"name": "echo", "args": {"x": 1}, "result": {"got": 1}}
    assert last.data["text"] == "done"


def test_tool_error_is_in_the_trace():
    agent, tracer = traced(ScriptedLLM(call("broken", x=1), Reply(text="ok")))
    agent.ask("q")
    tool = next(e for e in tracer.events if e.kind == "tool")
    assert "boom" in tool.data["result"]["error"]


def test_step_limit_is_in_the_trace():
    agent, tracer = traced(ScriptedLLM(*[call("echo", x=1)] * 2), max_steps=2)
    agent.ask("q")
    assert (tracer.events[-1].kind, tracer.events[-1].step) == ("give_up", 2)


def test_llm_failure_is_traced_then_raised():
    agent, tracer = traced(FailingLLM())
    with pytest.raises(RuntimeError):
        agent.ask("q")
    assert tracer.events[-1].kind == "llm_error" and "503" in tracer.events[-1].data["error"]
