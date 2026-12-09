"""Wraps a tool so the eval can see every call the agent made. The Agent itself is untouched."""


class RecordingTool:
    def __init__(self, tool, log: list):
        self.tool = tool
        self.log = log  # shared list: all tools append here, in call order
        self.name, self.description, self.parameters = tool.name, tool.description, tool.parameters

    def run(self, args: dict) -> dict:
        result = self.tool.run(args)
        self.log.append({"tool": self.name, "args": args, "result": result})
        return result
