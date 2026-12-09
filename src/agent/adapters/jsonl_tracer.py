"""Tracer adapter: appends one JSON line per TraceEvent to a file."""
import json
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from src.agent.domain import TraceEvent


def _new_id() -> str:
    return uuid.uuid4().hex[:8]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JsonlTracer:
    def __init__(self, path, new_id=_new_id, now=_now):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.new_id, self.now = new_id, now
        self.question_id = None

    def record(self, event: TraceEvent) -> None:
        if event.kind == "question":  # a new question starts a new group of lines
            self.question_id = self.new_id()
        line = {
            "ts": self.now(),
            "question_id": self.question_id,
            "step": event.step,
            "kind": event.kind,
            "seconds": None if event.seconds is None else round(event.seconds, 3),
            "usage": asdict(event.usage) if event.usage else None,
            **event.data,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(line, default=str) + "\n")  # default=str: dates, decimals in SQL rows
