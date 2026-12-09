"""An LLM that retries the primary provider, then falls back to a backup."""
import time

from src.agent.ports import LLM, LLMUnavailable


class ResilientLLM:
    def __init__(self, primary: LLM, backup: LLM, retries=2, first_wait=1.0, sleep=time.sleep):
        self.primary = primary
        self.backup = backup
        self.retries = retries
        self.first_wait = first_wait
        self.sleep = sleep

    def generate(self, messages, tools):
        try:
            return self._try_primary(messages, tools)
        except LLMUnavailable:
            return self.backup.generate(messages, tools)

    def _try_primary(self, messages, tools):
        for attempt in range(self.retries):
            try:
                return self.primary.generate(messages, tools)
            except LLMUnavailable:
                self.sleep(self.first_wait * 2**attempt)  # 1s, 2s, ...
        return self.primary.generate(messages, tools)  # last try: error escapes
