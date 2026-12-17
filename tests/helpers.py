"""Test doubles."""
from __future__ import annotations


class FakeSDK:
    """Stands in for the OpenAI SDK client. `script` is a list of JSON strings or exceptions, used in order."""

    def __init__(self, script, prompt_tokens=1000, completion_tokens=200):
        self.script = list(script)
        self.calls = 0
        self.last_messages = None
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens
        outer = self

        class _Completions:
            def create(self, **kwargs):
                from types import SimpleNamespace

                outer.calls += 1
                outer.last_messages = kwargs.get("messages")
                item = outer.script.pop(0) if outer.script else outer.script_default()
                if isinstance(item, Exception):
                    raise item
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=item))],
                    usage=SimpleNamespace(prompt_tokens=outer.prompt_tokens, completion_tokens=outer.completion_tokens),
                    model="fake-model-1")

        self.chat = type("Chat", (), {"completions": _Completions()})()

    def script_default(self):
        return "{}"
