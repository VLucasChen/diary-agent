"""The model interface, kept small on purpose.

complete() takes the conversation so far and returns what the model said:
    {"content": [blocks], "stop_reason": str, "usage": {"input_tokens": n, "output_tokens": n}}
where a block is {"type": "text", ...} or {"type": "tool_use", "id", "name", "input"}.

AnthropicLLM talks to the Messages API over plain HTTPS so the tool-use protocol is
visible, with no SDK in between. ScriptedLLM replays canned responses for tests; it
checks the loop, not the model.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def complete(self, system: str, messages: list, tools: list) -> dict: ...


class AnthropicLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 max_tokens: int = 1500, timeout: float = 60.0, retries: int = 2):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("set ANTHROPIC_API_KEY to use the live model")
        self.model = model or os.environ.get("DIARY_AGENT_MODEL", DEFAULT_MODEL)
        self.max_tokens, self.timeout, self.retries = max_tokens, timeout, retries

    def complete(self, system: str, messages: list, tools: list) -> dict:
        body = json.dumps({
            "model": self.model, "max_tokens": self.max_tokens,
            "system": system, "tools": tools, "messages": messages,
        }).encode()
        headers = {"content-type": "application/json", "x-api-key": self.api_key,
                   "anthropic-version": API_VERSION}
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                retryable = exc.code in (429, 500, 502, 503, 529)
                if retryable and attempt < self.retries:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"HTTP {exc.code}: {exc.read()[:200]!r}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"network error: {exc}") from exc
        raise LLMError("unreachable")


class ScriptedLLM:
    """Replays a fixed list of responses. For testing the agent loop only."""

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.calls = 0

    def complete(self, system: str, messages: list, tools: list) -> dict:
        if not self._responses:
            raise LLMError("ScriptedLLM has no responses left")
        self.calls += 1
        return self._responses.pop(0)
