"""The model interface, kept small on purpose.

complete() takes the conversation so far and returns what the model said:
    {"content": [blocks], "stop_reason": str, "usage": {"input_tokens": n, "output_tokens": n}}
where a block is {"type": "text", ...} or {"type": "tool_use", "id", "name", "input"}.

AnthropicLLM talks to the Messages API over plain HTTPS so the tool-use protocol is
visible, with no SDK in between. GeminiLLM translates the same conversation to and from
Gemini's generateContent format. ScriptedLLM replays canned responses for tests; it
checks the loop, not the model.
"""
from __future__ import annotations

import json
import os
import re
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


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"


def to_gemini_request(system: str, messages: list, tools: list) -> dict:
    """Translate the Anthropic-shaped conversation into a Gemini generateContent body.

    Gemini has no tool-call ids, so a tool_result is matched to its call by function
    name. We keep an id -> name map from the earlier tool_use blocks to do that.
    """
    names: dict[str, str] = {}
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        blocks = msg["content"]
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        parts = []
        for b in blocks:
            if b["type"] == "text":
                parts.append({"text": b["text"]})
            elif b["type"] == "tool_use":
                names[b["id"]] = b["name"]
                parts.append({"functionCall": {"name": b["name"], "args": b["input"]}})
            elif b["type"] == "tool_result":
                parts.append({"functionResponse": {
                    "name": names.get(b["tool_use_id"], "unknown"),
                    "response": {"result": b["content"]}}})
        contents.append({"role": role, "parts": parts})
    declarations = [{"name": t["name"], "description": t["description"],
                     "parameters": t["input_schema"]} for t in tools]
    return {"systemInstruction": {"parts": [{"text": system}]},
            "contents": contents, "tools": [{"functionDeclarations": declarations}]}


def from_gemini_response(data: dict) -> dict:
    """Translate a Gemini response into the Anthropic-shaped reply the agent loop expects."""
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected Gemini response: {str(data)[:200]}") from exc
    content, n = [], 0
    for part in parts:
        if "functionCall" in part:
            call = part["functionCall"]
            n += 1
            content.append({"type": "tool_use", "id": f"call_{n}",
                            "name": call["name"], "input": call.get("args") or {}})
        elif part.get("text"):
            content.append({"type": "text", "text": part["text"]})
    usage = data.get("usageMetadata", {})
    return {"content": content,
            "stop_reason": "tool_use" if n else "end_turn",
            "usage": {"input_tokens": usage.get("promptTokenCount", 0),
                      "output_tokens": usage.get("candidatesTokenCount", 0)}}


def _retry_delay(body: bytes, attempt: int) -> float:
    """Free-tier 429s say how long to wait ("retryDelay": "12s"); fall back to backoff."""
    match = re.search(rb'"retryDelay":\s*"([0-9.]+)s"', body)
    if match:
        return min(float(match.group(1)) + 1, 60.0)
    return float(2 ** attempt)


class GeminiLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None,
                 timeout: float = 60.0, retries: int = 3):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMError("set GEMINI_API_KEY to use the live model")
        self.model = model or os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT_MODEL)
        self.timeout, self.retries = timeout, retries

    def complete(self, system: str, messages: list, tools: list) -> dict:
        body = json.dumps(to_gemini_request(system, messages, tools)).encode()
        headers = {"content-type": "application/json", "x-goog-api-key": self.api_key}
        url = GEMINI_URL.format(model=self.model)
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return from_gemini_response(json.loads(resp.read()))
            except urllib.error.HTTPError as exc:
                detail = exc.read()
                if exc.code in (429, 500, 502, 503) and attempt < self.retries:
                    time.sleep(_retry_delay(detail, attempt))
                    continue
                raise LLMError(f"HTTP {exc.code}: {detail[:200]!r}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"network error: {exc}") from exc
        raise LLMError("unreachable")


def make_llm() -> LLM:
    """Pick a provider: DIARY_AGENT_PROVIDER, else Gemini if only its key is set, else Anthropic."""
    provider = os.environ.get("DIARY_AGENT_PROVIDER", "").lower()
    if not provider:
        has_g, has_a = os.environ.get("GEMINI_API_KEY"), os.environ.get("ANTHROPIC_API_KEY")
        if not has_g and not has_a:
            raise LLMError("set GEMINI_API_KEY or ANTHROPIC_API_KEY to use a live model")
        provider = "gemini" if has_g and not has_a else "anthropic"
    if provider == "gemini":
        return GeminiLLM()
    if provider == "anthropic":
        return AnthropicLLM()
    raise LLMError(f"unknown DIARY_AGENT_PROVIDER: {provider!r}")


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
