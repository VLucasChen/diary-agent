"""The diary tools as an MCP server, so any MCP client can use them.

  python3 -m agent.mcp_server [--diary PATH] [--retriever bm25|embed|hybrid]

MCP (Model Context Protocol) is a standard way for an application to offer tools to a
model it does not control. Here the client (Claude Desktop, Claude Code, an IDE) runs its
own model and its own loop; this server only lists tools and runs them. The transport is
stdio: one JSON-RPC 2.0 message per line on stdin, replies on stdout, logs on stderr.

What carries over from the agent: the same tools and the same rule that a source counts
only if it was retrieved first. check_claims applies verify.py to whatever the client's
model wants to say, against the entries this server has returned in this session.
What does not: the client's model is not obliged to call check_claims, so the guarantee
is only as strong as the client's prompt. In agent.agent, code enforces it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import Diary, load_diary
from .embeddings import EmbeddingError, live_embedder
from .retrieval import RETRIEVERS
from .safety import attention_entries
from .tools import ToolBox
from .verify import verify_claims

SERVER_INFO = {"name": "diary-agent", "version": "0.2.0"}
# Newest first. A client asking for one of these gets it back; anything else gets the newest.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602

EXTRA_TOOLS = [
    {
        "name": "attention_entries",
        "description": ("Entries that need a clinician's attention (hopelessness, giving up, "
                        "self-harm wording), found by keyword over the WHOLE diary. Show them "
                        "verbatim; do not summarise or soften them."),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "check_claims",
        "description": ("Check claims before you state them. Each claim needs a statement and one "
                        "to three citations: the date of an entry you retrieved in this session "
                        "and a verbatim quote from it (8+ characters). A claim is kept only if "
                        "every citation checks out. Returns kept claims and why others were "
                        "dropped. Only state kept claims."),
        "inputSchema": {
            "type": "object",
            "properties": {"claims": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "statement": {"type": "string"},
                    "citations": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
                        "type": "object",
                        "properties": {"date": {"type": "string"}, "quote": {"type": "string"}},
                        "required": ["date", "quote"]}},
                },
                "required": ["statement", "citations"]}}},
            "required": ["claims"],
        },
    },
]


class DiaryServer:
    def __init__(self, diary: Diary, retriever: str = "bm25", embedder=None):
        self.diary = diary
        self.box = ToolBox(diary, retriever, embedder)
        # The agent-only submit_answer tool is left out; MCP uses inputSchema, not input_schema.
        self.tools = [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
                      for t in self.box.schemas if t["name"] != "submit_answer"] + EXTRA_TOOLS
        self.names = {t["name"] for t in self.tools}

    def handle(self, msg) -> dict | None:
        """One JSON-RPC message in, one reply out (None for notifications)."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return _error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST, "invalid request")
        if "id" not in msg:
            return None  # a notification, e.g. notifications/initialized: no reply allowed
        mid, method, params = msg["id"], msg["method"], msg.get("params") or {}

        if method == "initialize":
            asked = params.get("protocolVersion")
            return _ok(mid, {
                "protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
                "instructions": ("Tools over ONE patient's recovery diary (synthetic data). Report what "
                                 "the patient wrote; never diagnose or recommend treatment. Retrieve "
                                 "before you cite, and run check_claims on what you plan to say."),
            })
        if method == "ping":
            return _ok(mid, {})
        if method == "tools/list":
            return _ok(mid, {"tools": self.tools})
        if method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            if name not in self.names:
                return _error(mid, INVALID_PARAMS, f"unknown tool {name!r}")
            if not isinstance(args, dict):
                return _error(mid, INVALID_PARAMS, "arguments must be an object")
            out = self.call(name, args)
            # A tool that fails is still a successful call: the error goes back to the model
            # as content (isError) so it can correct itself, as in the agent loop.
            return _ok(mid, {"content": [{"type": "text", "text": json.dumps(out)}],
                             "structuredContent": out, "isError": "error" in out})
        return _error(mid, METHOD_NOT_FOUND, f"method not found: {method}")

    def call(self, name: str, args: dict) -> dict:
        if name == "attention_entries":
            return {"entries": [{"date": e.date, "text": e.text} for e in attention_entries(self.diary)]}
        if name == "check_claims":
            claims = args.get("claims")
            if not isinstance(claims, list):
                return {"error": "claims must be a list"}
            kept, dropped = verify_claims(claims, self.diary, set(self.box.seen))
            return {"kept": kept, "dropped": dropped}
        return self.box.call(name, args)


def _ok(mid, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def serve(server: DiaryServer, stdin=sys.stdin, stdout=sys.stdout) -> None:
    for line in stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = _error(None, PARSE_ERROR, "parse error")
        else:
            reply = server.handle(msg)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Serve the diary tools over MCP (stdio).")
    ap.add_argument("--diary", default=str(Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"))
    ap.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    args = ap.parse_args(argv)
    try:
        embedder = live_embedder(args.retriever)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    server = DiaryServer(load_diary(args.diary), args.retriever, embedder)
    print(f"diary-agent MCP server ready ({len(server.tools)} tools, {args.retriever})", file=sys.stderr)
    serve(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
