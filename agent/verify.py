"""Citation verification: keep a claim only if it can show its source.

A claim must cite a date the agent actually retrieved in this run (over MCP: in this
server session), and its quote must appear word for word (ignoring case and spacing) in
that entry. A shorter answer is better than an unsupported one.
"""
from __future__ import annotations

import re

from .corpus import Diary

MIN_QUOTE_CHARS = 8


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _drop_reason(claim: dict, diary: Diary, seen: set[str]) -> str | None:
    statement, date, quote = claim.get("statement"), claim.get("date"), claim.get("quote")
    if not all(isinstance(x, str) and x.strip() for x in (statement, date, quote)):
        return "malformed claim"
    if date not in seen:
        return "cited an entry that was not retrieved in this run"
    entry = diary.by_date(date)
    if entry is None:
        return "no such entry"
    if len(_norm(quote)) < MIN_QUOTE_CHARS:
        return "quote too short to check"
    if _norm(quote) not in _norm(entry.text):
        return "quote not found in the cited entry"
    return None


def verify_claims(claims: list, diary: Diary, seen: set[str]) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    for claim in claims if isinstance(claims, list) else []:
        claim = claim if isinstance(claim, dict) else {}
        reason = _drop_reason(claim, diary, seen)
        if reason:
            dropped.append({**claim, "reason": reason})
        else:
            kept.append(claim)
    return kept, dropped
