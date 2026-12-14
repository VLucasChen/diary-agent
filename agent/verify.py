"""Citation verification: keep a claim only if it can show its sources.

A claim is a statement and one to MAX_CITATIONS citations. Each citation names a date the
agent actually retrieved in this run (over MCP: in this server session), and its quote
must appear word for word (ignoring case and spacing) in that entry. A claim is kept only
if every one of its citations passes: a statement that leans on two entries is not
proven by one of them. A shorter answer is better than an unsupported one.

Most claims need one citation. More than one is for statements that connect entries: a
change, a "first", something "resumed". Whether the quotes together support the
statement needs reading, so the judge (judge.py) checks that, not this file.

The old single-citation form, {"statement", "date", "quote"}, is still accepted and is
turned into the canonical {"statement", "citations": [{"date", "quote"}]}.
"""
from __future__ import annotations

import re

from .corpus import Diary

MIN_QUOTE_CHARS = 8
MAX_CITATIONS = 3


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def citations_of(claim: dict) -> list | None:
    """The claim's citations as given, in either form; None if neither form is present."""
    if "citations" in claim:
        return claim["citations"]
    if "date" in claim or "quote" in claim:
        return [{"date": claim.get("date"), "quote": claim.get("quote")}]
    return None


def claim_dates(claim: dict) -> list[str]:
    """The dates a verified claim cites, in the order given, without repeats."""
    return list(dict.fromkeys(c["date"] for c in claim["citations"]))


def _citation_problem(cit, diary: Diary, seen: set[str]) -> str | None:
    if not isinstance(cit, dict) or not _text(cit.get("date")) or not _text(cit.get("quote")):
        return "malformed citation"
    if cit["date"] not in seen:
        return "cited an entry that was not retrieved in this run"
    entry = diary.by_date(cit["date"])
    if entry is None:
        return "no such entry"
    if len(_norm(cit["quote"])) < MIN_QUOTE_CHARS:
        return "quote too short to check"
    if _norm(cit["quote"]) not in _norm(entry.text):
        return "quote not found in the cited entry"
    return None


def _drop_reason(claim: dict, diary: Diary, seen: set[str]) -> str | None:
    cits = citations_of(claim)
    if not _text(claim.get("statement")) or not isinstance(cits, list) or not cits:
        return "malformed claim"
    if len(cits) > MAX_CITATIONS:
        return f"too many citations ({len(cits)}, at most {MAX_CITATIONS})"
    for i, cit in enumerate(cits, 1):
        problem = _citation_problem(cit, diary, seen)
        if problem:
            # Only number the citation when there is more than one to tell apart.
            return f"citation {i}: {problem}" if len(cits) > 1 else problem
    return None


def verify_claims(claims: list, diary: Diary, seen: set[str]) -> tuple[list[dict], list[dict]]:
    """(kept, dropped). Kept claims are canonical: {"statement", "citations"} plus any other
    keys the claim carried. Dropped claims are returned as given, with a "reason"."""
    kept, dropped = [], []
    for claim in claims if isinstance(claims, list) else []:
        claim = claim if isinstance(claim, dict) else {}
        reason = _drop_reason(claim, diary, seen)
        if reason:
            dropped.append({**claim, "reason": reason})
            continue
        cits, seen_pairs = [], set()
        for c in citations_of(claim):
            pair = (c["date"], _norm(c["quote"]))
            if pair not in seen_pairs:            # the same quote twice proves nothing more
                seen_pairs.add(pair)
                cits.append({"date": c["date"], "quote": c["quote"]})
        rest = {k: v for k, v in claim.items() if k not in ("date", "quote", "citations")}
        kept.append({**rest, "citations": cits})
    return kept, dropped
