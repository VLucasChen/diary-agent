"""Citation verification: keep a claim only if it can show its sources.

A claim is a statement and one to MAX_CITATIONS citations. Each citation names a date the
agent actually retrieved in this run (over MCP: in this server session), and its quote
must appear word for word (ignoring case and spacing) in that entry. A claim is kept only
if every one of its citations passes: a statement that leans on two entries is not
proven by one of them. A shorter answer is better than an unsupported one.

Most claims need one citation. More than one is for statements that connect entries: a
change, a "first", something "resumed". Whether the quotes together support the
statement needs reading, so the judge (judge.py) checks that, not this file.

Two cheap checks run before any judge, because they are about form, not meaning:
  - a statement that names a diary date it does not cite is dropped: whatever it says
    about that day, the clinician cannot check it from the quotes (dates the question
    itself names are exempt, since the model did not introduce them);
  - a statement with one citation that uses a relation word ("before", "later", "again",
    "switched" ...) which its cited entry does not contain is marked, not dropped: it
    probably leans on an entry it did not cite, but that is a guess, so it is shown to
    the clinician and, with --judge, left for the judge to decide.

The old single-citation form, {"statement", "date", "quote"}, is still accepted and is
turned into the canonical {"statement", "citations": [{"date", "quote"}]}.
"""
from __future__ import annotations

import re

from .corpus import Diary

MIN_QUOTE_CHARS = 8
MAX_CITATIONS = 3

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
_MONTH_RE = "|".join(m[:3] + r"(?:" + m[3:] + r")?" if len(m) > 3 else m for m in MONTHS)
ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
DAY_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MONTH_RE + r")\b\.?(?:\s+(\d{4}))?", re.I)
MONTH_DAY = re.compile(r"\b(" + _MONTH_RE + r")\b\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s+(\d{4}))?", re.I)
# Words that relate one entry to another. Matched loosely; a match only marks. Two uses
# are not comparisons and are left out: a negated one ("no earlier entry mentions it" is a
# claim of absence) and one about the model's own work ("repeated searches found nothing").
RELATION_WORDS = re.compile(
    r"(?<!\bno )(?<!\bnot )(?<!\bnever )(?<!\bnothing )"
    r"\b(before|after|earlier|later|previous|previously|again|repeated|resumed|returned|"
    r"switched|switch|since|until|following|last week|the week before)\b(?!\s+search)", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _text(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _month(name: str) -> int:
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(name.lower()[:3]))


def dates_named(text: str, diary: Diary) -> set[str]:
    """Diary dates the text names, as ISO dates ("2026-09-24", "24 September", "Sept 24, 2026").
    A date that is not in the diary is ignored: it may be an appointment the patient wrote
    about, which the quote itself covers."""
    have = {e.date for e in diary.entries}
    found = {d for d in ISO_DATE.findall(text) if d in have}
    for day, mon, year in DAY_MONTH.findall(text):
        found |= _resolve(int(day), _month(mon), year, have)
    for mon, day, year in MONTH_DAY.findall(text):
        found |= _resolve(int(day), _month(mon), year, have)
    return found


def _resolve(day: int, month: int, year: str, have: set[str]) -> set[str]:
    tail = f"-{month:02d}-{day:02d}"
    return {d for d in have if d.endswith(tail) and (not year or d.startswith(year))}


def relation_mark(claim: dict, diary: Diary) -> str | None:
    """Reason to mark a verified single-citation claim whose statement relates to another
    entry, or None. A relation word the cited entry itself uses ("Stopped the ibuprofen")
    does not count: the statement is then repeating the entry, not reaching past it."""
    if len(claim["citations"]) != 1:
        return None
    entry = diary.by_date(claim["citations"][0]["date"])
    entry_words = set(re.findall(r"[a-z]+", entry.text.lower())) if entry else set()
    words = sorted({m.group(1).lower() for m in RELATION_WORDS.finditer(claim["statement"])})
    words = [w for w in words if not any(e.startswith(w.split()[0][:5]) for e in entry_words)]
    if not words:
        return None
    return (f"says \"{', '.join(words)}\" but cites one entry; the entry it compares with is not cited")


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


def _drop_reason(claim: dict, diary: Diary, seen: set[str], exempt: set[str]) -> str | None:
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
    cited = {c["date"] for c in cits}
    uncited = sorted(dates_named(claim["statement"], diary) - cited - exempt)
    if uncited:
        return f"names {', '.join(uncited)} but does not cite it"
    return None


def verify_claims(claims: list, diary: Diary, seen: set[str],
                  exempt_dates: set[str] | frozenset[str] = frozenset()) -> tuple[list[dict], list[dict]]:
    """(kept, dropped). Kept claims are canonical: {"statement", "citations"} plus any other
    keys the claim carried; a single-citation claim that relates to an uncited entry also
    carries "code_check". Dropped claims are returned as given, with a "reason".
    exempt_dates: dates the statement may name without citing (those in the question)."""
    kept, dropped = [], []
    for claim in claims if isinstance(claims, list) else []:
        claim = claim if isinstance(claim, dict) else {}
        reason = _drop_reason(claim, diary, seen, set(exempt_dates))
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
        canon = {**rest, "citations": cits}
        mark = relation_mark(canon, diary)
        if mark:
            canon["code_check"] = {"kind": "relation", "reason": mark}
        kept.append(canon)
    return kept, dropped
