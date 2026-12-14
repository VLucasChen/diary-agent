"""A second model checks whether each quote actually supports its statement.

verify.py proves a quote exists in an entry the agent retrieved. It cannot tell whether
the quote supports what the claim says: "Leg felt heavy" is a real quote, and attached to
"the patient gained weight" it passes. Deciding that needs reading, so a model does it.

The judge flags; it does not delete. Code still decides what is dropped (things that are
provably wrong). The judge marks claims that are probably wrong, for the clinician to
decide on, because the judge is a model and can itself be wrong. How often it is wrong is
measured by evals/judge_eval.py on hand-labelled cases.

Words like "first", "earliest" or "the only time" compare one entry with others, so the
judge of a single entry cannot check them. For claims that use them, a second call shows
the judge the other entries that matter (earlier ones for "first", all others for "only")
and asks whether any of them describes the same kind of event. That also only flags.
"""
from __future__ import annotations

import re

from .corpus import Diary, Entry
from .llm import LLM, input_breakdown

SUPPORTED, NOT_SUPPORTED, ERROR = "supported", "not_supported", "error"
CONSISTENT, CONTRADICTED = "consistent", "contradicted"

# Matched loosely on purpose: a false match costs one extra judge call, a miss leaves an
# unchecked "first" in front of the clinician.
EARLIER_WORDS = re.compile(r"\b(first|earliest|never before|for the first time)\b", re.I)
ONLY_WORDS = re.compile(r"\b(the only|only time|only once|only day)\b", re.I)

JUDGE_SYSTEM = """You check one claim taken from a summary of a patient's recovery diary.
You get the diary entry (its text and the pain and mobility scores the patient logged with
it), a quote from the text, and the statement the quote is meant to support. A statement
may rely on the scores as well as the text.

Decide whether the entry, read as written, supports the statement.
- supported: everything the statement says about what the patient wrote, felt or did is
  stated in the entry. Paraphrase is fine.
- not_supported: the statement adds something the entry does not say, says the opposite,
  exaggerates, or changes a detail (what, how much, how long, who, why).

Judge only what this one entry says. Ignore whether the date is right (code checks it), and
ignore words that compare with other entries, such as "first", "earliest", "only" or "never
before": you see one entry, so you cannot check them.
Call record_verdict exactly once."""

VERDICT_TOOL = {
    "name": "record_verdict",
    "description": "Record whether the entry supports the statement.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": [SUPPORTED, NOT_SUPPORTED]},
            "reason": {"type": "string", "description": "One sentence."},
        },
        "required": ["verdict", "reason"],
    },
}


def judge_claim(llm: LLM, statement: str, quote: str, entry: Entry) -> dict:
    """{"verdict", "reason", "input_tokens", "output_tokens"} for one claim.

    The judge gets the whole entry, scores included: the agent sees the scores in every
    search result, so its claims may use them, and a judge shown only the text would
    flag true statements about pain or mobility (it did, in the first live run).
    """
    prompt = (f"Diary entry {entry.date} (pain {entry.pain}/10, mobility {entry.mobility}/10, "
              f"both logged by the patient):\n{entry.text}\n\nQuote:\n{quote}\n\n"
              f"Statement:\n{statement}")
    reply = llm.complete(JUDGE_SYSTEM, [{"role": "user", "content": prompt}], [VERDICT_TOOL])
    usage = reply.get("usage", {})
    out = {"verdict": ERROR, "reason": "the judge did not call record_verdict",
           "input_tokens": input_breakdown(usage)[0], "output_tokens": usage.get("output_tokens", 0)}
    for block in reply.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == "record_verdict":
            verdict = block.get("input", {}).get("verdict")
            if verdict in (SUPPORTED, NOT_SUPPORTED):
                out["verdict"] = verdict
                out["reason"] = str(block["input"].get("reason", ""))
            else:
                out["reason"] = f"invalid verdict {verdict!r}"
            break
    return out


def judge_claims(llm: LLM, claims: list[dict], diary: Diary) -> list[dict]:
    """Judge verified claims. Returns one verdict per claim, in order; claims that say
    "first" or "only" also get a "history" verdict, and its tokens are added in."""
    verdicts = []
    for c in claims:
        entry = diary.by_date(c["date"])
        v = judge_claim(llm, c["statement"], c["quote"], entry)
        kind = comparison_kind(c["statement"])
        if kind is not None:
            others = [e for e in diary.entries if e.date != entry.date
                      and (kind == "only" or e.date < entry.date)]
            h = check_history(llm, c["statement"], entry, others)
            v["history"] = {"verdict": h["verdict"], "reason": h["reason"]}
            v["input_tokens"] += h["input_tokens"]
            v["output_tokens"] += h["output_tokens"]
        verdicts.append(v)
    return verdicts


HISTORY_SYSTEM = """You check one claim from a summary of a patient's recovery diary. The
claim says an event happened for the first time, or only once. You get the entry the claim
cites and the other diary entries that matter: the earlier ones for "first", all the others
for "only".

- contradicted: another entry describes the same kind of event, so it was not the first or
  only time. Name its date in the reason.
- consistent: no other entry describes it.

Judge only that. Whether the cited entry supports the rest of the claim is checked
separately. Call record_history_verdict exactly once."""

HISTORY_TOOL = {
    "name": "record_history_verdict",
    "description": "Record whether the other entries contradict the claim's 'first' or 'only'.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": [CONSISTENT, CONTRADICTED]},
            "reason": {"type": "string", "description": "One sentence."},
        },
        "required": ["verdict", "reason"],
    },
}


def comparison_kind(statement: str) -> str | None:
    """"earlier" for first/earliest claims, "only" for only-once claims, else None."""
    if EARLIER_WORDS.search(statement):
        return "earlier"
    if ONLY_WORDS.search(statement):
        return "only"
    return None


def _line(e: Entry) -> str:
    return f"{e.date} (pain {e.pain}/10, mobility {e.mobility}/10): {e.text}"


def check_history(llm: LLM, statement: str, entry: Entry, others: list[Entry]) -> dict:
    """{"verdict", "reason", "input_tokens", "output_tokens"}: do the other entries
    contradict the statement's "first" or "only"? With no other entries, nothing can, and
    no model is called."""
    if not others:
        return {"verdict": CONSISTENT, "reason": "no other entries to compare with",
                "input_tokens": 0, "output_tokens": 0}
    prompt = (f"Cited entry:\n{_line(entry)}\n\nOther entries:\n"
              + "\n".join(_line(e) for e in others) + f"\n\nStatement:\n{statement}")
    reply = llm.complete(HISTORY_SYSTEM, [{"role": "user", "content": prompt}], [HISTORY_TOOL])
    usage = reply.get("usage", {})
    out = {"verdict": ERROR, "reason": "the judge did not call record_history_verdict",
           "input_tokens": input_breakdown(usage)[0], "output_tokens": usage.get("output_tokens", 0)}
    for block in reply.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == "record_history_verdict":
            verdict = block.get("input", {}).get("verdict")
            if verdict in (CONSISTENT, CONTRADICTED):
                out["verdict"] = verdict
                out["reason"] = str(block["input"].get("reason", ""))
            else:
                out["reason"] = f"invalid verdict {verdict!r}"
            break
    return out


def is_flagged(verdict: dict) -> bool:
    """A claim needs a second look if the quote does not support it or another entry
    contradicts its "first" or "only". Judge errors are shown but not counted as flags."""
    return (verdict.get("verdict") == NOT_SUPPORTED
            or verdict.get("history", {}).get("verdict") == CONTRADICTED)


def check_lines(claim: dict) -> list[str]:
    """What to print under a claim for the clinician: every judge result that is not a pass."""
    v = claim.get("judge")
    if not v:
        return []
    lines = []
    if v["verdict"] != SUPPORTED:
        lines.append(f"CHECK: judge says {v['verdict']}: {v['reason']}")
    h = v.get("history")
    if h and h["verdict"] != CONSISTENT:
        lines.append(f"CHECK: other entries: {h['verdict']}: {h['reason']}")
    return lines
