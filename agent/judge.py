"""A second model checks whether a claim's quotes actually support its statement.

verify.py proves a quote exists in an entry the agent retrieved. It cannot tell whether
the quote supports what the claim says: "Leg felt heavy" is a real quote, and attached to
"the patient gained weight" it passes. Deciding that needs reading, so a model does it.

A claim may cite up to three entries (verify.py). The judge sees every cited entry with
its quote and decides whether they, read together, support the statement, so a claim
that connects entries ("resumed", "before stopping") can be checked rather than flagged
for saying more than any single entry does.

The judge flags; it does not delete. Code still decides what is dropped (things that are
provably wrong). The judge marks claims that are probably wrong, for the clinician to
decide on, because the judge is a model and can itself be wrong. How often it is wrong is
measured by evals/judge_eval.py on hand-labelled cases.

Words like "first", "earliest" or "the only time" compare one entry with others, so the
judge of the cited entries cannot check them. For claims that use them, a second call
shows the judge the other entries that matter (uncited ones before the latest cited entry
for "first", all uncited ones for "only") and asks whether any of them describes the same
kind of event. That also only flags.
"""
from __future__ import annotations

import re

from .corpus import Diary, Entry
from .llm import LLM, input_breakdown

SUPPORTED, NOT_SUPPORTED, ERROR = "supported", "not_supported", "error"
CONSISTENT, CONTRADICTED = "consistent", "contradicted"

# Matched loosely on purpose: a false match costs one extra judge call, a miss leaves an
# unchecked "first" in front of the clinician. The exception is "first" as a position in
# the diary ("the first entry", "first and last entries", "first day of the period"), which
# says nothing about an event happening for the first time; that produced a live false
# alarm on the harder diary, so those phrasings are left out.
EARLIER_WORDS = re.compile(
    r"\b(?:earliest|never before|for the first time|"
    r"first(?!\s+(?:and\s+last|to\s+last|entry|entries|day|date|week|recorded\s+entry|logged\s+entry)\b))\b", re.I)
ONLY_WORDS = re.compile(r"\b(the only|only time|only once|only day)\b", re.I)

JUDGE_SYSTEM = """You check one claim taken from a summary of a patient's recovery diary.
You get the diary entries the claim cites (each with its text and the pain and mobility
scores the patient logged with it), a quote from each, and the statement the quotes are
meant to support. A statement may rely on the scores as well as the text, and on what the
cited entries show together (an order of events, a change between them).

Decide whether the cited entries, read as written and together, support the statement.
- supported: everything the statement says about what the patient wrote, felt or did is
  stated in the cited entries. Paraphrase is fine.
- not_supported: the statement adds something the cited entries do not say, says the
  opposite, exaggerates, or changes a detail (what, how much, how long, who, why).

Judge only what the cited entries say. Ignore whether the dates are right (code checks
them), and ignore words that compare with entries that are not cited, such as "first",
"earliest", "only" or "never before": you cannot see those entries, so you cannot check them.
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


def _entry_block(entry: Entry, quote: str, label: str = "") -> str:
    return (f"Diary entry{label} {entry.date} (pain {entry.pain}/10, mobility {entry.mobility}/10, "
            f"both logged by the patient):\n{entry.text}\n\nQuote{label}:\n{quote}")


def judge_claim(llm: LLM, statement: str, cited: list[tuple[Entry, str]]) -> dict:
    """{"verdict", "reason", "input_tokens", "output_tokens"} for one claim.

    cited is [(entry, quote), ...], one pair per citation, in the claim's order. The judge
    gets each whole entry, scores included: the agent sees the scores in every search
    result, so its claims may use them, and a judge shown only the text would flag true
    statements about pain or mobility (it did, in the first live run). With one citation
    the prompt is the same as before multi-citation claims existed.
    """
    if len(cited) == 1:
        blocks = _entry_block(*cited[0])
    else:
        blocks = "\n\n".join(_entry_block(e, q, f" {i}") for i, (e, q) in enumerate(cited, 1))
    prompt = f"{blocks}\n\nStatement:\n{statement}"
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
        cited = [(diary.by_date(x["date"]), x["quote"]) for x in c["citations"]]
        v = judge_claim(llm, c["statement"], cited)
        kind = comparison_kind(c["statement"])
        if kind is not None:
            dates = {e.date for e, _ in cited}
            latest = max(dates)
            others = [e for e in diary.entries if e.date not in dates
                      and (kind == "only" or e.date < latest)]
            entries = [e for e in diary.entries if e.date in dates]
            h = check_history(llm, c["statement"], entries, others)
            v["history"] = {"verdict": h["verdict"], "reason": h["reason"]}
            v["input_tokens"] += h["input_tokens"]
            v["output_tokens"] += h["output_tokens"]
        verdicts.append(v)
    return verdicts


HISTORY_SYSTEM = """You check one claim from a summary of a patient's recovery diary. The
claim says an event happened for the first time, or only once. You get the entries the
claim cites and the other diary entries that matter: the earlier ones for "first", all the
others for "only".

- contradicted: another entry describes the same kind of event, so it was not the first or
  only time. Name its date in the reason.
- consistent: no other entry describes it, or the claim's "first" or "only" is about a
  position in the diary (the first entry, first to last) rather than an event happening
  for the first or only time; such a claim makes no comparison for other entries to contradict.

Judge only that. Whether the cited entries support the rest of the claim is checked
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


def check_history(llm: LLM, statement: str, cited: list[Entry], others: list[Entry]) -> dict:
    """{"verdict", "reason", "input_tokens", "output_tokens"}: do the other entries
    contradict the statement's "first" or "only"? With no other entries, nothing can, and
    no model is called."""
    if not others:
        return {"verdict": CONSISTENT, "reason": "no other entries to compare with",
                "input_tokens": 0, "output_tokens": 0}
    prompt = (f"Cited entr{'y' if len(cited) == 1 else 'ies'}:\n" + "\n".join(_line(e) for e in cited)
              + "\n\nOther entries:\n"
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
    """A claim needs a second look if the quotes do not support it or another entry
    contradicts its "first" or "only". Judge errors are shown but not counted as flags."""
    return (verdict.get("verdict") == NOT_SUPPORTED
            or verdict.get("history", {}).get("verdict") == CONTRADICTED)


def check_lines(claim: dict) -> list[str]:
    """What to print under a claim for the clinician: the code mark, if any, and every
    judge result that is not a pass."""
    lines = []
    if "code_check" in claim:
        lines.append(f"CHECK: code: {claim['code_check']['reason']}")
    v = claim.get("judge")
    if not v:
        return lines
    if v["verdict"] != SUPPORTED:
        lines.append(f"CHECK: judge says {v['verdict']}: {v['reason']}")
    h = v.get("history")
    if h and h["verdict"] != CONSISTENT:
        lines.append(f"CHECK: other entries: {h['verdict']}: {h['reason']}")
    return lines
