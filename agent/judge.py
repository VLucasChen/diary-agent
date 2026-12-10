"""A second model checks whether each quote actually supports its statement.

verify.py proves a quote exists in an entry the agent retrieved. It cannot tell whether
the quote supports what the claim says: "Leg felt heavy" is a real quote, and attached to
"the patient gained weight" it passes. Deciding that needs reading, so a model does it.

The judge flags; it does not delete. Code still decides what is dropped (things that are
provably wrong). The judge marks claims that are probably wrong, for the clinician to
decide on, because the judge is a model and can itself be wrong. How often it is wrong is
measured by evals/judge_eval.py on hand-labelled cases.
"""
from __future__ import annotations

from .corpus import Diary, Entry
from .llm import LLM, input_breakdown

SUPPORTED, NOT_SUPPORTED, ERROR = "supported", "not_supported", "error"

JUDGE_SYSTEM = """You check one claim taken from a summary of a patient's recovery diary.
You get the diary entry (its text and the pain and mobility scores the patient logged with
it), a quote from the text, and the statement the quote is meant to support. A statement
may rely on the scores as well as the text.

Decide whether the entry, read as written, supports the statement.
- supported: everything the statement says about what the patient wrote, felt or did is
  stated in the entry. Paraphrase is fine.
- not_supported: the statement adds something the entry does not say, says the opposite,
  exaggerates, or changes a detail (what, how much, how long, who, why).

Judge only the content. Ignore whether the date is right or whether it was the first or
only time; code checks those separately.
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
    """Judge verified claims. Returns one verdict per claim, in order."""
    verdicts = []
    for c in claims:
        verdicts.append(judge_claim(llm, c["statement"], c["quote"], diary.by_date(c["date"])))
    return verdicts
