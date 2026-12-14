"""The agent loop: ask, let the model call tools, stop when it submits an answer."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .corpus import Diary
from .judge import is_flagged, judge_claims
from .llm import LLM, input_breakdown
from .safety import attention_entries
from .tools import ToolBox
from .verify import dates_named, verify_claims

SYSTEM = """You answer a clinician's questions about ONE patient's recovery diary.

Use the tools to look entries up. Do not answer from memory or general knowledge.
Every statement you make must be supported by verbatim quotes from diary entries you
retrieved with a tool, one quote per cited entry. Usually one entry is enough. When a
statement connects entries (a change, a "first", something resumed or stopped), cite
every entry it relies on, up to three; each quote must support part of the statement.
Numbers from pain_trend and compare_periods are shown to the clinician as computed, so
do not restate them in claims. Finish by calling submit_answer exactly once.
If the diary does not contain the answer, submit an empty claims list and say so in
note. Absence is a valid answer: if two or three searches with different wording
(synonyms, related terms) find nothing relevant, stop searching and submit. More
searches will not create evidence that is not there.
Earlier turns of this session may be given before the question; "that", "then" and
"afterwards" refer to them. Their claims were verified, but to quote an entry you must
have retrieved it in this session, so look it up again if you need more than the quote.
Report what the patient wrote. Never diagnose, and never recommend treatment."""

CONTEXT_HEADER = "Earlier in this session (verified claims and notes; tool results were not kept):"


@dataclass
class Result:
    claims: list = field(default_factory=list)       # verified
    dropped: list = field(default_factory=list)      # failed verification, with the reason
    metrics: list = field(default_factory=list)      # pain_trend outputs, computed by code
    comparisons: list = field(default_factory=list)  # compare_periods outputs, computed by code
    attention: list = field(default_factory=list)    # safety entries, found by code
    note: str = ""
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0                            # all input, cached or not
    output_tokens: int = 0
    cache_read_tokens: int = 0                       # part of input_tokens read from the cache
    cache_write_tokens: int = 0                      # part of input_tokens written to it
    finished: bool = False                           # False = never called submit_answer
    retrieved: list = field(default_factory=list)    # entries retrieved in this turn, sorted
    context_chars: int = 0                           # size of the earlier-turns recap sent
    trace: list = field(default_factory=list)        # one record per model step: tokens, timing, tool calls
    judge_input_tokens: int = 0                      # spent by the judge, if one was used
    judge_output_tokens: int = 0

    @property
    def flagged(self) -> list:
        """Verified claims that need a second look: code marked them (a relation to an
        uncited entry), or the judge says the quotes do not support them, or another entry
        contradicts their "first" or "only"."""
        return [c for c in self.claims
                if "code_check" in c or ("judge" in c and is_flagged(c["judge"]))]


def summarise(name: str, args: dict, out: dict | None) -> str:
    """A one-line, human-readable outcome for a tool call, for the trace."""
    if name == "submit_answer":
        return f"{len(args.get('claims') or [])} claim(s) submitted"
    if out is None:
        return "not run"
    if "error" in out:
        return f"error: {out['error']}"
    if name == "search_entries":
        dates = [r["date"] for r in out.get("results", [])]
        return f"{len(dates)} result(s)" + (f": {', '.join(dates)}" if dates else "")
    if name == "get_entry":
        return f"entry {out.get('date')}"
    if name == "pain_trend":
        return f"{out.get('entries')} entries, pain {out.get('first_pain')} -> {out.get('last_pain')}"
    if name == "compare_periods":
        a, b = out["first_period"], out["second_period"]
        return (f"{a['start_date']}..{a['end_date']} vs {b['start_date']}..{b['end_date']}: "
                f"mean pain {a['mean_pain']} -> {b['mean_pain']}, "
                f"mean mobility {a['mean_mobility']} -> {b['mean_mobility']}")
    return "ok"


def run_agent(question: str, diary: Diary, llm: LLM, max_steps: int = 8,
              retriever: str = "bm25", embedder=None, judge: LLM | None = None,
              context: str = "", prior_seen: set[str] | frozenset[str] = frozenset(),
              exempt_dates: set[str] | frozenset[str] | None = None) -> Result:
    """Answer one question. With judge, a second model call checks each verified claim's
    quotes against its statement and marks it (claim["judge"]); nothing is removed.

    context: a recap of earlier turns (agent.session builds it), sent before the question.
    prior_seen: entries retrieved earlier in the same session; they count as sources, since
    the rule is "retrieved before citing", not "retrieved in this turn".
    exempt_dates: dates a claim may name without citing. Default: those the question names;
    a session adds the dates its earlier verified claims cited, since the model did not
    introduce them either."""
    box = ToolBox(diary, retriever, embedder)
    result = Result(attention=[
        {"date": e.date, "text": e.text} for e in attention_entries(diary)
    ], context_chars=len(context))
    first = f"{CONTEXT_HEADER}\n{context}\n\nQuestion: {question}" if context else question
    messages: list = [{"role": "user", "content": first}]
    submitted: dict | None = None
    seen_at_submit: set[str] = set()

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        reply = llm.complete(SYSTEM, messages, box.schemas)
        model_ms = round((time.perf_counter() - t0) * 1000)
        result.steps += 1
        usage = reply.get("usage", {})
        input_total, cache_read, cache_write = input_breakdown(usage)
        result.input_tokens += input_total
        result.output_tokens += usage.get("output_tokens", 0)
        result.cache_read_tokens += cache_read
        result.cache_write_tokens += cache_write
        record = {"step": step, "model_ms": model_ms,
                  "input_tokens": input_total, "cache_read_tokens": cache_read,
                  "output_tokens": usage.get("output_tokens", 0), "calls": []}
        result.trace.append(record)

        content = reply.get("content", [])
        messages.append({"role": "assistant", "content": content})
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if not tool_uses:
            text = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
            record["stopped_without_submit"] = text[:200]
            break  # the model stopped without submitting

        outputs = []
        for block in tool_uses:
            if block["name"] == "submit_answer":
                submitted = block.get("input", {})
                record["calls"].append({"tool": "submit_answer", "args": {"note": submitted.get("note", "")},
                                        "outcome": summarise("submit_answer", submitted, None)})
                # Only entries seen BEFORE this block count as sources.
                seen_at_submit = set(box.seen) | set(prior_seen)
                break
            t1 = time.perf_counter()
            out = box.call(block["name"], block.get("input", {}))
            record["calls"].append({"tool": block["name"], "args": block.get("input", {}),
                                    "outcome": summarise(block["name"], block.get("input", {}), out),
                                    "ms": round((time.perf_counter() - t1) * 1000)})
            result.tool_calls += 1
            if block["name"] == "pain_trend" and "error" not in out:
                result.metrics.append(out)
            if block["name"] == "compare_periods" and "error" not in out:
                result.comparisons.append(out)
            outputs.append({"type": "tool_result", "tool_use_id": block["id"], "content": str(out)})
        if submitted is not None:
            break
        messages.append({"role": "user", "content": outputs})

    result.retrieved = sorted(box.seen)
    if submitted is not None:
        result.finished = True
        result.note = str(submitted.get("note", ""))
        exempt = set(dates_named(question, diary)) | set(exempt_dates or ())
        result.claims, result.dropped = verify_claims(submitted.get("claims", []), diary, seen_at_submit,
                                                      exempt_dates=exempt)
        if judge is not None:
            for claim, verdict in zip(result.claims, judge_claims(judge, result.claims, diary)):
                claim["judge"] = {"verdict": verdict["verdict"], "reason": verdict["reason"]}
                if "history" in verdict:
                    claim["judge"]["history"] = verdict["history"]
                result.judge_input_tokens += verdict["input_tokens"]
                result.judge_output_tokens += verdict["output_tokens"]
    elif result.trace and not result.trace[-1].get("stopped_without_submit"):
        result.trace[-1]["hit_step_limit"] = True
    return result
