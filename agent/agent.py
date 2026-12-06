"""The agent loop: ask, let the model call tools, stop when it submits an answer."""
from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Diary
from .llm import LLM
from .safety import attention_entries
from .tools import TOOL_SCHEMAS, ToolBox
from .verify import verify_claims

SYSTEM = """You answer a clinician's questions about ONE patient's recovery diary.

Use the tools to look entries up. Do not answer from memory or general knowledge.
Every statement you make must be supported by a verbatim quote from a single diary
entry that you retrieved with a tool. Finish by calling submit_answer exactly once.
If the diary does not contain the answer, submit an empty claims list and say so in
note. Absence is a valid answer: if two or three searches with different wording
(synonyms, related terms) find nothing relevant, stop searching and submit. More
searches will not create evidence that is not there.
Report what the patient wrote. Never diagnose, and never recommend treatment."""


@dataclass
class Result:
    claims: list = field(default_factory=list)       # verified
    dropped: list = field(default_factory=list)      # failed verification, with the reason
    metrics: list = field(default_factory=list)      # pain_trend outputs, computed by code
    attention: list = field(default_factory=list)    # safety entries, found by code
    note: str = ""
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    finished: bool = False                           # False = never called submit_answer


def run_agent(question: str, diary: Diary, llm: LLM, max_steps: int = 8) -> Result:
    box = ToolBox(diary)
    result = Result(attention=[
        {"date": e.date, "text": e.text} for e in attention_entries(diary)
    ])
    messages: list = [{"role": "user", "content": question}]
    submitted: dict | None = None
    seen_at_submit: set[str] = set()

    for _ in range(max_steps):
        reply = llm.complete(SYSTEM, messages, TOOL_SCHEMAS)
        result.steps += 1
        usage = reply.get("usage", {})
        result.input_tokens += usage.get("input_tokens", 0)
        result.output_tokens += usage.get("output_tokens", 0)

        content = reply.get("content", [])
        messages.append({"role": "assistant", "content": content})
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if not tool_uses:
            break  # the model stopped without submitting

        outputs = []
        for block in tool_uses:
            if block["name"] == "submit_answer":
                submitted = block.get("input", {})
                # Only entries seen BEFORE this block count as sources.
                seen_at_submit = set(box.seen)
                break
            out = box.call(block["name"], block.get("input", {}))
            result.tool_calls += 1
            if block["name"] == "pain_trend" and "error" not in out:
                result.metrics.append(out)
            outputs.append({"type": "tool_result", "tool_use_id": block["id"], "content": str(out)})
        if submitted is not None:
            break
        messages.append({"role": "user", "content": outputs})

    if submitted is not None:
        result.finished = True
        result.note = str(submitted.get("note", ""))
        result.claims, result.dropped = verify_claims(submitted.get("claims", []), diary, seen_at_submit)
    return result
