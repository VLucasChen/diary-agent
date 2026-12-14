"""Clinician sign-off: nothing the model wrote is released until a person approves it.

The agent's answer is a draft. Code has already dropped claims that cannot show a source,
and the judge (if used) has marked claims whose quotes may not support them. What is left
still goes to a person: each claim is approved or rejected one by one, then the whole
report is released or not. Only approved claims are released as the answer; rejected ones
are kept apart with the reviewer's reason, and the report records who decided what and
when, so it can be audited later.

The questions are asked through two functions passed in (ask, confirm), so the CLI can
prompt on a terminal and the tests can answer from a script.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from .judge import check_lines

APPROVE, REJECT, STOP = "approve", "reject", "stop"

# ask(claim, position, total) -> (APPROVE | REJECT | STOP, reason)
Ask = Callable[[dict, int, int], "tuple[str, str]"]
# confirm(summary line) -> True to release the report
Confirm = Callable[[str], bool]


def review(question: str, result, reviewer: str, ask: Ask, confirm: Confirm) -> dict | None:
    """Return the signed-off report, or None if the reviewer stopped or did not release it."""
    if not reviewer.strip():
        raise ValueError("a reviewer name is required")
    approved, rejected = [], []
    for i, claim in enumerate(result.claims, 1):
        decision, reason = ask(claim, i, len(result.claims))
        if decision == STOP:
            return None
        if decision not in (APPROVE, REJECT):
            raise ValueError(f"unknown decision {decision!r}")
        (approved if decision == APPROVE else rejected).append({**claim, "review_note": reason})

    line = (f"{len(approved)} approved, {len(rejected)} rejected"
            + (f", {len(result.attention)} attention entr{'y' if len(result.attention) == 1 else 'ies'}"
               if result.attention else ""))
    if not confirm(line):
        return None
    return {
        "question": question,
        "reviewed_by": reviewer.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "approved_claims": approved,
        "rejected_claims": rejected,
        # Found or computed by code, not written by the model, so released as they are.
        "attention": result.attention,
        "metrics": result.metrics,
        "comparisons": result.comparisons,
        "model_note": result.note,
        "dropped_by_code": len(result.dropped),
    }


def terminal_ask(claim: dict, i: int, n: int) -> tuple[str, str]:
    """Prompt on the terminal. End of input counts as stop, so nothing is released by accident."""
    print(f"\n[{i}/{n}] {claim['statement']}")
    for cit in claim["citations"]:
        print(f"      [{cit['date']}] \"{cit['quote']}\"")
    for line in check_lines(claim):
        print(f"      {line}")
    while True:
        try:
            choice = input("      approve / reject / stop [a/r/s]: ").strip().lower()
        except EOFError:
            return STOP, ""
        if choice in ("a", "approve"):
            return APPROVE, ""
        if choice in ("r", "reject"):
            try:
                return REJECT, input("      reason (optional): ").strip()
            except EOFError:
                return REJECT, ""
        if choice in ("s", "stop"):
            return STOP, ""


def terminal_confirm(line: str) -> bool:
    try:
        return input(f"\nRelease this report ({line})? [y/N]: ").strip().lower() in ("y", "yes")
    except EOFError:
        return False
