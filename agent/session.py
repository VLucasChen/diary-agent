"""A conversation: several questions in a row, with the earlier turns as context.

run_agent answers one question and forgets. A Session keeps what the next question needs:

  - which entries were retrieved so far (so a follow-up may cite them without searching
    again: the rule is "retrieved before citing", and an earlier turn's retrieval counts);
  - a recap of the earlier turns for the model: each question, its verified claims with
    their citations, its note. Tool results are NOT carried over; they are the bulk of a
    turn's tokens and the claims already hold the quotes that survived verification. If
    the model needs more of an entry it looks it up again.

The recap has a size budget. Over budget, the oldest turns lose detail first: their note,
then their claims (leaving the question and the dates it cited), then the turn itself. When
turns are dropped the recap says so in its first line: without that, the model took "the
first thing I asked" to mean the oldest turn it could still see and answered confidently
and wrongly (three of three runs at a 350-character budget). The recap also records how
many turns were kept in full so an evaluation can see when squeezing happened. The notice
itself (about 95 characters) sits on top of the budget.
"""
from __future__ import annotations

from dataclasses import dataclass

from .agent import Result, run_agent
from .corpus import Diary
from .llm import LLM
from .verify import claim_dates

DEFAULT_BUDGET = 2500   # characters of recap; roughly 600 tokens


@dataclass
class Turn:
    question: str
    result: Result


@dataclass
class Recap:
    text: str
    turns: int          # turns present in any form
    full: int           # turns with claims and note intact
    chars: int
    omitted: int = 0    # turns dropped entirely for space


def _turn_block(turn: Turn, level: int) -> str:
    """level 0: question, claims, note. 1: question, claims. 2: question and cited dates."""
    r = turn.result
    lines = [f"Q: {turn.question}"]
    if not r.finished:
        lines.append("  (no answer was submitted)")
    elif level <= 1:
        if r.claims:
            for c in r.claims:
                lines.append(f"  - {c['statement']} [{', '.join(claim_dates(c))}]")
        else:
            lines.append("  - no claim could be supported")
        for m in r.metrics:
            lines.append(f"  - computed: pain {m['first_pain']} -> {m['last_pain']} over {m['entries']} entries "
                         f"({m['start_date']} to {m['end_date']})")
        if level == 0 and r.note:
            lines.append(f"  note: {r.note}")
    else:
        dates = sorted({d for c in r.claims for d in claim_dates(c)})
        lines.append(f"  (cited {', '.join(dates)})" if dates else "  (no claim could be supported)")
    return "\n".join(lines)


def build_recap(turns: list[Turn], budget: int = DEFAULT_BUDGET) -> Recap:
    """Newest turns keep the most detail. Deterministic, so a test can pin the layout."""
    if not turns:
        return Recap("", 0, 0, 0)
    levels = [0] * len(turns)

    def render() -> str:
        return "\n\n".join(_turn_block(t, lv) for t, lv in zip(turns, levels) if lv < 3)

    text = render()
    # Degrade oldest first, one level at a time, until it fits or nothing is left.
    for level in (1, 2, 3):
        for i in range(len(turns)):
            if len(text) <= budget:
                break
            if levels[i] < level:
                levels[i] = level
                text = render()
    kept = [lv for lv in levels if lv < 3]
    omitted = len(levels) - len(kept)
    if omitted:
        text = (f"({omitted} earlier turn{'s' if omitted > 1 else ''} omitted for space; "
                f"if the question refers to them, say that you cannot see them)\n\n" + text).rstrip()
    return Recap(text, len(kept), sum(1 for lv in kept if lv == 0), len(text), omitted)


class Session:
    def __init__(self, diary: Diary, llm: LLM, max_steps: int = 8, retriever: str = "bm25",
                 embedder=None, judge: LLM | None = None, budget: int = DEFAULT_BUDGET, repair: bool = True,
                 memory_notes: list[str] | None = None):
        self.diary, self.llm, self.max_steps = diary, llm, max_steps
        self.retriever, self.embedder, self.judge, self.budget = retriever, embedder, judge, budget
        self.repair = repair
        self.memory_notes = list(memory_notes or [])
        self.turns: list[Turn] = []
        self.seen: set[str] = set()
        self.last_recap: Recap = Recap("", 0, 0, 0)

    def ask(self, question: str) -> Result:
        recap = build_recap(self.turns, self.budget)
        context = recap.text
        if self.memory_notes:
            notes = "\n".join(f"- {n}" for n in self.memory_notes)
            context = (f"From earlier sessions (reviewer decisions; not evidence, cite the diary):\n{notes}"
                       + (f"\n\n{context}" if context else ""))
        self.last_recap = recap
        # Dates the earlier turns established (in verified claims) may be named without a
        # citation, like dates in the question: "before the first walk (2026-10-01)" in turn 3
        # refers to turn 1's answer, which the clinician has already seen with its quote.
        established = {d for t in self.turns for c in t.result.claims for d in claim_dates(c)}
        result = run_agent(question, self.diary, self.llm, max_steps=self.max_steps,
                           retriever=self.retriever, embedder=self.embedder, judge=self.judge,
                           context=context, prior_seen=frozenset(self.seen), exempt_dates=established,
                           repair=self.repair)
        self.seen.update(result.retrieved)
        self.turns.append(Turn(question, result))
        return result
