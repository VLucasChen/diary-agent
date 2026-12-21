"""Memory across sessions: what reviewers decided before, offered as hints, never as evidence.

A session forgets everything when it ends. The one thing worth keeping is the reviewer's
verdicts: a claim they rejected last week should not come back unchanged, and the questions
they asked say what they care about. So a release (agent.review) is recorded here, and a new
question recalls the nearest earlier reviews, by word overlap with their questions, as short
notes for the model and the page.

What memory is not: a source. Notes are labelled "not evidence" and verification is
unchanged, so a claim still needs a quote from an entry retrieved in this session; memory
can steer what the model looks for, not what it may say. The store is a JSON file next to
the reports; a real deployment would key it by patient and reviewer in a database.
"""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import tokenize
from .verify import claim_dates

MAX_NOTES = 4
# Words that say nothing about WHICH question was asked: every question about this patient
# can contain them, so sharing one is not a match. Found by evals/memory_eval.py
# --recall-check: with "patient" counted, one review was recalled for 7 of 8 unrelated
# questions.
GENERIC = frozenset("patient patients write wrote written diary entry entries note notes record".split())
# Long enough for a question, a rejected statement and its reason: at 220 the reason of a
# typical rejection was cut off, and the model said so in a live run.
MAX_NOTE_CHARS = 320


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records: list[dict] = []
        if self.path.exists():
            self.records = json.loads(self.path.read_text(encoding="utf-8"))

    def record(self, report: dict, patient_id: str) -> dict:
        """Keep what a released report decided. Returns the record."""
        def compact(claims):
            return [{"statement": c["statement"], "dates": claim_dates(c), "note": c.get("review_note", "")}
                    for c in claims]
        rec = {"patient_id": patient_id, "question": report["question"], "reviewed_by": report["reviewed_by"],
               "reviewed_at": report["reviewed_at"], "approved": compact(report["approved_claims"]),
               "rejected": compact(report["rejected_claims"])}
        self.records.append(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, indent=1, ensure_ascii=False), encoding="utf-8")
        return rec

    def recall(self, question: str, patient_id: str, limit: int = MAX_NOTES) -> list[str]:
        """Notes from the earlier reviews whose questions share the most words with this one.
        Rejections come first within a review: they are the part worth not repeating."""
        words = set(tokenize(question)) - GENERIC
        scored = []
        for rec in self.records:
            if rec["patient_id"] != patient_id:
                continue
            overlap = len(words & set(tokenize(rec["question"])))
            if overlap:
                scored.append((overlap, rec["reviewed_at"], rec))
        scored.sort(key=lambda t: (-t[0], t[1]))
        notes = []
        for _, _, rec in scored:
            when = rec["reviewed_at"][:10]
            for c in rec["rejected"]:
                why = f" ({c['note']})" if c["note"] else ""
                notes.append(_clip(f"{when}, asked \"{rec['question']}\": the reviewer REJECTED \"{c['statement']}\"{why}"))
            if rec["approved"]:
                dates = sorted({d for c in rec["approved"] for d in c["dates"]})
                notes.append(_clip(f"{when}, asked \"{rec['question']}\": {len(rec['approved'])} claim(s) approved, "
                                   f"citing {', '.join(dates)}"))
            if len(notes) >= limit:
                break
        return notes[:limit]


def _clip(text: str) -> str:
    return text if len(text) <= MAX_NOTE_CHARS else text[:MAX_NOTE_CHARS - 1] + "…"
