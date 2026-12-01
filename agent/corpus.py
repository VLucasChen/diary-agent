"""A diary: dated entries with a pain score, a mobility score and free text."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Entry:
    date: str      # ISO yyyy-mm-dd
    pain: int      # 0-10, reported by the patient
    mobility: int  # 0-10, reported by the patient
    text: str


@dataclass(frozen=True)
class Diary:
    patient_id: str
    entries: tuple[Entry, ...]

    def by_date(self, date: str) -> Entry | None:
        return next((e for e in self.entries if e.date == date), None)


def load_diary(path: str | Path) -> Diary:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = tuple(Entry(**e) for e in raw["entries"])
    dates = [e.date for e in entries]
    if len(set(dates)) != len(dates):
        raise ValueError("diary has duplicate entry dates")
    return Diary(raw["patient_id"], entries)
