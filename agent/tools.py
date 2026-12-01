"""The tools the model may call. Numbers come from here, never from the model."""
from __future__ import annotations

from datetime import date as _date
from statistics import mean

from .corpus import Diary
from .retrieval import BM25Index

MAX_RESULTS = 10

TOOL_SCHEMAS = [
    {
        "name": "search_entries",
        "description": "Keyword search over the diary. Returns the full text of the best matching entries.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "start_date": {"type": "string", "description": "ISO date, optional"},
                "end_date": {"type": "string", "description": "ISO date, optional"},
                "limit": {"type": "integer", "description": f"1 to {MAX_RESULTS}, default 5"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_entry",
        "description": "Return the diary entry for one date.",
        "input_schema": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "ISO date"}},
            "required": ["date"],
        },
    },
    {
        "name": "pain_trend",
        "description": "Computed statistics for pain and mobility between two dates (inclusive).",
        "input_schema": {
            "type": "object",
            "properties": {"start_date": {"type": "string"}, "end_date": {"type": "string"}},
            "required": ["start_date", "end_date"],
        },
    },
    {
        "name": "submit_answer",
        "description": (
            "Finish. Give claims, each supported by a verbatim quote from one retrieved entry. "
            "If the diary does not contain the answer, submit no claims and say so in note."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "claims": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "statement": {"type": "string"},
                            "date": {"type": "string"},
                            "quote": {"type": "string"},
                        },
                        "required": ["statement", "date", "quote"],
                    },
                },
                "note": {"type": "string"},
            },
            "required": ["claims"],
        },
    },
]


def _iso(value) -> str:
    if not isinstance(value, str):
        raise ValueError("date must be a string")
    return _date.fromisoformat(value).isoformat()


class ToolBox:
    """Runs tools and remembers which entries the model has actually seen."""

    def __init__(self, diary: Diary):
        self.diary = diary
        self.index = BM25Index(diary)
        self.seen: set[str] = set()

    def call(self, name: str, args: dict) -> dict:
        try:
            if name == "search_entries":
                return self._search(args)
            if name == "get_entry":
                return self._get(args)
            if name == "pain_trend":
                return self._trend(args)
            return {"error": f"unknown tool {name!r}"}
        except (ValueError, TypeError, KeyError) as exc:
            # Returned to the model so it can correct itself, not raised.
            return {"error": str(exc)}

    def _search(self, a: dict) -> dict:
        query = a["query"]
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        start = _iso(a["start_date"]) if a.get("start_date") else None
        end = _iso(a["end_date"]) if a.get("end_date") else None
        limit = max(1, min(int(a.get("limit", 5)), MAX_RESULTS))
        hits = self.index.search(query, limit, start, end)
        self.seen.update(e.date for _, e in hits)
        return {"results": [{"date": e.date, "pain": e.pain, "mobility": e.mobility, "text": e.text}
                            for _, e in hits]}

    def _get(self, a: dict) -> dict:
        entry = self.diary.by_date(_iso(a["date"]))
        if entry is None:
            return {"error": "no entry on that date"}
        self.seen.add(entry.date)
        return {"date": entry.date, "pain": entry.pain, "mobility": entry.mobility, "text": entry.text}

    def _trend(self, a: dict) -> dict:
        start, end = _iso(a["start_date"]), _iso(a["end_date"])
        rows = [e for e in self.diary.entries if start <= e.date <= end]
        if not rows:
            return {"error": "no entries in that range"}
        pain = [e.pain for e in rows]
        mob = [e.mobility for e in rows]
        return {
            "start_date": start, "end_date": end, "entries": len(rows),
            "first_pain": pain[0], "last_pain": pain[-1],
            "mean_pain": round(mean(pain), 2), "min_pain": min(pain), "max_pain": max(pain),
            "first_mobility": mob[0], "last_mobility": mob[-1], "mean_mobility": round(mean(mob), 2),
        }
