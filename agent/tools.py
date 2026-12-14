"""The tools the model may call. Numbers come from here, never from the model."""
from __future__ import annotations

import copy
from datetime import date as _date
from statistics import mean

from .corpus import Diary
from .retrieval import make_index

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
        "name": "compare_periods",
        "description": (
            "Compare statistics for pain and mobility between two periods. "
            "Date format is ISO (YYYY-MM-DD). The first period is from first_start to first_end, inclusive. "
            "The second period is from second_start to second_end, inclusive. "
            "The difference is the average pain and mobility in the second period minus those in the first period. "
            "Computed by code and shown to the clinician exactly as returned, so do not restate "
            "these numbers in your claims."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "first_start": {"type": "string"}, "first_end": {"type": "string"},
                "second_start": {"type": "string"}, "second_end": {"type": "string"},
            },
            "required": ["first_start", "first_end", "second_start", "second_end"],
        },
    },
    {
        "name": "submit_answer",
        "description": (
            "Finish. Give claims; each cites one to three retrieved entries, with a verbatim quote "
            "from each. Cite more than one only when the statement connects entries (a change, "
            "a 'first', something resumed or stopped). If the diary does not contain the answer, "
            "submit no claims and say so in note."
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
                            "citations": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 3,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "date": {"type": "string", "description": "ISO date of a retrieved entry"},
                                        "quote": {"type": "string", "description": "verbatim text from that entry"},
                                    },
                                    "required": ["date", "quote"],
                                },
                            },
                        },
                        "required": ["statement", "citations"],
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


# The search tool must describe how it behaves: with BM25, "no results" means no word
# matched; with embeddings, results ALWAYS come back, so the model has to judge whether
# they are relevant. A description that hid this would invite citing the nearest
# unrelated entry as evidence.
SEARCH_DESCRIPTIONS = {
    "bm25": TOOL_SCHEMAS[0]["description"],
    "embed": ("Search the diary by meaning (embeddings), so synonyms match. It ALWAYS returns "
              "the closest entries, even when none is relevant: read them and judge relevance "
              "yourself before using them."),
    "hybrid": ("Search the diary by keywords and by meaning combined, so synonyms match. It "
               "ALWAYS returns entries, even when none is relevant: read them and judge "
               "relevance yourself before using them."),
}


def tool_schemas(retriever: str = "bm25") -> list[dict]:
    schemas = copy.deepcopy(TOOL_SCHEMAS)
    schemas[0]["description"] = SEARCH_DESCRIPTIONS[retriever]
    return schemas


class ToolBox:
    """Runs tools and remembers which entries the model has actually seen."""

    def __init__(self, diary: Diary, retriever: str = "bm25", embedder=None):
        self.diary = diary
        self.index = make_index(diary, retriever, embedder)
        self.schemas = tool_schemas(retriever)
        self.seen: set[str] = set()

    def call(self, name: str, args: dict) -> dict:
        try:
            if name == "search_entries":
                return self._search(args)
            if name == "get_entry":
                return self._get(args)
            if name == "pain_trend":
                return self._trend(args)
            if name == "compare_periods":
                return self.compare_periods(args)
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

    def compare_periods(self, a: dict) -> dict:
        first = self._trend({"start_date": a["first_start"], "end_date": a["first_end"]})
        second = self._trend({"start_date": a["second_start"], "end_date": a["second_end"]})
        if "error" in first:
            return {"error": f"first period: {first['error']}"}
        if "error" in second:
            return {"error": f"second period: {second['error']}"}
        return {
            "first_period": first, "second_period": second,
            "pain_diff": round(second["mean_pain"] - first["mean_pain"], 2),
            "mobility_diff": round(second["mean_mobility"] - first["mean_mobility"], 2),
        }

