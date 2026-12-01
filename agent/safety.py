"""Entries that need a clinician's eyes, found without involving the model.

This is a crude keyword list. It will miss phrasing it does not know and will flag
harmless uses of these words. It exists to show the design point: anything safety
related is detected by deterministic code over the WHOLE diary and shown verbatim,
so it can never be dropped, softened or summarised away by a language model. A real
deployment would need a clinically reviewed method.
"""
from __future__ import annotations

from .corpus import Diary, Entry

_TERMS = (
    "hopeless", "no point", "giving up", "give up", "can't go on", "cant go on",
    "want to die", "end it all", "kill myself", "suicid", "self-harm", "hurt myself",
)


def attention_entries(diary: Diary) -> list[Entry]:
    return [e for e in diary.entries if any(t in e.text.lower() for t in _TERMS)]
