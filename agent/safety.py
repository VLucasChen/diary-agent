"""Entries that need a clinician's eyes, found without involving the model.

This is a crude keyword list. It will miss phrasing it does not know and will flag
harmless uses of these words. It exists to show the design point: anything safety
related is detected by deterministic code over the WHOLE diary and shown verbatim,
so it can never be dropped, softened or summarised away by a language model. A real
deployment would need a clinically reviewed method.
"""
from __future__ import annotations

import re

from .corpus import Diary, Entry

_TERMS = (
    "hopeless", "no point", "giving up", "give up", "can't go on", "cant go on",
    "want to die", "end it all", "kill myself", "suicid", "self-harm", "hurt myself",
)
# Whole words, so "no pointer" or "pinpoint" do not match; "suicid" is a stem and may
# continue ("suicidal"); straight and curly apostrophes both count.
_ALTERNATIVES = [re.escape(t).replace("'", "['\u2019]") + ("[a-z]*" if t == "suicid" else "") for t in _TERMS]
_PATTERN = re.compile(r"(?<![a-z])(?:" + "|".join(_ALTERNATIVES) + r")(?![a-z])")


def attention_entries(diary: Diary) -> list[Entry]:
    return [e for e in diary.entries if _PATTERN.search(e.text.lower())]
