"""BM25 keyword retrieval over diary entries.

Why BM25 and not embeddings: the corpus is one patient's diary (dozens of short
entries) and the questions use the patient's own words, so exact-term matching is
a strong baseline that needs no API call, no vector store and no cost. Embeddings
are the first exercise in LEARN.md, measured against this baseline.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .corpus import Diary, Entry

_STOP = frozenset(
    "a an and are as at be but by for from had has have i in is it its me my of on or so that the to was were with did do does how what when why which who where".split()
)


_SUFFIXES = ("ing", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """Crude suffix stripping so "walking", "walked" and "walk" match.

    Deliberately simple and applied to documents and queries alike, so the stems only
    need to agree with each other, not be real words. It does NOT link different words
    ("swelling" vs "swollen"); that needs synonyms or embeddings.
    """
    if len(word) > 4:
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and not word.endswith("ss"):
                word = word[: -len(suffix)]
                break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in re.findall(r"[a-z0-9']+", text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, diary: Diary, k1: float = 1.5, b: float = 0.75):
        self.entries = list(diary.entries)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(e.text)) for e in self.entries]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        doc_freq: Counter[str] = Counter()
        for d in self.docs:
            doc_freq.update(d.keys())
        n = len(self.entries)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in doc_freq.items()}

    def search(self, query: str, limit: int = 5, start: str | None = None,
               end: str | None = None) -> list[tuple[float, Entry]]:
        terms = tokenize(query)
        scored: list[tuple[float, Entry]] = []
        for entry, doc, length in zip(self.entries, self.docs, self.lens):
            if (start and entry.date < start) or (end and entry.date > end):
                continue
            score = 0.0
            for t in terms:
                f = doc.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda p: (-p[0], p[1].date))
        return scored[:limit]
