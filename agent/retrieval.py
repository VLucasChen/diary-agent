"""Three ways to search the diary, all with the same search() signature.

BM25Index      keyword match. No API call, no cost, explainable. Misses synonyms
               ("cane" vs "stick") and returns nothing when no word matches.
EmbeddingIndex nearest entries by meaning (cosine similarity of embeddings). Finds
               synonyms, but ALWAYS returns the closest entries, relevant or not.
HybridIndex    reciprocal rank fusion of the two: an entry ranked high by either
               search ranks high overall.

The corpus is dozens of entries, so a Python list of vectors is the whole "vector
store". evals/retrieval_eval.py measures the three against each other.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

from .corpus import Diary, Entry
from .embeddings import DOCUMENT, QUERY, Embedder, cosine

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
    return [stem(t) for t in re.findall(r"[a-z0-9']+(?:-[a-z0-9']+)*", text.lower()) if t not in _STOP]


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


def _in_range(entry: Entry, start: str | None, end: str | None) -> bool:
    return not ((start and entry.date < start) or (end and entry.date > end))


class EmbeddingIndex:
    """Cosine similarity over the entry vectors. Every entry has some similarity to every
    query, so without a threshold a search always returns `limit` entries and the "zero
    results" signal BM25 gives is lost; with one, entries below it are not returned."""

    def __init__(self, diary: Diary, embedder: Embedder, threshold: float | None = None):
        self.entries = list(diary.entries)
        self.embedder = embedder
        self.threshold = threshold
        self.vectors = embedder.embed([e.text for e in self.entries], DOCUMENT)

    def search(self, query: str, limit: int = 5, start: str | None = None,
               end: str | None = None) -> list[tuple[float, Entry]]:
        qv = self.embedder.embed([query], QUERY)[0]
        scored = [(cosine(qv, v), e) for e, v in zip(self.entries, self.vectors)
                  if _in_range(e, start, end)]
        if self.threshold is not None:
            scored = [p for p in scored if p[0] >= self.threshold]
        scored.sort(key=lambda p: (-p[0], p[1].date))
        return scored[:limit]


RRF_K = 60  # the constant from the original RRF paper; damps the gap between ranks 1 and 2


class HybridIndex:
    """Reciprocal rank fusion: score = sum over searches of 1 / (RRF_K + rank).

    Uses ranks, not raw scores, so BM25 scores (unbounded) and cosine similarities
    (-1 to 1) never have to be put on one scale.
    """

    def __init__(self, bm25: BM25Index, emb: EmbeddingIndex, depth: int = 20):
        self.bm25, self.emb, self.depth = bm25, emb, depth

    def search(self, query: str, limit: int = 5, start: str | None = None,
               end: str | None = None) -> list[tuple[float, Entry]]:
        fused: dict[str, float] = {}
        by_date: dict[str, Entry] = {}
        for index in (self.bm25, self.emb):
            for rank, (_, e) in enumerate(index.search(query, self.depth, start, end), 1):
                fused[e.date] = fused.get(e.date, 0.0) + 1 / (RRF_K + rank)
                by_date[e.date] = e
        scored = [(s, by_date[d]) for d, s in fused.items()]
        scored.sort(key=lambda p: (-p[0], p[1].date))
        return scored[:limit]


RETRIEVERS = ("bm25", "embed", "hybrid")


THRESHOLD_ENV = "DIARY_AGENT_EMBED_THRESHOLD"


def embed_threshold(value: float | None = None) -> float | None:
    """The similarity threshold for embedding search: the argument, else the environment
    variable, else None (no threshold, the behaviour every run before 2026-12-22 had)."""
    if value is not None:
        return value
    raw = os.environ.get(THRESHOLD_ENV, "").strip()
    return float(raw) if raw else None


def make_index(diary: Diary, kind: str = "bm25", embedder: Embedder | None = None,
               threshold: float | None = None):
    if kind == "bm25":
        return BM25Index(diary)
    if kind not in RETRIEVERS:
        raise ValueError(f"unknown retriever {kind!r}; choose from {', '.join(RETRIEVERS)}")
    if embedder is None:
        from .embeddings import default_embedder
        embedder = default_embedder()
    emb = EmbeddingIndex(diary, embedder, threshold=embed_threshold(threshold))
    return emb if kind == "embed" else HybridIndex(BM25Index(diary), emb)
