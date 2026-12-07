"""Text embeddings: a Gemini client and a cache file in front of it.

An embedding turns a text into a vector so that texts with similar meaning land close
together, even when they share no words ("cane" and "stick"). Diary entries are
embedded once; each search query is embedded when it is asked.

The cache (data/embeddings_cache.json) holds the vectors for every diary entry and
every evaluation query, so the retrieval evaluation and CI run offline with no key.
Only a new, unseen query needs a live API call.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from .llm import _retry_delay

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
BATCH = 100
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "data" / "embeddings_cache.json"

# Gemini embeds documents and queries slightly differently; the task type says which.
DOCUMENT, QUERY = "RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    def embed(self, texts: list[str], task: str) -> list[list[float]]: ...


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class GeminiEmbedder:
    def __init__(self, api_key: str | None = None, model: str = EMBED_MODEL,
                 dims: int = EMBED_DIMS, timeout: float = 60.0, retries: int = 3):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise EmbeddingError("set GEMINI_API_KEY to compute embeddings")
        self.model, self.dims, self.timeout, self.retries = model, dims, timeout, retries

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH):
            out.extend(self._batch(texts[i:i + BATCH], task))
        return out

    def _batch(self, texts: list[str], task: str) -> list[list[float]]:
        body = json.dumps({"requests": [
            {"model": f"models/{self.model}", "content": {"parts": [{"text": t}]},
             "taskType": task, "outputDimensionality": self.dims}
            for t in texts
        ]}).encode()
        headers = {"content-type": "application/json", "x-goog-api-key": self.api_key}
        url = EMBED_URL.format(model=self.model)
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read()
                if exc.code in (429, 500, 502, 503) and attempt < self.retries:
                    time.sleep(_retry_delay(detail, attempt))
                    continue
                raise EmbeddingError(f"HTTP {exc.code}: {detail[:200]!r}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
                    continue
                raise EmbeddingError(f"network error: {exc}") from exc
        vectors = [e.get("values") for e in data.get("embeddings", [])]
        if len(vectors) != len(texts) or not all(vectors):
            raise EmbeddingError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        return vectors


def _key(text: str, task: str) -> str:
    return task + ":" + hashlib.sha256(text.encode()).hexdigest()[:16]


class CachedEmbedder:
    """Looks vectors up in the cache file; asks the live embedder only for misses.

    With no live embedder (no key), a miss is an error that says how to fill the cache.
    New vectors are kept in memory; call save() to write them to disk.
    """

    def __init__(self, path: str | Path = DEFAULT_CACHE, live: Embedder | None = None,
                 model: str = EMBED_MODEL, dims: int = EMBED_DIMS):
        self.path, self.live = Path(path), live
        self.model, self.dims = model, dims
        self.vectors: dict[str, list[float]] = {}
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if raw.get("model") == model and raw.get("dims") == dims:
                self.vectors = raw["vectors"]

    def has(self, texts: list[str], task: str) -> bool:
        return all(_key(t, task) in self.vectors for t in texts)

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if _key(t, task) not in self.vectors]
        if missing:
            if self.live is None:
                raise EmbeddingError(
                    f"{len(missing)} text(s) not in {self.path.name}; run "
                    "`python -m evals.build_embeddings` with GEMINI_API_KEY set")
            for t, v in zip(missing, self.live.embed(missing, task)):
                self.vectors[_key(t, task)] = v
        return [self.vectors[_key(t, task)] for t in texts]

    def save(self) -> None:
        rounded = {k: [round(x, 5) for x in v] for k, v in sorted(self.vectors.items())}
        self.path.write_text(json.dumps(
            {"model": self.model, "dims": self.dims, "vectors": rounded}, separators=(",", ":")),
            encoding="utf-8")


def default_embedder() -> CachedEmbedder:
    """Cache first; live Gemini calls for misses only if GEMINI_API_KEY is set."""
    live = GeminiEmbedder() if os.environ.get("GEMINI_API_KEY") else None
    return CachedEmbedder(live=live)


def live_embedder(retriever: str) -> CachedEmbedder | None:
    """For a live agent run. The model writes its own queries, which are never in the
    cache, so any retriever other than bm25 needs GEMINI_API_KEY (whichever model answers)."""
    if retriever == "bm25":
        return None
    if not os.environ.get("GEMINI_API_KEY"):
        raise EmbeddingError(f"--retriever {retriever} embeds each search query live: "
                             "set GEMINI_API_KEY (the answering model can still be Claude)")
    return default_embedder()
