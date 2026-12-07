import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.embeddings import (DOCUMENT, QUERY, CachedEmbedder, EmbeddingError,
                              GeminiEmbedder, cosine, live_embedder)
from agent.retrieval import RRF_K, BM25Index, EmbeddingIndex, HybridIndex, make_index
from agent.tools import ToolBox, tool_schemas
from tests.helpers import tiny_diary

# A stand-in for a real embedding model: each text becomes counts over a few
# "concepts", and synonyms map to the same concept. Enough to check the plumbing.
CONCEPTS = {
    "swell": ("swollen", "puffy", "swelling"),
    "exercise": ("exercises", "workout", "routine"),
    "aid": ("stick", "cane"),
    "walk": ("walk", "walked", "stroll"),
}


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts, task):
        self.calls.append((list(texts), task))
        return [[sum(text.lower().count(w) for w in words) + 0.01 for words in CONCEPTS.values()]
                for text in texts]


class FakeResponse:
    def __init__(self, data):
        self._body = json.dumps(data).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class CosineTests(unittest.TestCase):
    def test_identical_orthogonal_and_zero(self):
        self.assertAlmostEqual(cosine([1, 2], [2, 4]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)


class EmbeddingIndexTests(unittest.TestCase):
    def test_finds_a_synonym_bm25_cannot(self):
        diary = tiny_diary()
        self.assertEqual(BM25Index(diary).search("cane"), [])
        hits = EmbeddingIndex(diary, FakeEmbedder()).search("cane", limit=1)
        self.assertEqual(hits[0][1].date, "2026-01-03")

    def test_always_returns_entries_even_when_nothing_is_relevant(self):
        # the behaviour the tool description has to warn the model about
        hits = EmbeddingIndex(tiny_diary(), FakeEmbedder()).search("medication", limit=2)
        self.assertEqual(len(hits), 2)

    def test_documents_and_queries_use_their_task_types(self):
        fake = FakeEmbedder()
        EmbeddingIndex(tiny_diary(), fake).search("cane")
        self.assertEqual([task for _, task in fake.calls], [DOCUMENT, QUERY])

    def test_date_filter(self):
        hits = EmbeddingIndex(tiny_diary(), FakeEmbedder()).search("walk", start="2026-01-02")
        self.assertTrue(hits and all(e.date >= "2026-01-02" for _, e in hits))


class HybridTests(unittest.TestCase):
    def test_rrf_score_is_sum_of_reciprocal_ranks(self):
        diary = tiny_diary()
        hybrid = HybridIndex(BM25Index(diary), EmbeddingIndex(diary, FakeEmbedder()))
        score, entry = hybrid.search("swollen", limit=1)[0]
        self.assertEqual(entry.date, "2026-01-01")      # first in both lists
        self.assertAlmostEqual(score, 2 / (RRF_K + 1))

    def test_entry_found_only_by_meaning_still_comes_back(self):
        diary = tiny_diary()
        hybrid = HybridIndex(BM25Index(diary), EmbeddingIndex(diary, FakeEmbedder()))
        self.assertEqual(hybrid.search("cane", limit=1)[0][1].date, "2026-01-03")

    def test_make_index_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            make_index(tiny_diary(), "vector")


class CacheTests(unittest.TestCase):
    def test_miss_without_live_embedder_says_how_to_fix(self):
        with tempfile.TemporaryDirectory() as d:
            cache = CachedEmbedder(Path(d) / "c.json")
            with self.assertRaisesRegex(EmbeddingError, "build_embeddings"):
                cache.embed(["new text"], QUERY)

    def test_only_misses_go_to_the_live_embedder_and_save_round_trips(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            fake = FakeEmbedder()
            cache = CachedEmbedder(path, live=fake)
            cache.embed(["knee swollen", "cane"], DOCUMENT)
            cache.embed(["knee swollen", "walk"], DOCUMENT)
            self.assertEqual([texts for texts, _ in fake.calls], [["knee swollen", "cane"], ["walk"]])
            cache.save()
            again = CachedEmbedder(path)
            self.assertTrue(again.has(["knee swollen", "cane", "walk"], DOCUMENT))
            self.assertFalse(again.has(["knee swollen"], QUERY))   # task is part of the key

    def test_cache_for_another_model_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            path.write_text(json.dumps({"model": "other", "dims": 768, "vectors": {"x": [1]}}))
            self.assertEqual(CachedEmbedder(path).vectors, {})


class GeminiEmbedderTests(unittest.TestCase):
    def test_request_shape_and_response_parsing(self):
        sent = []

        def fake_urlopen(req, timeout):
            sent.append(json.loads(req.data))
            return FakeResponse({"embeddings": [{"values": [1.0, 0.0]}, {"values": [0.0, 1.0]}]})

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            vectors = GeminiEmbedder(api_key="k").embed(["a", "b"], QUERY)
        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        first = sent[0]["requests"][0]
        self.assertEqual(first["taskType"], QUERY)
        self.assertEqual(first["content"], {"parts": [{"text": "a"}]})
        self.assertEqual(first["model"], "models/gemini-embedding-001")

    def test_wrong_number_of_vectors_is_an_error(self):
        with mock.patch("urllib.request.urlopen",
                        lambda req, timeout: FakeResponse({"embeddings": [{"values": [1.0]}]})):
            with self.assertRaises(EmbeddingError):
                GeminiEmbedder(api_key="k").embed(["a", "b"], QUERY)

    def test_live_runs_need_a_gemini_key_except_bm25(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(live_embedder("bm25"))
            with self.assertRaisesRegex(EmbeddingError, "GEMINI_API_KEY"):
                live_embedder("hybrid")


class ToolTests(unittest.TestCase):
    def test_search_description_warns_when_results_always_come_back(self):
        self.assertNotIn("ALWAYS", tool_schemas("bm25")[0]["description"])
        self.assertIn("judge relevance", tool_schemas("embed")[0]["description"])
        self.assertIn("judge relevance", tool_schemas("hybrid")[0]["description"])

    def test_toolbox_with_embeddings_records_seen_entries(self):
        box = ToolBox(tiny_diary(), "embed", FakeEmbedder())
        out = box.call("search_entries", {"query": "cane", "limit": 1})
        self.assertEqual(out["results"][0]["date"], "2026-01-03")
        self.assertEqual(box.seen, {"2026-01-03"})


if __name__ == "__main__":
    unittest.main()
