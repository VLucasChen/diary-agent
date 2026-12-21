import unittest

from agent.retrieval import BM25Index, tokenize
from tests.helpers import synthetic, tiny_diary


class RetrievalTests(unittest.TestCase):
    def test_tokenize_drops_stopwords_and_case(self):
        self.assertEqual(tokenize("The Knee IS swollen"), tokenize("knee swollen"))
        self.assertNotIn("the", tokenize("The knee"))

    def test_inflections_share_a_stem(self):
        for group in (("walk", "walked", "walking", "walks"),
                      ("exercise", "exercises", "exercised"),
                      ("change", "changed", "changes")):
            self.assertEqual(len({tokenize(w)[0] for w in group}), 1, group)

    def test_stemming_does_not_merge_unrelated_words(self):
        self.assertNotEqual(tokenize("stiff")[0], tokenize("stairs")[0])
        self.assertNotEqual(tokenize("swelling")[0], tokenize("swollen")[0])  # known limit

    def test_finds_the_entry_that_matches(self):
        hits = BM25Index(tiny_diary()).search("swollen knee")
        self.assertEqual(hits[0][1].date, "2026-01-01")

    def test_date_filter_excludes_outside_range(self):
        hits = BM25Index(tiny_diary()).search("knee walked exercises", start="2026-01-02")
        self.assertTrue(all(e.date >= "2026-01-02" for _, e in hits))

    def test_no_match_returns_nothing(self):
        self.assertEqual(BM25Index(tiny_diary()).search("medication"), [])

    def test_synthetic_planted_entries_rank_first(self):
        idx = BM25Index(synthetic())
        self.assertEqual(idx.search("swollen")[0][1].date, "2026-09-09")
        self.assertEqual(idx.search("stairs rail")[0][1].date, "2026-09-17")
        self.assertEqual(idx.search("without the stick")[0][1].date, "2026-10-01")

    def test_hyphenated_word_stays_whole(self):
        self.assertEqual(tokenize("knee-rail"), ["knee-rail"])
        self.assertNotIn("up", tokenize("What did the surgeon say at the follow-up appointment?"))
        self.assertNotIn("-", tokenize("knee - rail"))


if __name__ == "__main__":
    unittest.main()


class EmbeddingThresholdTests(unittest.TestCase):
    """A similarity threshold lets embedding search return fewer than `limit` entries, and
    nothing at all for a query unlike every entry: the zero-results signal BM25 has."""

    class Fake:
        """Unit vectors: the diary's three entries sit on three axes; a query is a mix."""
        def __init__(self, q):
            self.q = q

        def embed(self, texts, task):
            from agent.embeddings import DOCUMENT
            if task != DOCUMENT:
                return [self.q for _ in texts]
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]][:len(texts)]

    def test_without_a_threshold_every_search_fills_the_limit(self):
        from agent.retrieval import EmbeddingIndex
        from tests.helpers import tiny_diary
        index = EmbeddingIndex(tiny_diary(), self.Fake([0.9, 0.1, 0.0]))
        self.assertEqual(len(index.search("anything", limit=3)), 3)

    def test_threshold_drops_dissimilar_entries_and_can_return_nothing(self):
        from agent.retrieval import EmbeddingIndex
        from tests.helpers import tiny_diary
        index = EmbeddingIndex(tiny_diary(), self.Fake([0.9, 0.1, 0.0]), threshold=0.5)
        hits = index.search("anything", limit=3)
        self.assertEqual([e.date for _, e in hits], ["2026-01-01"])    # cosine 0.99; the others 0.11 and 0
        far = EmbeddingIndex(tiny_diary(), self.Fake([0.5, 0.5, 0.5]), threshold=0.9)
        self.assertEqual(far.search("anything", limit=3), [])

    def test_threshold_comes_from_the_argument_then_the_environment(self):
        from unittest import mock
        from agent.retrieval import embed_threshold, make_index, THRESHOLD_ENV
        from tests.helpers import tiny_diary
        self.assertIsNone(embed_threshold())
        with mock.patch.dict("os.environ", {THRESHOLD_ENV: "0.7"}):
            self.assertEqual(embed_threshold(), 0.7)
            self.assertEqual(embed_threshold(0.6), 0.6)
            self.assertEqual(make_index(tiny_diary(), "embed", self.Fake([1.0, 0.0, 0.0])).threshold, 0.7)
        self.assertIsNone(make_index(tiny_diary(), "embed", self.Fake([1.0, 0.0, 0.0])).threshold)
