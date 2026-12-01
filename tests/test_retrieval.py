import unittest

from agent.retrieval import BM25Index, tokenize
from tests.helpers import synthetic, tiny_diary


class RetrievalTests(unittest.TestCase):
    def test_tokenize_drops_stopwords_and_case(self):
        self.assertEqual(tokenize("The Knee IS swollen"), ["knee", "swollen"])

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


if __name__ == "__main__":
    unittest.main()
