import unittest

from agent.tools import ToolBox
from tests.helpers import tiny_diary


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.box = ToolBox(tiny_diary())

    def test_search_records_what_was_seen(self):
        out = self.box.call("search_entries", {"query": "swollen"})
        self.assertEqual([r["date"] for r in out["results"]], ["2026-01-01"])
        self.assertEqual(self.box.seen, {"2026-01-01"})

    def test_unseen_entries_are_not_marked_seen(self):
        self.box.call("search_entries", {"query": "swollen"})
        self.assertNotIn("2026-01-03", self.box.seen)

    def test_pain_trend_is_computed_by_code(self):
        out = self.box.call("pain_trend", {"start_date": "2026-01-01", "end_date": "2026-01-03"})
        self.assertEqual((out["first_pain"], out["last_pain"], out["mean_pain"]), (8, 4, 6.0))
        self.assertEqual(out["mean_mobility"], 4.0)

    def test_bad_date_is_returned_as_error_not_raised(self):
        out = self.box.call("get_entry", {"date": "yesterday"})
        self.assertIn("error", out)

    def test_unknown_tool_and_missing_entry(self):
        self.assertIn("error", self.box.call("delete_everything", {}))
        self.assertIn("error", self.box.call("get_entry", {"date": "2030-01-01"}))

    def test_limit_is_capped(self):
        out = self.box.call("search_entries", {"query": "knee walked exercises", "limit": 999})
        self.assertLessEqual(len(out["results"]), 10)


if __name__ == "__main__":
    unittest.main()
