import unittest

from agent.verify import verify_claims
from tests.helpers import tiny_diary

SEEN = {"2026-01-01", "2026-01-03"}


def claim(date, quote, statement="x"):
    return {"statement": statement, "date": date, "quote": quote}


class VerifyTests(unittest.TestCase):
    def check(self, c, seen=SEEN):
        kept, dropped = verify_claims([c], tiny_diary(), seen)
        return kept, dropped

    def test_exact_quote_is_kept(self):
        kept, dropped = self.check(claim("2026-01-01", "Knee swollen and warm"))
        self.assertEqual((len(kept), len(dropped)), (1, 0))

    def test_case_and_spacing_are_ignored(self):
        kept, _ = self.check(claim("2026-01-01", "knee   SWOLLEN and warm"))
        self.assertEqual(len(kept), 1)

    def test_invented_quote_is_dropped(self):
        _, dropped = self.check(claim("2026-01-01", "Severe pain, needs a scan"))
        self.assertEqual(dropped[0]["reason"], "quote not found in the cited entry")

    def test_entry_never_retrieved_is_dropped_even_if_quote_is_right(self):
        _, dropped = self.check(claim("2026-01-02", "Did the exercises twice"))
        self.assertIn("not retrieved", dropped[0]["reason"])

    def test_short_quote_is_dropped(self):
        _, dropped = self.check(claim("2026-01-01", "knee"))
        self.assertEqual(dropped[0]["reason"], "quote too short to check")

    def test_malformed_claims_do_not_crash(self):
        kept, dropped = verify_claims([None, {"date": 3}, "text"], tiny_diary(), SEEN)
        self.assertEqual((len(kept), len(dropped)), (0, 3))

    def test_claims_not_a_list(self):
        self.assertEqual(verify_claims(None, tiny_diary(), SEEN), ([], []))


if __name__ == "__main__":
    unittest.main()
