import unittest

from agent.verify import MAX_CITATIONS, claim_dates, verify_claims
from tests.helpers import tiny_diary

SEEN = {"2026-01-01", "2026-01-03"}
SWOLLEN = ("2026-01-01", "Knee swollen and warm")
WALKED = ("2026-01-03", "Walked without the stick")


def claim(date, quote, statement="x"):
    """The old single-citation form, still accepted."""
    return {"statement": statement, "date": date, "quote": quote}


def multi(*pairs, statement="x"):
    return {"statement": statement, "citations": [{"date": d, "quote": q} for d, q in pairs]}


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


class MultiCitationTests(unittest.TestCase):
    """A claim may cite up to three entries; it is kept only if every citation passes."""

    def check(self, c, seen=SEEN):
        return verify_claims([c], tiny_diary(), seen)

    def test_old_form_is_canonicalised(self):
        kept, _ = self.check(claim(*SWOLLEN, statement="s"))
        self.assertEqual(kept, [{"statement": "s", "citations": [{"date": SWOLLEN[0], "quote": SWOLLEN[1]}]}])
        self.assertEqual(claim_dates(kept[0]), ["2026-01-01"])

    def test_two_good_citations_are_kept_in_order(self):
        kept, dropped = self.check(multi(SWOLLEN, WALKED))
        self.assertEqual(len(dropped), 0)
        self.assertEqual(claim_dates(kept[0]), ["2026-01-01", "2026-01-03"])

    def test_one_bad_citation_drops_the_whole_claim(self):
        # The second quote is invented. A claim that leans on two entries is not proven by one.
        kept, dropped = self.check(multi(SWOLLEN, ("2026-01-03", "Ran a marathon")))
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["reason"], "citation 2: quote not found in the cited entry")

    def test_one_unretrieved_citation_drops_the_whole_claim(self):
        _, dropped = self.check(multi(SWOLLEN, ("2026-01-02", "Did the exercises twice")))
        self.assertEqual(dropped[0]["reason"], "citation 2: cited an entry that was not retrieved in this run")

    def test_single_citation_reasons_are_not_numbered(self):
        _, dropped = self.check(multi(("2026-01-01", "Ran a marathon")))
        self.assertEqual(dropped[0]["reason"], "quote not found in the cited entry")

    def test_too_many_citations_is_dropped(self):
        pairs = [SWOLLEN] * (MAX_CITATIONS + 1)
        _, dropped = self.check(multi(*pairs))
        self.assertIn("too many citations", dropped[0]["reason"])

    def test_empty_citations_is_malformed(self):
        _, dropped = self.check({"statement": "s", "citations": []})
        self.assertEqual(dropped[0]["reason"], "malformed claim")

    def test_malformed_citation_entry(self):
        _, dropped = self.check({"statement": "s", "citations": [{"date": "2026-01-01"}]})
        self.assertEqual(dropped[0]["reason"], "malformed citation")

    def test_duplicate_citation_is_kept_once(self):
        kept, _ = self.check(multi(SWOLLEN, ("2026-01-01", "knee SWOLLEN and warm")))
        self.assertEqual(len(kept[0]["citations"]), 1)

    def test_extra_keys_survive_but_old_date_and_quote_do_not(self):
        kept, _ = self.check({**claim(*SWOLLEN), "note": "n"})
        self.assertEqual(kept[0]["note"], "n")
        self.assertNotIn("date", kept[0])
        self.assertNotIn("quote", kept[0])


if __name__ == "__main__":
    unittest.main()
