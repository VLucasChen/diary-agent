import unittest

from agent.verify import MAX_CITATIONS, claim_dates, dates_named, relation_mark, verify_claims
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


class NamedDateTests(unittest.TestCase):
    """A statement that names a diary date must cite it."""

    def check(self, statement, *pairs, exempt=()):
        c = multi(*pairs, statement=statement)
        return verify_claims([c], tiny_diary(), SEEN, exempt_dates=set(exempt))

    def test_dates_named_resolves_iso_and_spelled_forms(self):
        d = tiny_diary()
        self.assertEqual(dates_named("on 2026-01-03 and 2026-01-01", d), {"2026-01-03", "2026-01-01"})
        self.assertEqual(dates_named("by 3 January the patient walked; on Jan 1st it was swollen", d),
                         {"2026-01-03", "2026-01-01"})
        self.assertEqual(dates_named("January 2, 2026 was easier", d), {"2026-01-02"})
        self.assertEqual(dates_named("an appointment on 2026-03-15", d), set())  # not a diary date: ignored

    def test_naming_an_uncited_date_drops_the_claim(self):
        kept, dropped = self.check("Swollen on 2026-01-01; walking by 2026-01-03", SWOLLEN)
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["reason"], "names 2026-01-03 but does not cite it")

    def test_naming_a_cited_date_is_fine(self):
        kept, _ = self.check("Swollen on 2026-01-01; walking by 3 January", SWOLLEN, WALKED)
        self.assertEqual(len(kept), 1)

    def test_dates_from_the_question_are_exempt(self):
        kept, _ = self.check("Between 2026-01-01 and 2026-01-03 pain fell; by 2026-01-03 walking", WALKED,
                             exempt=("2026-01-01", "2026-01-03"))
        self.assertEqual(len(kept), 1)


class RelationMarkTests(unittest.TestCase):
    """A single-citation claim that relates to another entry is marked, not dropped."""

    def test_relation_word_with_one_citation_is_marked(self):
        kept, dropped = verify_claims([multi(WALKED, statement="After the swelling, walked without the stick")],
                                      tiny_diary(), SEEN)
        self.assertEqual(dropped, [])
        self.assertEqual(kept[0]["code_check"]["kind"], "relation")
        self.assertIn('"after"', kept[0]["code_check"]["reason"])

    def test_word_the_entry_itself_uses_does_not_mark(self):
        from agent.corpus import Diary, Entry
        d = Diary("t", (Entry("2026-02-01", 3, 7, "Walked to the shop again, easier than last week."),))
        kept, _ = verify_claims([{"statement": "Walked to the shop again",
                                  "citations": [{"date": "2026-02-01", "quote": "Walked to the shop again"}]}],
                                d, {"2026-02-01"})
        self.assertNotIn("code_check", kept[0])

    def test_two_citations_are_not_marked(self):
        kept, _ = verify_claims([multi(SWOLLEN, WALKED, statement="After the swelling, walked without the stick")],
                                tiny_diary(), SEEN)
        self.assertNotIn("code_check", kept[0])

    def test_negated_or_search_related_words_do_not_mark(self):
        for s in ("Walked without the stick. No earlier entry mentions walking.",
                  "Walked without the stick; searches found no earlier mention.",
                  "Walked without the stick. Repeated searches found nothing else.",
                  "Not before this did the patient walk without the stick"):
            self.assertIsNone(relation_mark(multi(WALKED, statement=s), tiny_diary()), s)
        for s in ("Before the swelling settled, walked without the stick",
                  "A few days later walked without the stick",
                  "After the change, walked without the stick"):
            self.assertIsNotNone(relation_mark(multi(WALKED, statement=s), tiny_diary()), s)

    def test_no_relation_word_no_mark(self):
        self.assertIsNone(relation_mark(multi(WALKED, statement="Walked without the stick, tired but pleased"),
                                        tiny_diary()))


if __name__ == "__main__":
    unittest.main()
