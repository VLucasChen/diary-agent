import unittest

from agent.agent import Result
from evals.run_evals import ROOT, load_questions, score, validate
from tests.helpers import synthetic


def cites(*dates):
    return {"statement": "s", "citations": [{"date": d, "quote": "q"} for d in dates]}


class EvalHarnessTests(unittest.TestCase):
    def test_shipped_questions_match_the_shipped_diary(self):
        qs = load_questions(ROOT / "evals" / "questions.json")
        self.assertEqual(validate(qs, synthetic()), [])

    def test_validate_catches_a_gold_date_that_does_not_exist(self):
        bad = [{"id": "x", "question": "?", "gold_dates": ["1999-01-01"]}]
        self.assertTrue(validate(bad, synthetic()))

    def test_score_precision_and_recall(self):
        q = {"id": "x", "gold_dates": ["2026-09-09", "2026-09-17"]}
        r = Result(claims=[cites("2026-09-09")], dropped=[{"date": "2026-09-17"}], finished=True)
        row = score(q, r, 1.0)
        self.assertEqual((row["precision"], row["recall"]), (0.5, 0.5))

    def test_trap_dates_cited_are_counted(self):
        q = {"id": "x", "gold_dates": ["2026-09-04"], "trap_dates": ["2026-09-14"]}
        r = Result(claims=[cites("2026-09-04"), cites("2026-09-14")], finished=True)
        row = score(q, r, 1.0)
        self.assertEqual(row["cited"], ["2026-09-04", "2026-09-14"])
        self.assertEqual(row["trap_cited"], ["2026-09-14"])
        self.assertNotIn("trap_cited", score({"id": "y", "gold_dates": []}, r, 1.0))

    def test_abstention_requires_finishing_with_no_claims(self):
        q = {"id": "x", "gold_dates": [], "expect_abstain": True}
        self.assertTrue(score(q, Result(finished=True), 0)["abstained"])
        self.assertFalse(score(q, Result(finished=False), 0)["abstained"])
        self.assertFalse(score(q, Result(claims=[cites("d")], finished=True), 0)["abstained"])

    def test_a_claim_citing_two_dates_counts_both(self):
        q = {"id": "x", "gold_dates": ["2026-09-04", "2026-09-22"], "trap_dates": ["2026-09-14"]}
        r = Result(claims=[cites("2026-09-04", "2026-09-14")], finished=True)
        row = score(q, r, 1.0)
        self.assertEqual(row["recall"], 0.5)
        self.assertEqual(row["trap_cited"], ["2026-09-14"])


if __name__ == "__main__":
    unittest.main()
