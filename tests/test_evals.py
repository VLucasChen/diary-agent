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

    def test_shipped_conversations_match_the_shipped_diary(self):
        from evals.run_conversations import load_conversations, validate_conversations
        for name in ("conversations.json", "conversations_long.json", "conversations_longer.json"):
            convs = load_conversations(ROOT / "evals" / name)
            self.assertEqual(validate_conversations(convs, synthetic()), [], name)
            self.assertTrue(all(len(c["turns"]) >= 2 for c in convs))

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

    def test_a_trap_cited_beside_a_gold_date_is_not_a_trap_only_claim(self):
        q = {"id": "x", "gold_dates": ["2026-10-03"], "trap_dates": ["2026-09-24", "2026-10-08"]}
        contrast = {**cites("2026-09-24", "2026-10-03"), "statement": "first without crutches; before, one crutch"}
        rests_on_trap = {**cites("2026-10-08"), "statement": "walked without crutches"}
        row = score(q, Result(claims=[contrast, rests_on_trap], finished=True), 1.0)
        self.assertEqual(row["trap_cited"], ["2026-09-24", "2026-10-08"])      # the loose count
        self.assertEqual(row["trap_only_claims"], ["walked without crutches"])  # the strict one

    def test_code_marks_are_counted_apart_from_judge_flags(self):
        marked = {**cites("2026-09-09"), "code_check": {"kind": "relation", "reason": "says \"later\""}}
        judged = {**cites("2026-09-17"), "judge": {"verdict": "not_supported", "reason": "r"}}
        row = score({"id": "x", "gold_dates": ["2026-09-09"]}, Result(claims=[marked, judged], finished=True), 1.0)
        self.assertEqual([f["statement"] for f in row["code_flagged"]], ["s"])
        self.assertEqual(len(row["flagged"]), 1)          # the judge flag only
        self.assertEqual(row["flagged"][0]["dates"], ["2026-09-17"])

    def test_rows_keep_every_claim_for_auditing(self):
        kept = {**cites("2026-09-09"), "judge": {"verdict": "supported", "reason": "r"}}
        r = Result(claims=[kept], dropped=[{"statement": "made up", "reason": "quote not found in the cited entry"}],
                   finished=True)
        row = score({"id": "x", "gold_dates": ["2026-09-09"]}, r, 1.0)
        self.assertEqual(row["kept"], [{"statement": "s", "citations": kept["citations"], "judge": kept["judge"]}])
        self.assertEqual(row["dropped"], [{"statement": "made up", "reason": "quote not found in the cited entry"}])


if __name__ == "__main__":
    unittest.main()
