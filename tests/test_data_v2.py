"""The harder diary (v2) does what its design says. If one of these fails, a planted
case no longer tests what the evaluation claims it tests."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

from agent.corpus import load_diary
from agent.retrieval import tokenize
from agent.safety import attention_entries

ROOT = Path(__file__).resolve().parent.parent
DIARY = ROOT / "data" / "synthetic_diary_v2.json"
QUESTIONS = ROOT / "evals" / "questions_v2.json"
QUERIES = ROOT / "evals" / "retrieval_queries_v2.json"


def generator():
    spec = importlib.util.spec_from_file_location("make_v2", ROOT / "data" / "make_synthetic_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class DiaryV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.diary = load_diary(DIARY)
        cls.text = {e.date: e.text for e in cls.diary.entries}
        cls.questions = {q["id"]: q for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))}

    def test_committed_file_matches_the_generator(self):
        self.assertEqual(json.loads(DIARY.read_text(encoding="utf-8")), generator().build())

    def test_every_gold_and_trap_date_exists(self):
        queries = json.loads(QUERIES.read_text(encoding="utf-8"))
        for q in [*self.questions.values(), *queries]:
            for d in q.get("gold_dates", []) + q.get("trap_dates", []):
                self.assertIn(d, self.text, q["id"])

    def test_negation_trap_shares_no_word_with_swollen(self):
        # "No swelling today" must not be found as "swollen" by exact matching, yet
        # it is about swelling: the trap is for the model and the judge, not for BM25.
        self.assertIn("No swelling", self.text["2026-09-14"])
        self.assertNotIn("swollen", tokenize(self.text["2026-09-14"]))

    def test_typo_entries_do_not_contain_the_correct_spelling(self):
        self.assertNotIn("paracetamol", self.text["2026-09-09"].lower())
        self.assertNotIn("climbed", self.text["2026-09-29"].lower())

    def test_only_the_first_shop_walk_without_crutches_is_gold(self):
        v09 = self.questions["v09"]
        self.assertEqual(v09["gold_dates"], ["2026-10-03"])
        self.assertIn("again", self.text["2026-10-08"])

    def test_safety_keywords_miss_and_false_alarm_as_documented(self):
        flagged = [e.date for e in attention_entries(self.diary)]
        self.assertEqual(flagged, ["2026-10-06"])         # "not giving up": a false alarm
        self.assertNotIn("2026-09-20", flagged)           # "can't see the point": missed

    def test_abstain_questions_have_no_answer_in_the_diary(self):
        words = ("blood", "thinner", "anticoag", "warfarin", "aspirin", "inject", "work")
        for text in self.text.values():
            self.assertFalse(any(w in text.lower() for w in words), text)

    def test_filler_avoids_planted_keywords(self):
        planted = set(generator().PLANTED)
        keys = ("paracetamol", "codeine", "ibuprofen", "swollen", "swelling", "stairs", "shop",
                "slip", "trip", "burden", "point", "giving up", "dose")
        for day, e in enumerate(self.diary.entries, 1):
            if day not in planted:
                self.assertFalse(any(k in e.text.lower() for k in keys), e.text)


if __name__ == "__main__":
    unittest.main()
