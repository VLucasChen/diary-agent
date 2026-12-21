import json
import tempfile
import unittest
from pathlib import Path

from agent.memory import MAX_NOTES, MemoryStore

REPORT = {
    "question": "Did the physio change the exercises?", "reviewed_by": "Dr Lee", "reviewed_at": "2026-12-10T13:10:35+00:00",
    "approved_claims": [{"statement": "Single leg raises were added on 2026-09-20.",
                         "citations": [{"date": "2026-09-20", "quote": "q"}], "review_note": ""}],
    "rejected_claims": [{"statement": "The patient resumed the exercises.",
                         "citations": [{"date": "2026-10-06", "quote": "q"}], "review_note": "nothing says they stopped"}],
}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "memory.json"

    def test_record_persists_and_reloads(self):
        MemoryStore(self.path).record(REPORT, "p1")
        again = MemoryStore(self.path)
        self.assertEqual(len(again.records), 1)
        self.assertEqual(again.records[0]["rejected"][0]["dates"], ["2026-10-06"])
        self.assertNotIn("quote", json.dumps(again.records))   # decisions are kept, not diary text

    def test_recall_matches_on_question_words_and_puts_rejections_first(self):
        m = MemoryStore(self.path); m.record(REPORT, "p1")
        notes = m.recall("Did the exercises change at the physio?", "p1")
        self.assertEqual(len(notes), 2)
        self.assertIn("REJECTED \"The patient resumed the exercises.\" (nothing says they stopped)", notes[0])
        self.assertIn("1 claim(s) approved, citing 2026-09-20", notes[1])

    def test_a_typical_rejection_keeps_its_reason(self):
        m = MemoryStore(self.path); m.record(REPORT, "p1")
        note = m.recall(REPORT["question"], "p1")[0]
        self.assertTrue(note.endswith("(nothing says they stopped)"), note)

    def test_unrelated_question_or_other_patient_recalls_nothing(self):
        m = MemoryStore(self.path); m.record(REPORT, "p1")
        self.assertEqual(m.recall("How much does the patient weigh?", "p1"), [])
        self.assertEqual(m.recall("Did the physio change the exercises?", "p2"), [])

    def test_most_overlapping_review_first_and_capped(self):
        m = MemoryStore(self.path)
        for i in range(6):
            m.record({**REPORT, "question": f"Question number {i} about exercises", "rejected_claims": [],
                      "reviewed_at": f"2026-12-0{i+1}T00:00:00+00:00"}, "p1")
        m.record({**REPORT, "question": "Did the physio change the exercises?", "rejected_claims": []}, "p1")
        notes = m.recall("Did the physio change the exercises?", "p1")
        self.assertLessEqual(len(notes), MAX_NOTES)
        self.assertIn("Did the physio change the exercises?", notes[0])

    def test_missing_file_is_an_empty_store(self):
        self.assertEqual(MemoryStore(self.path).recall("anything", "p1"), [])


class GenericWordsTests(unittest.TestCase):
    def test_sharing_only_patient_does_not_recall_a_review(self):
        import tempfile
        from pathlib import Path
        from agent.memory import MemoryStore
        with tempfile.TemporaryDirectory() as d:
            store = MemoryStore(Path(d) / "m.json")
            store.record({"question": "Did the physiotherapy exercises change?", "reviewed_by": "Dr Lee",
                          "reviewed_at": "2026-12-10T13:10:35+00:00", "approved_claims": [],
                          "rejected_claims": [{"statement": "s", "citations": [{"date": "2026-10-06", "quote": "q"}],
                                               "review_note": "n"}]}, "p")
            self.assertEqual(store.recall("How much does the patient weigh?", "p"), [])
            self.assertEqual(len(store.recall("Did the patient skip the exercises?", "p")), 1)

