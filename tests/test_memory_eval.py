import unittest
from pathlib import Path

from agent.llm import ScriptedLLM
from evals import memory_eval
from evals.run_evals import ROOT
from tests.helpers import reply, synthetic, tool_use

CASE = {"id": "t", "question": "Did the physio change the exercises?",
        "rejected": {"statement": "Resumed later.", "dates": ["2026-10-06"], "note": "no evidence of stopping"},
        "approved": {"statement": "Changed on 09-20.", "dates": ["2026-09-20"]},
        "watch_dates": ["2026-10-06"]}
Q20 = {"date": "2026-09-20", "quote": "Physio changed the exercises to include single leg raises"}
Q06 = {"date": "2026-10-06", "quote": "Did the full set of exercises and added a few more reps"}


class MemoryEvalTests(unittest.TestCase):
    def test_shipped_cases_match_the_diary(self):
        self.assertEqual(memory_eval.validate(memory_eval.load_cases(ROOT / "evals" / "memory_cases.json"), synthetic()), [])

    def test_control_and_memory_arms_are_scored_on_watch_dates(self):
        # control cites the watched entry; the memory arm does not. Both arms search first.
        replies = []
        for cites in ([Q20, Q06], [Q20]):
            replies += [reply(tool_use("a", "search_entries", query="physio exercises full set")),
                        reply(tool_use("b", "submit_answer", claims=[{"statement": "s", "citations": [c]} for c in cites]))]
        llm = ScriptedLLM(replies)
        seen = []
        orig = llm.complete
        llm.complete = lambda system, messages, tools: (seen.append(messages[0]["content"]), orig(system, messages, tools))[1]
        out = memory_eval.run_case(CASE, synthetic(), llm, None, "bm25", runs=1, pause=0, log=lambda *_: None)
        rows = {r["arm"]: r for r in out["rows"]}
        self.assertTrue(rows["control"]["recurred"])
        self.assertFalse(rows["memory"]["recurred"])
        self.assertNotIn("not evidence", seen[0])       # control prompt has no notes
        self.assertIn("REJECTED \"Resumed later.\"", seen[2])   # memory prompt carries the recalled rejection
        s = memory_eval.summarise([out])["t"]
        self.assertEqual((s["control"]["recurred"], s["memory"]["recurred"]), (1, 0))
