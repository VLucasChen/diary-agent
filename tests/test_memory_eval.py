import unittest
from pathlib import Path

from agent.llm import ScriptedLLM
from evals import memory_eval
from evals.run_evals import ROOT
from tests.helpers import reply, synthetic, tool_use

CASE = {"id": "t", "question": "Did the physio change the exercises?",
        "rejected": {"statement": "Resumed later.", "dates": ["2026-10-06"], "note": "no evidence of stopping"},
        "approved": {"statement": "Changed on 09-20.", "dates": ["2026-09-20"]},
        "watch_dates": ["2026-10-06"], "watch_pattern": r"\bresum\w*"}
Q20 = {"date": "2026-09-20", "quote": "Physio changed the exercises to include single leg raises"}
Q06 = {"date": "2026-10-06", "quote": "Did the full set of exercises and added a few more reps"}


class MemoryEvalTests(unittest.TestCase):
    def test_shipped_cases_match_the_diary(self):
        for name in ("memory_cases.json", "memory_cases_wrong.json"):
            self.assertEqual(memory_eval.validate(memory_eval.load_cases(ROOT / "evals" / name), synthetic()), [], name)

    def test_control_and_memory_arms_are_scored_on_watch_dates(self):
        # control cites the watched entry; the memory arm does not. Both arms search first.
        replies = []
        for statement, cites in (("Later resumed the exercises", [Q20, Q06]), ("Did the full set in October", [Q20, Q06])):
            claims = [{"statement": statement, "citations": [c]} for c in cites]
            replies += [reply(tool_use("a", "search_entries", query="physio exercises full set")),
                        reply(tool_use("b", "submit_answer", claims=claims))]
            if "Later" in statement:   # "later" with one citation is code-marked, so a repair turn follows: resubmit unchanged
                replies.append(reply(tool_use("c", "submit_answer", claims=[claims[0]])))
        llm = ScriptedLLM(replies)
        seen = []
        orig = llm.complete
        llm.complete = lambda system, messages, tools: (seen.append(messages[0]["content"]), orig(system, messages, tools))[1]
        out = memory_eval.run_case(CASE, synthetic(), llm, None, "bm25", runs=1, pause=0, log=lambda *_: None)
        rows = {r["arm"]: r for r in out["rows"]}
        # Both arms cite 10-06 again; only the control repeats the rejected inference.
        self.assertEqual((rows["control"]["recurred_date"], rows["memory"]["recurred_date"]), (True, True))
        self.assertEqual((rows["control"]["recurred_wording"], rows["memory"]["recurred_wording"]), (True, False))
        self.assertNotIn("not evidence", seen[0])       # control prompt has no notes
        self.assertIn("REJECTED \"Resumed later.\"", seen[3])   # memory prompt carries the recalled rejection (seen[2] is the control arm's repair turn)
        s = memory_eval.summarise([out])["t"]
        self.assertEqual((s["control"]["recurred_wording"], s["memory"]["recurred_wording"]), (1, 0))
        self.assertEqual((s["control"]["recurred_date"], s["memory"]["recurred_date"]), (1, 1))

    def test_rescore_recomputes_from_stored_claims(self):
        results = [{"case": "t", "notes": [], "rows": [
            {"arm": "control", "run": 1, "cited": ["2026-10-06"], "claims": [{"statement": "They resumed", "dates": ["2026-10-06"]}], "recurred": True, "tokens": 1, "kept": 1},
            {"arm": "memory", "run": 1, "cited": ["2026-10-06"], "claims": [{"statement": "Did the full set", "dates": ["2026-10-06"]}], "recurred": True, "tokens": 1, "kept": 1}]}]
        out = memory_eval.rescore(results, [CASE])[0]["rows"]
        self.assertEqual([r["recurred_wording"] for r in out], [True, False])
        self.assertNotIn("recurred", out[0])
