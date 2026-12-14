import unittest

from agent.agent import run_agent
from agent.corpus import Entry
from agent.judge import (CONSISTENT, CONTRADICTED, ERROR, NOT_SUPPORTED, SUPPORTED, check_history,
                         check_lines, comparison_kind, judge_claim)
from agent.llm import ScriptedLLM
from evals import judge_eval
from tests.helpers import reply, synthetic, tiny_diary, tool_use


def verdict(v, reason="r"):
    return reply(tool_use("v", "record_verdict", verdict=v, reason=reason))


ENTRY = Entry("2026-09-01", 7, 1, "ENTRY TEXT")


class JudgeClaimTests(unittest.TestCase):
    def test_verdict_is_read_from_the_tool_call(self):
        out = judge_claim(ScriptedLLM([verdict(NOT_SUPPORTED, "heavy is not weight")]),
                          "gained weight", [(ENTRY, "Leg felt heavy")])
        self.assertEqual((out["verdict"], out["reason"]), (NOT_SUPPORTED, "heavy is not weight"))
        self.assertEqual((out["input_tokens"], out["output_tokens"]), (10, 5))

    def test_judge_sees_entry_quote_and_statement(self):
        llm = ScriptedLLM([verdict(SUPPORTED)])
        seen = {}
        orig = llm.complete
        llm.complete = lambda system, messages, tools: (seen.update(m=messages), orig(system, messages, tools))[1]
        judge_claim(llm, "STATEMENT", [(ENTRY, "QUOTE")])
        prompt = seen["m"][0]["content"]
        for part in ("STATEMENT", "QUOTE", "ENTRY TEXT"):
            self.assertIn(part, prompt)
        # The agent sees the scores, so claims may use them; the judge must see them too.
        self.assertIn("pain 7/10", prompt)
        self.assertIn("mobility 1/10", prompt)

    def test_no_tool_call_is_an_error_not_a_pass(self):
        llm = ScriptedLLM([{"content": [{"type": "text", "text": "looks fine"}], "usage": {}}])
        self.assertEqual(judge_claim(llm, "s", [(ENTRY, "q")])["verdict"], ERROR)

    def test_made_up_verdict_is_an_error(self):
        self.assertEqual(judge_claim(ScriptedLLM([verdict("probably")]), "s", [(ENTRY, "q")])["verdict"], ERROR)

    def test_judge_sees_every_cited_entry_numbered(self):
        llm = ScriptedLLM([verdict(SUPPORTED)])
        seen = {}
        orig = llm.complete
        llm.complete = lambda system, messages, tools: (seen.update(m=messages), orig(system, messages, tools))[1]
        second = Entry("2026-09-05", 3, 8, "SECOND TEXT")
        judge_claim(llm, "it got better", [(ENTRY, "QUOTE ONE"), (second, "QUOTE TWO")])
        prompt = seen["m"][0]["content"]
        for part in ("Diary entry 1 2026-09-01", "Diary entry 2 2026-09-05", "ENTRY TEXT", "SECOND TEXT",
                     "Quote 1:", "QUOTE ONE", "Quote 2:", "QUOTE TWO", "mobility 8/10"):
            self.assertIn(part, prompt)
        self.assertLess(prompt.index("ENTRY TEXT"), prompt.index("SECOND TEXT"))  # claim order kept


class AgentWithJudgeTests(unittest.TestCase):
    def script(self, *verdicts):
        return ScriptedLLM([
            reply(tool_use("a", "search_entries", query="walked stick")),
            reply(tool_use("b", "submit_answer", claims=[
                {"statement": "Walked without the stick", "date": "2026-01-03",
                 "quote": "Walked without the stick"},
                {"statement": "Ran a marathon", "date": "2026-01-03",
                 "quote": "tired but pleased"}])),
            *verdicts,
        ])

    def run_with(self, judge_llm, statement, date, quote):
        agent_llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="walked stick exercises")),
            reply(tool_use("b", "submit_answer", claims=[
                {"statement": statement, "date": date, "quote": quote}]))])
        return run_agent("q", tiny_diary(), agent_llm, judge=judge_llm)

    def test_judge_flags_but_does_not_remove(self):
        r = run_agent("q", tiny_diary(), self.script(verdict(SUPPORTED), verdict(NOT_SUPPORTED, "no")),
                      judge=None)
        self.assertEqual(len(r.claims), 2)
        self.assertNotIn("judge", r.claims[0])  # no judge, no verdicts

        llm = self.script(verdict(SUPPORTED), verdict(NOT_SUPPORTED, "no marathon"))
        r = run_agent("q", tiny_diary(), llm, judge=llm)
        self.assertEqual(len(r.claims), 2)
        self.assertEqual([c["statement"] for c in r.flagged], ["Ran a marathon"])
        self.assertEqual(r.flagged[0]["judge"]["reason"], "no marathon")
        self.assertEqual(r.judge_input_tokens, 20)

    def test_claims_dropped_by_code_are_never_sent_to_the_judge(self):
        llm = ScriptedLLM([reply(tool_use("b", "submit_answer", claims=[
            {"statement": "s", "date": "2026-01-03", "quote": "Walked without the stick"}]))])
        r = run_agent("q", tiny_diary(), llm, judge=llm)  # would raise if the judge were called
        self.assertEqual((len(r.claims), len(r.dropped)), (0, 1))


def history(v, reason="r"):
    return reply(tool_use("h", "record_history_verdict", verdict=v, reason=reason))


def capture(llm):
    """Record the prompt of every call the judge makes."""
    prompts, orig = [], llm.complete
    def complete(system, messages, tools):
        prompts.append(messages[0]["content"])
        return orig(system, messages, tools)
    llm.complete = complete
    return prompts


class HistoryCheckTests(unittest.TestCase):
    def test_comparison_words_are_detected(self):
        self.assertEqual(comparison_kind("The earliest entry about walking"), "earlier")
        self.assertEqual(comparison_kind("Walked for the FIRST time"), "earlier")
        self.assertEqual(comparison_kind("This was the only time she skipped"), "only")
        self.assertIsNone(comparison_kind("Walked to the park"))

    def test_positional_first_does_not_trigger_the_history_check(self):
        # "first" as a place in the diary, not as a first occurrence of an event.
        for s in ("pain fell between the first and last entries", "pain fell from first to last entry",
                  "the first entry of the period records poor sleep",
                  "on the first day of the period the patient rested"):
            self.assertIsNone(comparison_kind(s), s)
        for s in ("managed the stairs for the first time", "the first recorded walk without crutches",
                  "the earliest mention of swelling", "never before had the patient driven"):
            self.assertEqual(comparison_kind(s), "earlier", s)

    def test_first_claim_is_checked_against_earlier_entries_only(self):
        llm = ScriptedLLM([verdict(SUPPORTED), history(CONTRADICTED, "2026-01-01 says so")])
        prompts = capture(llm)
        out = AgentWithJudgeTests().run_with(llm, "First walked without the stick", "2026-01-02",
                                             "Did the exercises twice")
        later = prompts[1]
        self.assertIn("2026-01-01", later)
        self.assertNotIn("2026-01-03", later)  # later entries cannot make it not-the-first
        self.assertEqual(out.claims[0]["judge"]["history"]["verdict"], CONTRADICTED)
        self.assertEqual(len(out.flagged), 1)
        self.assertEqual(out.judge_input_tokens, 20)  # both judge calls are counted

    def test_only_claim_is_checked_against_all_other_entries(self):
        llm = ScriptedLLM([verdict(SUPPORTED), history(CONSISTENT)])
        prompts = capture(llm)
        out = AgentWithJudgeTests().run_with(llm, "The only time exercises were done twice",
                                             "2026-01-02", "Did the exercises twice")
        self.assertIn("2026-01-01", prompts[1])
        self.assertIn("2026-01-03", prompts[1])
        self.assertEqual(out.flagged, [])

    def test_first_claim_with_two_citations_excludes_both_and_bounds_at_the_latest(self):
        # A "first" claim citing 01-01 and 01-03: the history check sees entries before
        # 01-03 that are not cited, i.e. only 01-02. Neither cited entry may count against it.
        sent = {}
        judge = ScriptedLLM([verdict(SUPPORTED), reply(tool_use("h", "record_history_verdict",
                                                                 verdict=CONSISTENT, reason="r"))])
        orig = judge.complete
        judge.complete = lambda system, messages, tools: (sent.setdefault("m", []).append(messages), orig(system, messages, tools))[1]
        from agent.judge import judge_claims
        judge_claims(judge, [{"statement": "First walk after the swelling",
                              "citations": [{"date": "2026-01-01", "quote": "Knee swollen"},
                                            {"date": "2026-01-03", "quote": "Walked without the stick"}]}],
                     tiny_diary())
        # The support judge (first call) must see both cited entries, not just the first.
        judge_prompt = sent["m"][0][0]["content"]
        for part in ("Diary entry 1 2026-01-01", "Diary entry 2 2026-01-03", "Knee swollen and warm",
                     "Walked without the stick, tired"):
            self.assertIn(part, judge_prompt)
        history_prompt = sent["m"][1][0]["content"]
        others = history_prompt.split("Other entries:")[1].split("Statement:")[0]
        self.assertIn("2026-01-02", others)
        self.assertNotIn("2026-01-01", others)
        self.assertNotIn("2026-01-03", others)
        cited = history_prompt.split("Cited entries:")[1].split("Other entries:")[0]
        self.assertIn("2026-01-01", cited)
        self.assertIn("2026-01-03", cited)

    def test_only_claim_with_two_citations_compares_against_the_uncited_entries(self):
        # "only" has no date bound, so this is where forgetting to exclude the second cited
        # entry would show: 01-03 must not be listed among the "other" entries.
        sent = {}
        judge = ScriptedLLM([verdict(SUPPORTED), reply(tool_use("h", "record_history_verdict",
                                                                 verdict=CONSISTENT, reason="r"))])
        orig = judge.complete
        judge.complete = lambda system, messages, tools: (sent.setdefault("m", []).append(messages), orig(system, messages, tools))[1]
        from agent.judge import judge_claims
        judge_claims(judge, [{"statement": "The only time it was swollen was before the walk",
                              "citations": [{"date": "2026-01-01", "quote": "Knee swollen"},
                                            {"date": "2026-01-03", "quote": "Walked without the stick"}]}],
                     tiny_diary())
        others = sent["m"][1][0]["content"].split("Other entries:")[1].split("Statement:")[0]
        self.assertIn("2026-01-02", others)
        self.assertNotIn("2026-01-01", others)
        self.assertNotIn("2026-01-03", others)

    def test_first_entry_needs_no_call(self):
        out = check_history(ScriptedLLM([]), "first", ENTRY, [])  # would raise if called
        self.assertEqual(out["verdict"], CONSISTENT)

    def test_claim_without_comparison_gets_no_history_check(self):
        llm = ScriptedLLM([verdict(SUPPORTED)])  # a second call would raise
        out = AgentWithJudgeTests().run_with(llm, "Did the exercises", "2026-01-02",
                                             "Did the exercises twice")
        self.assertNotIn("history", out.claims[0]["judge"])

    def test_history_error_is_shown_but_not_a_flag(self):
        llm = ScriptedLLM([verdict(SUPPORTED), {"content": [], "usage": {}}])
        out = AgentWithJudgeTests().run_with(llm, "First did the exercises twice", "2026-01-02",
                                             "Did the exercises twice")
        self.assertEqual(out.claims[0]["judge"]["history"]["verdict"], ERROR)
        self.assertEqual(out.flagged, [])
        self.assertTrue(any("other entries: error" in l for l in check_lines(out.claims[0])))


class JudgeCaseFileTests(unittest.TestCase):
    def test_every_case_passes_the_string_verifier(self):
        import json
        cases = json.loads((judge_eval.ROOT / "evals" / "judge_cases.json").read_text())
        self.assertEqual(judge_eval.validate(cases, synthetic()), [])
        self.assertEqual(sum(c["label"] == NOT_SUPPORTED for c in cases), len(cases) // 2)

    def test_summary_counts_catches_and_false_alarms(self):
        rows = [{"label": NOT_SUPPORTED, "verdict": NOT_SUPPORTED, "tokens": 1},
                {"label": NOT_SUPPORTED, "verdict": SUPPORTED, "tokens": 1},
                {"label": SUPPORTED, "verdict": NOT_SUPPORTED, "tokens": 1},
                {"label": SUPPORTED, "verdict": ERROR, "tokens": 1}]
        s = judge_eval.summarise(rows)
        self.assertEqual((s["caught"], s["false_alarms"], s["errors"]), ("1/2", "1/2", 1))


if __name__ == "__main__":
    unittest.main()
