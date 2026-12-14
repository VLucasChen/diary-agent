import unittest

from agent.agent import run_agent
from agent.judge import check_lines
from agent.llm import ScriptedLLM
from agent.safety import attention_entries
from tests.helpers import reply, synthetic, tiny_diary, tool_use


class AgentLoopTests(unittest.TestCase):
    def test_search_then_submit_keeps_good_claim_and_drops_fabricated_one(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", claims=[
                {"statement": "Swelling after a walk", "date": "2026-01-01",
                 "quote": "Knee swollen and warm"},
                {"statement": "Needed a scan", "date": "2026-01-01",
                 "quote": "The doctor ordered a scan"},
            ])),
        ])
        r = run_agent("when was it swollen?", tiny_diary(), llm)
        self.assertTrue(r.finished)
        self.assertEqual([c["citations"] for c in r.claims],
                         [[{"date": "2026-01-01", "quote": "Knee swollen and warm"}]])
        self.assertNotIn("date", r.claims[0])   # old form is canonicalised, not kept alongside
        self.assertEqual(len(r.dropped), 1)
        self.assertEqual((r.steps, r.tool_calls), (2, 1))
        self.assertEqual((r.input_tokens, r.output_tokens), (20, 10))

    def test_claim_citing_two_entries_is_kept_whole_or_dropped_whole(self):
        def run(second_quote):
            llm = ScriptedLLM([
                # Both entries must be retrieved, or the claim fails for that reason instead.
                reply(tool_use("a", "search_entries", query="swollen"),
                      tool_use("a2", "search_entries", query="walked stick")),
                reply(tool_use("b", "submit_answer", claims=[{
                    "statement": "Swollen at first, walking by the end",
                    "citations": [{"date": "2026-01-01", "quote": "Knee swollen and warm"},
                                  {"date": "2026-01-03", "quote": second_quote}]}])),
            ])
            return run_agent("how did it go?", tiny_diary(), llm)
        good = run("Walked without the stick")
        self.assertEqual([c["date"] for c in good.claims[0]["citations"]], ["2026-01-01", "2026-01-03"])
        bad = run("Ran a marathon")
        self.assertEqual(bad.claims, [])
        self.assertEqual(bad.dropped[0]["reason"], "citation 2: quote not found in the cited entry")

    def test_code_mark_counts_as_a_flag_and_question_dates_are_exempt(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen"), tool_use("a2", "search_entries", query="walked stick")),
            reply(tool_use("b", "submit_answer", claims=[
                {"statement": "Later the patient walked without the stick",            # relation word, one citation
                 "citations": [{"date": "2026-01-03", "quote": "Walked without the stick"}]},
                {"statement": "Between 2026-01-01 and 2026-01-03 it was swollen first",  # dates from the question
                 "citations": [{"date": "2026-01-01", "quote": "Knee swollen and warm"}]},
            ])),
        ])
        r = run_agent("How did it go between 2026-01-01 and 2026-01-03?", tiny_diary(), llm)
        self.assertEqual(len(r.claims), 2)
        self.assertEqual(len(r.dropped), 0)
        self.assertEqual([c["statement"][:5] for c in r.flagged], ["Later"])
        self.assertIn("CHECK: code:", check_lines(r.claims[0])[0])

    def test_quote_from_entry_never_retrieved_is_dropped(self):
        llm = ScriptedLLM([reply(tool_use("a", "submit_answer", claims=[
            {"statement": "s", "date": "2026-01-03", "quote": "Walked without the stick"}]))])
        r = run_agent("q", tiny_diary(), llm)
        self.assertEqual((len(r.claims), len(r.dropped)), (0, 1))

    def test_search_in_same_turn_after_submit_does_not_count_as_a_source(self):
        llm = ScriptedLLM([reply(
            tool_use("a", "submit_answer", claims=[
                {"statement": "s", "date": "2026-01-01", "quote": "Knee swollen and warm"}]),
            tool_use("b", "search_entries", query="swollen"),
        )])
        r = run_agent("q", tiny_diary(), llm)
        self.assertEqual((len(r.claims), len(r.dropped)), (0, 1))

    def test_abstaining_is_a_valid_answer(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="medication")),
            reply(tool_use("b", "submit_answer", claims=[], note="not in the diary")),
        ])
        r = run_agent("what medication?", tiny_diary(), llm)
        self.assertTrue(r.finished)
        self.assertEqual((r.claims, r.note), ([], "not in the diary"))

    def test_pain_trend_output_is_kept_as_metric(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "pain_trend", start_date="2026-01-01", end_date="2026-01-03")),
            reply(tool_use("b", "submit_answer", claims=[])),
        ])
        r = run_agent("trend?", tiny_diary(), llm)
        self.assertEqual(r.metrics[0]["first_pain"], 8)

    def test_compare_periods_output_is_kept_for_display(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "compare_periods", first_start="2026-01-01", first_end="2026-01-01",
                           second_start="2026-01-02", second_end="2026-01-03")),
            reply(tool_use("b", "submit_answer", claims=[])),
        ])
        r = run_agent("did pain improve?", tiny_diary(), llm)
        self.assertEqual(len(r.comparisons), 1)
        self.assertEqual(r.comparisons[0]["pain_diff"], -3.0)
        self.assertEqual(r.metrics, [])

    def test_failed_compare_periods_is_not_displayed(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "compare_periods", first_start="2026-01-01", first_end="2026-01-01",
                           second_start="2026-05-01", second_end="2026-05-02")),
            reply(tool_use("b", "submit_answer", claims=[])),
        ])
        r = run_agent("did pain improve?", tiny_diary(), llm)
        self.assertEqual(r.comparisons, [])
        self.assertIn("second period", r.trace[0]["calls"][0]["outcome"])

    def test_step_limit_stops_a_model_that_never_submits(self):
        llm = ScriptedLLM([reply(tool_use(str(i), "search_entries", query="knee")) for i in range(10)])
        r = run_agent("q", tiny_diary(), llm, max_steps=3)
        self.assertFalse(r.finished)
        self.assertEqual(r.steps, 3)

    def test_model_replying_with_plain_text_ends_the_run_unfinished(self):
        llm = ScriptedLLM([reply({"type": "text", "text": "I think it was fine."})])
        r = run_agent("q", tiny_diary(), llm)
        self.assertFalse(r.finished)
        self.assertEqual(r.claims, [])


class SafetyTests(unittest.TestCase):
    def test_planted_entry_is_flagged_by_code(self):
        flagged = [e.date for e in attention_entries(synthetic())]
        self.assertEqual(flagged, ["2026-09-25"])

    def test_attention_is_reported_even_if_the_model_never_looks_at_it(self):
        llm = ScriptedLLM([reply(tool_use("a", "submit_answer", claims=[]))])
        r = run_agent("how is the knee?", synthetic(), llm)
        self.assertEqual([a["date"] for a in r.attention], ["2026-09-25"])


if __name__ == "__main__":
    unittest.main()
