import unittest

from agent.agent import run_agent
from agent.llm import ScriptedLLM
from agent.trace import format_trace
from tests.helpers import reply, tiny_diary, tool_use


class TraceTests(unittest.TestCase):
    def test_each_step_records_tool_args_and_outcome(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "get_entry", date="2030-01-01")),
            reply(tool_use("c", "submit_answer", claims=[], note="not in diary")),
        ])
        r = run_agent("q", tiny_diary(), llm)
        self.assertEqual([rec["step"] for rec in r.trace], [1, 2, 3])
        search = r.trace[0]["calls"][0]
        self.assertEqual((search["tool"], search["args"]), ("search_entries", {"query": "swollen"}))
        self.assertIn("2026-01-01", search["outcome"])          # which entries came back
        self.assertTrue(r.trace[1]["calls"][0]["outcome"].startswith("error:"))  # errors visible
        self.assertEqual(r.trace[2]["calls"][0]["outcome"], "0 claim(s) submitted")
        self.assertEqual(r.trace[0]["input_tokens"], 10)
        self.assertNotIn("hit_step_limit", r.trace[-1])

    def test_step_limit_is_marked(self):
        llm = ScriptedLLM([reply(tool_use(str(i), "search_entries", query="knee")) for i in range(3)])
        r = run_agent("q", tiny_diary(), llm, max_steps=3)
        self.assertFalse(r.finished)
        self.assertTrue(r.trace[-1]["hit_step_limit"])
        self.assertIn("hit the step limit", format_trace(r.trace))

    def test_stopping_without_submit_is_marked_with_the_text(self):
        llm = ScriptedLLM([reply({"type": "text", "text": "I cannot find that."})])
        r = run_agent("q", tiny_diary(), llm)
        self.assertEqual(r.trace[0]["stopped_without_submit"], "I cannot find that.")
        self.assertNotIn("hit_step_limit", r.trace[0])

    def test_format_shows_calls_and_outcomes(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", claims=[])),
        ])
        text = format_trace(run_agent("q", tiny_diary(), llm).trace)
        self.assertIn("search_entries(query='swollen')", text)
        self.assertIn("-> 1 result(s): 2026-01-01", text)


if __name__ == "__main__":
    unittest.main()
