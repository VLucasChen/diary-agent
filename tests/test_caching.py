import json
import unittest
from unittest import mock

from agent.agent import run_agent
from agent.llm import AnthropicLLM, ScriptedLLM, anthropic_body, estimate_cost, input_breakdown
from tests.helpers import tiny_diary, tool_use


class FakeResponse:
    def __init__(self, body: dict):
        self._body = json.dumps(body).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class RequestBodyTests(unittest.TestCase):
    def test_cache_marks_the_system_prompt_and_the_conversation_tail(self):
        body = anthropic_body("m", 100, "SYSTEM", [{"role": "user", "content": "q"}], [], cache=True)
        self.assertEqual(body["system"], [{"type": "text", "text": "SYSTEM",
                                           "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(body["cache_control"], {"type": "ephemeral"})

    def test_cache_off_sends_the_plain_request(self):
        body = anthropic_body("m", 100, "SYSTEM", [], [], cache=False)
        self.assertEqual(body["system"], "SYSTEM")
        self.assertNotIn("cache_control", body)

    def test_the_client_sends_the_cached_body_by_default(self):
        sent = {}

        def fake_urlopen(req, timeout):
            sent.update(json.loads(req.data))
            return FakeResponse({"content": [], "stop_reason": "end_turn", "usage": {}})

        with mock.patch.dict("os.environ", {"DIARY_AGENT_CACHE": ""}, clear=False), \
                mock.patch("urllib.request.urlopen", fake_urlopen):
            AnthropicLLM(api_key="test").complete("S", [{"role": "user", "content": "q"}], [])
        self.assertIn("cache_control", sent)

    def test_env_switch_turns_caching_off_for_comparison_runs(self):
        with mock.patch.dict("os.environ", {"DIARY_AGENT_CACHE": "0"}):
            self.assertFalse(AnthropicLLM(api_key="test").cache)


class TokenAccountingTests(unittest.TestCase):
    def test_input_total_adds_cached_and_uncached_parts(self):
        usage = {"input_tokens": 50, "cache_read_input_tokens": 900,
                 "cache_creation_input_tokens": 200, "output_tokens": 10}
        self.assertEqual(input_breakdown(usage), (1150, 900, 200))

    def test_agent_totals_stay_comparable_with_uncached_runs(self):
        llm = ScriptedLLM([
            {"content": [tool_use("a", "search_entries", query="swollen")],
             "usage": {"input_tokens": 30, "cache_creation_input_tokens": 1000, "output_tokens": 5}},
            {"content": [tool_use("b", "submit_answer", claims=[])],
             "usage": {"input_tokens": 40, "cache_read_input_tokens": 1000,
                       "cache_creation_input_tokens": 30, "output_tokens": 5}},
        ])
        r = run_agent("q", tiny_diary(), llm)
        self.assertEqual(r.input_tokens, 2100)
        self.assertEqual((r.cache_read_tokens, r.cache_write_tokens), (1000, 1030))
        self.assertEqual(r.trace[1]["cache_read_tokens"], 1000)

    def test_cost_prices_cache_reads_below_fresh_input(self):
        fresh = estimate_cost("claude-sonnet-5-5", 1_000_000, 0, 0, 0)
        cached = estimate_cost("claude-sonnet-5-5", 1_000_000, 1_000_000, 0, 0)
        self.assertEqual((fresh, cached), (2.0, 0.1))
        self.assertIsNone(estimate_cost("some-other-model", 1, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
