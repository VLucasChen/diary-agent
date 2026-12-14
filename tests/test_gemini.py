import json
import unittest
from unittest import mock

from agent import llm
from agent.llm import LLMError, from_gemini_response, make_llm, to_gemini_request, _retry_delay
from agent.agent import run_agent
from agent.corpus import load_diary
from agent.tools import TOOL_SCHEMAS
from evals.run_evals import ROOT


class ToGeminiTest(unittest.TestCase):
    def test_round_trip_of_a_tool_call(self):
        messages = [
            {"role": "user", "content": "How is the knee?"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Searching."},
                {"type": "tool_use", "id": "call_1", "name": "search_entries",
                 "input": {"query": "knee"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": "[...]"}]},
        ]
        body = to_gemini_request("SYS", messages, TOOL_SCHEMAS)
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "SYS"}]})
        roles = [c["role"] for c in body["contents"]]
        self.assertEqual(roles, ["user", "model", "user"])
        self.assertEqual(body["contents"][1]["parts"][1],
                         {"functionCall": {"name": "search_entries", "args": {"query": "knee"}}})
        # the result is matched back to its call by name, since Gemini has no ids
        self.assertEqual(body["contents"][2]["parts"][0]["functionResponse"]["name"],
                         "search_entries")
        decls = body["tools"][0]["functionDeclarations"]
        self.assertEqual([d["name"] for d in decls], [t["name"] for t in TOOL_SCHEMAS])
        self.assertIn("parameters", decls[0])


class ThoughtSignatureTest(unittest.TestCase):
    """Gemini 3 signs function calls and rejects a replay without the signature."""

    def test_signature_survives_the_round_trip(self):
        reply = from_gemini_response({"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "search_entries", "args": {"query": "knee"}}, "thoughtSignature": "SIG=="}]}}],
            "usageMetadata": {}})
        self.assertEqual(reply["content"][0]["thought_signature"], "SIG==")
        body = to_gemini_request("SYS", [{"role": "assistant", "content": reply["content"]}], TOOL_SCHEMAS)
        part = body["contents"][0]["parts"][0]
        self.assertEqual(part["thoughtSignature"], "SIG==")
        self.assertEqual(part["functionCall"]["name"], "search_entries")

    def test_no_signature_no_field(self):
        body = to_gemini_request("SYS", [{"role": "assistant", "content": [
            {"type": "tool_use", "id": "c", "name": "get_entry", "input": {"date": "d"}}]}], TOOL_SCHEMAS)
        self.assertNotIn("thoughtSignature", body["contents"][0]["parts"][0])


class FromGeminiTest(unittest.TestCase):
    def test_function_calls_become_tool_use_blocks(self):
        data = {"candidates": [{"content": {"parts": [
            {"text": "ok"},
            {"functionCall": {"name": "get_entry", "args": {"date": "2026-09-20"}}},
            {"functionCall": {"name": "pain_trend"}}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}}
        r = from_gemini_response(data)
        self.assertEqual(r["stop_reason"], "tool_use")
        uses = [b for b in r["content"] if b["type"] == "tool_use"]
        self.assertEqual([u["id"] for u in uses], ["call_1", "call_2"])  # unique ids
        self.assertEqual(uses[1]["input"], {})
        self.assertEqual(r["usage"], {"input_tokens": 10, "cache_read_input_tokens": 0,
                                      "output_tokens": 3})

    def test_implicitly_cached_tokens_are_split_out_like_anthropic_usage(self):
        data = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 60,
                                  "candidatesTokenCount": 3}}
        usage = from_gemini_response(data)["usage"]
        self.assertEqual(llm.input_breakdown(usage), (100, 60, 0))

    def test_text_only_is_end_turn(self):
        r = from_gemini_response({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})
        self.assertEqual(r["stop_reason"], "end_turn")

    def test_blocked_or_empty_response_is_an_error_not_a_crash(self):
        with self.assertRaises(LLMError):
            from_gemini_response({"promptFeedback": {"blockReason": "SAFETY"}})


class RetryDelayTest(unittest.TestCase):
    def test_uses_server_hint_when_present(self):
        self.assertEqual(_retry_delay(b'{"retryDelay": "12s"}', 0), 13.0)

    def test_falls_back_to_backoff_and_caps(self):
        # 5, 10, 20, 40, 60: a free-tier "high demand" 503 outlasts a 1-2-4 s backoff.
        self.assertEqual([_retry_delay(b"{}", i) for i in range(5)], [5.0, 10.0, 20.0, 40.0, 60.0])
        self.assertEqual(_retry_delay(b'{"retryDelay": "300s"}', 0), 60.0)


class FakeResponse:
    def __init__(self, data):
        self._body = json.dumps(data).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def gemini_call(name, args):
    return {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": name, "args": args}}]}}]}


class GeminiAgentLoopTest(unittest.TestCase):
    """The whole loop through the Gemini translation, with HTTP faked out."""

    def test_search_then_cited_answer(self):
        quote = "Physio changed the exercises to include single leg raises"
        replies = [
            gemini_call("search_entries", {"query": "physio exercises changed"}),
            gemini_call("submit_answer", {"claims": [
                {"statement": "Exercises changed", "date": "2026-09-20", "quote": quote}]}),
        ]
        sent = []

        def fake_urlopen(req, timeout):
            sent.append(json.loads(req.data))
            return FakeResponse(replies.pop(0))

        diary = load_diary(ROOT / "data" / "synthetic_diary.json")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            result = run_agent("Did the exercises change?", diary, llm.GeminiLLM(api_key="k"))
        self.assertTrue(result.finished)
        self.assertEqual([x["date"] for c in result.claims for x in c["citations"]], ["2026-09-20"])
        # second request must carry the search result back as a functionResponse
        last = sent[1]["contents"][-1]["parts"][0]
        self.assertEqual(last["functionResponse"]["name"], "search_entries")


class MakeLLMTest(unittest.TestCase):
    def test_gemini_chosen_when_only_its_key_is_set(self):
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "x"}, clear=True):
            self.assertIsInstance(make_llm(), llm.GeminiLLM)

    def test_explicit_provider_wins(self):
        env = {"GEMINI_API_KEY": "x", "ANTHROPIC_API_KEY": "y", "DIARY_AGENT_PROVIDER": "gemini"}
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertIsInstance(make_llm(), llm.GeminiLLM)

    def test_no_key_is_a_clear_error(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(LLMError):
                make_llm()

    def test_unknown_provider(self):
        with mock.patch.dict("os.environ", {"DIARY_AGENT_PROVIDER": "nope"}, clear=True):
            with self.assertRaises(LLMError):
                make_llm()


if __name__ == "__main__":
    unittest.main()
