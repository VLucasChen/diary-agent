"""The HTTP API in server/app.py. Skipped unless server/requirements.txt is installed."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fastapi.testclient import TestClient
except ImportError:  # the agent itself needs no packages; only the web API does
    TestClient = None

from agent.corpus import load_diary
from agent.embeddings import EmbeddingError
from agent.llm import LLMError, ScriptedLLM

DIARY = Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"
QUOTE = "Physio changed the exercises to include single leg raises."


def tool_reply(*calls):
    return {"content": [{"type": "tool_use", "id": f"c{i}", "name": n, "input": a}
                        for i, (n, a) in enumerate(calls)],
            "stop_reason": "tool_use", "usage": {"input_tokens": 100, "output_tokens": 10}}


def answer_replies(claims, verdicts=()):
    """One search, one submit, then one judge verdict per verdict given."""
    return ([tool_reply(("search_entries", {"query": "physio exercises"})),
             tool_reply(("submit_answer", {"claims": copy.deepcopy(claims), "note": "n"}))]
            + [tool_reply(("record_verdict", {"verdict": v, "reason": "r"})) for v in verdicts])


GOOD = {"statement": "The physio added single leg raises.", "date": "2026-09-20", "quote": QUOTE}
INVENTED = {"statement": "The physio stopped all exercises.", "date": "2026-09-20",
            "quote": "Physio stopped all of the exercises."}


class LetterEmbedder:
    """Offline stand-in for Gemini: a vector of letter counts. Similar enough for search."""
    def __init__(self, fail=False):
        self.fail = fail

    def embed(self, texts, task):
        if self.fail:
            raise EmbeddingError("HTTP 429: quota")
        return [[t.lower().count(ch) + 0.01 for ch in "abcdefghijklmnopqrstuvwxyz"] for t in texts]


def no_key():
    raise EmbeddingError("embedding search needs GEMINI_API_KEY")


class _ApiCase(unittest.TestCase):
    def setUp(self):
        # The default retriever may be overridden from the environment; tests set it explicitly.
        patcher = mock.patch.dict(os.environ, {"DIARY_AGENT_RETRIEVER": ""})
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, replies=None, factory=None, embedder=no_key):
        from server.app import create_app
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reports = Path(self.tmp.name) / "reports"
        llm = ScriptedLLM(replies or [])
        app = create_app(load_diary(DIARY), llm_factory=factory or (lambda: llm),
                         reports_dir=self.reports, embedder_factory=embedder)
        return TestClient(app)

    def ask(self, client, judge=True, **extra):
        r = client.post("/api/ask", json={"question": "Did the exercises change?", "judge": judge, **extra})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def review(self, client, answer_id, decisions, release=True, reviewer="Dr Lee"):
        return client.post(f"/api/answers/{answer_id}/review", json={
            "reviewer": reviewer, "release": release,
            "decisions": [{"decision": d, "reason": ""} for d in decisions]})


@unittest.skipIf(TestClient is None, "pip install -r server/requirements.txt")
class ServerTests(_ApiCase):
    def test_ask_returns_verified_claims_dropped_claims_and_trace(self):
        body = self.ask(self.make(answer_replies([GOOD, INVENTED], ["supported"])))
        self.assertEqual([c["citations"] for c in body["claims"]], [[{"date": "2026-09-20", "quote": QUOTE}]])
        self.assertEqual(body["dropped"][0]["statement"], INVENTED["statement"])
        self.assertTrue(body["finished"])
        self.assertEqual(body["steps"], 2)
        self.assertEqual(body["trace"][0]["calls"][0]["tool"], "search_entries")
        self.assertEqual(body["attention"][0]["date"], "2026-09-25")  # found by code, always

    def test_judge_flag_is_marked_not_removed(self):
        body = self.ask(self.make(answer_replies([GOOD], ["not_supported"])))
        self.assertEqual(len(body["claims"]), 1)
        self.assertTrue(body["claims"][0]["flagged"])
        self.assertEqual(body["claims"][0]["judge"]["verdict"], "not_supported")

    def test_without_judge_nothing_is_flagged(self):
        body = self.ask(self.make(answer_replies([GOOD])), judge=False)
        self.assertNotIn("judge", body["claims"][0])
        self.assertFalse(body["claims"][0]["flagged"])
        self.assertEqual(body["judge_input_tokens"], 0)

    def test_no_key_is_503_not_a_crash(self):
        def no_key():
            raise LLMError("set GEMINI_API_KEY or ANTHROPIC_API_KEY to use a live model")
        client = self.make(factory=no_key)
        r = client.post("/api/ask", json={"question": "q"})
        self.assertEqual(r.status_code, 503)
        self.assertIn("API_KEY", r.json()["detail"])
        self.assertFalse(client.get("/api/health").json()["live"])

    def test_model_failure_is_502(self):
        client = self.make([])  # ScriptedLLM with nothing to say raises LLMError
        self.assertEqual(client.post("/api/ask", json={"question": "q"}).status_code, 502)

    def test_empty_question_is_rejected(self):
        self.assertEqual(self.make().post("/api/ask", json={"question": ""}).status_code, 422)

    def test_entry_lookup(self):
        client = self.make()
        self.assertEqual(client.get("/api/entries/2026-09-20").json()["text"][:len(QUOTE)], QUOTE)
        self.assertEqual(client.get("/api/entries/1999-01-01").status_code, 404)
        self.assertEqual(len(client.get("/api/entries").json()), 42)

    def test_release_saves_only_approved_claims_with_reviewer(self):
        second = {**GOOD, "statement": "The patient kept going after the change.",
                  "quote": "Sore the next morning but I kept going."}
        client = self.make(answer_replies([GOOD, second], ["supported", "supported"]))
        body = self.ask(client)
        r = self.review(client, body["id"], ["approve", "reject"])
        self.assertEqual(r.status_code, 200, r.text)
        report = json.loads(Path(r.json()["path"]).read_text())
        self.assertEqual(report["reviewed_by"], "Dr Lee")
        self.assertEqual([c["statement"] for c in report["approved_claims"]], [GOOD["statement"]])
        self.assertEqual(len(report["rejected_claims"]), 1)
        self.assertNotIn("flagged", report["approved_claims"][0])  # display-only field

    def test_not_released_saves_nothing(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        r = self.review(client, body["id"], ["approve"], release=False)
        self.assertEqual(r.json(), {"released": False, "report": None, "path": None})
        self.assertFalse(self.reports.exists())

    def test_review_needs_one_decision_per_claim(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        self.assertEqual(self.review(client, body["id"], []).status_code, 422)

    def test_blank_reviewer_is_rejected(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        self.assertEqual(self.review(client, body["id"], ["approve"], reviewer="  ").status_code, 422)

    def test_answer_can_be_signed_off_once(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        self.assertEqual(self.review(client, body["id"], ["approve"]).status_code, 200)
        self.assertEqual(self.review(client, body["id"], ["approve"]).status_code, 409)

    def test_unknown_answer_is_404(self):
        self.assertEqual(self.review(self.make(), "nope", []).status_code, 404)

    def test_failed_save_can_be_retried(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        self.reports.write_text("a file where the reports folder should be")
        self.assertEqual(self.review(client, body["id"], ["approve"]).status_code, 500)
        self.reports.unlink()
        self.assertEqual(self.review(client, body["id"], ["approve"]).status_code, 200)

    def test_code_mark_is_flagged_without_a_judge(self):
        later = {"statement": "Later the physio added single leg raises.", "date": "2026-09-20", "quote": QUOTE}
        body = self.ask(self.make(answer_replies([later])), judge=False)
        self.assertTrue(body["claims"][0]["flagged"])
        self.assertEqual(body["claims"][0]["code_check"]["kind"], "relation")

    def test_flag_comes_from_the_agent_result(self):
        # The server marks exactly the claims Result.flagged returns, so it cannot
        # disagree with the command line about what needs a second look.
        body = self.ask(self.make(answer_replies(
            [GOOD, {**GOOD, "statement": "Kept going.", "quote": "Sore the next morning but I kept going."}],
            ["supported", "not_supported"])))
        self.assertEqual([c["flagged"] for c in body["claims"]], [False, True])


@unittest.skipIf(TestClient is None, "pip install -r server/requirements.txt")
class RetrieverTests(_ApiCase):
    """Which search the agent uses, and what happens without a Gemini key."""

    def test_without_a_key_only_bm25_is_offered_and_used(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        h = client.get("/api/health").json()
        self.assertEqual(h["retrievers"], {"bm25": True, "embed": False, "hybrid": False})
        self.assertEqual(h["default_retriever"], "bm25")
        self.assertIn("GEMINI_API_KEY", h["retriever_problem"])
        self.assertEqual(self.ask(client)["retriever"], "bm25")

    def test_with_a_key_embedding_search_is_the_default(self):
        client = self.make(answer_replies([GOOD], ["supported"]), embedder=LetterEmbedder)
        h = client.get("/api/health").json()
        self.assertEqual(h["retrievers"], {"bm25": True, "embed": True, "hybrid": True})
        self.assertEqual(h["default_retriever"], "embed")
        body = self.ask(client)
        self.assertEqual(body["retriever"], "embed")
        self.assertEqual(body["claims"][0]["citations"][0]["quote"], QUOTE)  # search returned 09-20

    def test_the_client_can_choose(self):
        for kind in ("bm25", "hybrid"):
            client = self.make(answer_replies([GOOD], ["supported"]), embedder=LetterEmbedder)
            self.assertEqual(self.ask(client, retriever=kind)["retriever"], kind)

    def test_environment_overrides_the_default(self):
        with mock.patch.dict(os.environ, {"DIARY_AGENT_RETRIEVER": "hybrid"}):
            client = self.make(answer_replies([GOOD], ["supported"]), embedder=LetterEmbedder)
            self.assertEqual(client.get("/api/health").json()["default_retriever"], "hybrid")

    def test_asking_for_embedding_search_without_a_key_is_503(self):
        r = self.make().post("/api/ask", json={"question": "q", "retriever": "embed"})
        self.assertEqual(r.status_code, 503)
        self.assertIn("GEMINI_API_KEY", r.json()["detail"])

    def test_unknown_retriever_is_rejected(self):
        r = self.make().post("/api/ask", json={"question": "q", "retriever": "vector"})
        self.assertEqual(r.status_code, 422)

    def test_embedding_failure_during_a_search_is_502(self):
        # The diary is embedded when the index is built, so fail on the query instead.
        emb = LetterEmbedder()
        real = emb.embed
        emb.embed = lambda texts, task: (real(texts, task) if task == "RETRIEVAL_DOCUMENT"
                                         else LetterEmbedder(fail=True).embed(texts, task))
        client = self.make(answer_replies([GOOD], ["supported"]), embedder=lambda: emb)
        r = client.post("/api/ask", json={"question": "q", "retriever": "embed"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("embedding", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
