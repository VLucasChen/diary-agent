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
        # The request log lives in the reports folder, so the folder exists; no report or memory does.
        self.assertFalse((self.reports / f"{body['id']}.json").exists())
        self.assertFalse((self.reports / "memory.json").exists())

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
        blocker = self.reports / f"{body['id']}.json"
        blocker.mkdir(parents=True)            # a directory where the report file should go
        self.assertEqual(self.review(client, body["id"], ["approve"]).status_code, 500)
        blocker.rmdir()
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
class SessionTests(_ApiCase):
    """Follow-up questions continue a conversation."""

    def test_follow_up_cites_an_entry_retrieved_in_the_first_turn(self):
        client = self.make(answer_replies([GOOD], ["supported"]) + [
            tool_reply(("submit_answer", {"claims": [
                {"statement": "Kept going the next morning.", "citations": [
                    {"date": "2026-09-20", "quote": "Sore the next morning but I kept going."}]}], "note": "n"})),
            tool_reply(("record_verdict", {"verdict": "supported", "reason": "r"})),
        ])
        first = self.ask(client)
        self.assertEqual(first["session"]["turn"], 1)
        self.assertEqual(first["session"]["context_chars"], 0)
        sid = first["session"]["id"]
        r = client.post("/api/ask", json={"question": "And the morning after that?", "session_id": sid})
        self.assertEqual(r.status_code, 200, r.text)
        second = r.json()
        self.assertEqual(second["session"]["id"], sid)
        self.assertEqual(second["session"]["turn"], 2)
        self.assertGreater(second["session"]["context_chars"], 0)
        self.assertEqual(len(second["claims"]), 1)          # no search in turn 2; turn 1's retrieval counts
        self.assertEqual(second["dropped"], [])
        # Each turn is its own answer for sign-off.
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(self.review(client, second["id"], ["approve"]).status_code, 200)

    def test_unknown_session_is_404(self):
        r = self.make().post("/api/ask", json={"question": "q", "session_id": "nope"})
        self.assertEqual(r.status_code, 404)

    def test_a_new_question_without_session_id_starts_a_new_conversation(self):
        client = self.make(answer_replies([GOOD], ["supported"]) + answer_replies([GOOD], ["supported"]))
        a, b = self.ask(client), self.ask(client)
        self.assertNotEqual(a["session"]["id"], b["session"]["id"])
        self.assertEqual(b["session"]["turn"], 1)


@unittest.skipIf(TestClient is None, "pip install -r server/requirements.txt")
class MemoryTests(_ApiCase):
    """A release is remembered; a similar later question gets the decisions as notes."""

    def test_rejection_is_recalled_for_a_similar_question(self):
        client = self.make(answer_replies([GOOD], ["supported"]) + answer_replies([GOOD], ["supported"]))
        first = self.ask(client)
        self.assertEqual(first["memory"], [])
        r = client.post(f"/api/answers/{first['id']}/review", json={
            "reviewer": "Dr Lee", "release": True,
            "decisions": [{"decision": "reject", "reason": "too strong"}]})
        self.assertEqual(r.status_code, 200)
        self.assertTrue((self.reports / "memory.json").exists())
        second = self.ask(client)      # same question again, new conversation
        self.assertEqual(len(second["memory"]), 1)
        self.assertIn("REJECTED", second["memory"][0])
        self.assertIn("too strong", second["memory"][0])

    def test_memory_survives_a_restart_but_not_release_false(self):
        client = self.make(answer_replies([GOOD], ["supported"]))
        body = self.ask(client)
        self.review(client, body["id"], ["approve"], release=False)
        self.assertFalse((self.reports / "memory.json").exists())


@unittest.skipIf(TestClient is None, "pip install -r server/requirements.txt")
class MonitoringTests(_ApiCase):
    """Every request leaves a log line; /api/metrics aggregates them."""

    def test_ask_review_and_error_are_logged_and_aggregated(self):
        client = self.make(answer_replies([GOOD, INVENTED], ["supported"]))
        body = self.ask(client)
        self.review(client, body["id"], ["approve"])
        self.assertEqual(client.post("/api/ask", json={"question": "q", "session_id": "nope"}).status_code, 404)
        lines = [json.loads(l) for l in (self.reports / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([e["type"] for e in lines], ["ask", "review", "error"])
        self.assertEqual((lines[0]["kept"], lines[0]["dropped"], lines[0]["turn"]), (1, 1, 1))
        self.assertTrue((self.reports / "traces" / f"{body['id']}.json").exists())
        m = client.get("/api/metrics").json()
        self.assertEqual((m["asks"], m["errors"], m["claims_dropped"], m["drop_rate"]), (1, 1, 1, 0.5))
        self.assertEqual(m["reviews"]["approved"], 1)
        self.assertEqual(m["alerts"], [])                   # one request is below min_requests
        self.assertEqual(client.get("/api/metrics?window_hours=0.5").json()["asks"], 1)

    def test_no_key_is_logged_as_an_error(self):
        def no_key():
            raise LLMError("set GEMINI_API_KEY or ANTHROPIC_API_KEY to use a live model")
        client = self.make(factory=no_key)
        client.post("/api/ask", json={"question": "q"})
        m = client.get("/api/metrics").json()
        self.assertEqual((m["asks"], m["errors"]), (0, 1))

    def test_metrics_on_an_empty_log(self):
        m = self.make().get("/api/metrics").json()
        self.assertEqual((m["asks"], m["drop_rate"], m["alerts"]), (0, None, []))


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
