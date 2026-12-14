import io
import json
import subprocess
import sys
import unittest

from agent.mcp_server import PROTOCOL_VERSIONS, DiaryServer, serve
from tests.helpers import SYNTHETIC, synthetic


def req(mid, method, **params):
    return {"jsonrpc": "2.0", "id": mid, "method": method, "params": params}


class HandleTests(unittest.TestCase):
    def setUp(self):
        self.s = DiaryServer(synthetic())

    def test_initialize_agrees_a_version_and_offers_tools(self):
        r = self.s.handle(req(1, "initialize", protocolVersion="2025-06-18", capabilities={},
                              clientInfo={"name": "t", "version": "1"}))["result"]
        self.assertEqual(r["protocolVersion"], "2025-06-18")
        self.assertIn("tools", r["capabilities"])
        unknown = self.s.handle(req(2, "initialize", protocolVersion="1999-01-01"))["result"]
        self.assertEqual(unknown["protocolVersion"], PROTOCOL_VERSIONS[0])

    def test_notifications_get_no_reply(self):
        self.assertIsNone(self.s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_tools_list_uses_mcp_field_names_and_hides_submit_answer(self):
        tools = self.s.handle(req(1, "tools/list"))["result"]["tools"]
        names = {t["name"] for t in tools}
        self.assertIn("search_entries", names)
        self.assertIn("check_claims", names)
        self.assertNotIn("submit_answer", names)
        self.assertTrue(all("inputSchema" in t and "input_schema" not in t for t in tools))

    def test_tool_call_returns_text_and_structured_content(self):
        r = self.s.handle(req(1, "tools/call", name="get_entry", arguments={"date": "2026-10-01"}))["result"]
        self.assertFalse(r["isError"])
        self.assertEqual(json.loads(r["content"][0]["text"])["date"], "2026-10-01")
        self.assertEqual(r["structuredContent"]["date"], "2026-10-01")

    def test_tool_failure_is_returned_to_the_model_not_raised(self):
        r = self.s.handle(req(1, "tools/call", name="get_entry", arguments={"date": "nope"}))
        self.assertTrue(r["result"]["isError"])

    def test_unknown_tool_and_method_are_protocol_errors(self):
        self.assertEqual(self.s.handle(req(1, "tools/call", name="rm", arguments={}))["error"]["code"], -32602)
        self.assertEqual(self.s.handle(req(1, "resources/list"))["error"]["code"], -32601)

    def test_check_claims_only_accepts_entries_retrieved_in_this_session(self):
        claim = {"statement": "s", "date": "2026-10-01",
                 "quote": "Walked to the park and back without the stick"}
        call = lambda: self.s.handle(req(1, "tools/call", name="check_claims",
                                         arguments={"claims": [claim]}))["result"]["structuredContent"]
        self.assertEqual(len(call()["dropped"]), 1)  # not retrieved yet
        self.s.handle(req(2, "tools/call", name="get_entry", arguments={"date": "2026-10-01"}))
        self.assertEqual(len(call()["kept"]), 1)

    def test_check_claims_accepts_citations_and_drops_on_any_bad_one(self):
        self.s.call("search_entries", {"query": "park stick"})
        self.s.call("search_entries", {"query": "stairs rail"})
        out = self.s.call("check_claims", {"claims": [
            {"statement": "two true", "citations": [
                {"date": "2026-10-01", "quote": "Walked to the park and back without the stick"},
                {"date": "2026-09-17", "quote": "Managed the stairs at home without the rail"}]},
            {"statement": "one invented", "citations": [
                {"date": "2026-10-01", "quote": "Walked to the park and back without the stick"},
                {"date": "2026-09-17", "quote": "Fell down the stairs"}]},
        ]})
        self.assertEqual([len(c["citations"]) for c in out["kept"]], [2])
        # A relation to an uncited entry comes back as a mark the client can show.
        out2 = self.s.call("check_claims", {"claims": [{"statement": "Later, walked without the stick", "citations": [
            {"date": "2026-10-01", "quote": "Walked to the park and back without the stick"}]}]})
        self.assertEqual(out2["kept"][0]["code_check"]["kind"], "relation")
        self.assertEqual(out["dropped"][0]["reason"], "citation 2: quote not found in the cited entry")

    def test_attention_entries_come_from_code(self):
        r = self.s.handle(req(1, "tools/call", name="attention_entries", arguments={}))["result"]
        self.assertEqual([e["date"] for e in r["structuredContent"]["entries"]], ["2026-09-25"])


class StdioTests(unittest.TestCase):
    def test_bad_json_gets_a_parse_error_and_the_server_keeps_going(self):
        out = io.StringIO()
        serve(DiaryServer(synthetic()), io.StringIO("not json\n" + json.dumps(req(7, "ping")) + "\n"), out)
        replies = [json.loads(l) for l in out.getvalue().splitlines()]
        self.assertEqual(replies[0]["error"]["code"], -32700)
        self.assertEqual(replies[1], {"jsonrpc": "2.0", "id": 7, "result": {}})

    def test_real_process_speaks_line_delimited_json_rpc(self):
        msgs = [req(1, "initialize", protocolVersion="2025-06-18", capabilities={},
                    clientInfo={"name": "t", "version": "1"}),
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                req(2, "tools/call", name="search_entries", arguments={"query": "stairs rail"})]
        proc = subprocess.run([sys.executable, "-m", "agent.mcp_server", "--diary", str(SYNTHETIC)],
                              input="".join(json.dumps(m) + "\n" for m in msgs),
                              capture_output=True, text=True, timeout=30)
        replies = [json.loads(l) for l in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2])  # nothing for the notification
        first = replies[1]["result"]["structuredContent"]["results"][0]
        self.assertEqual(first["date"], "2026-09-17")
        self.assertIn("ready", proc.stderr)  # logs go to stderr, never stdout


if __name__ == "__main__":
    unittest.main()
