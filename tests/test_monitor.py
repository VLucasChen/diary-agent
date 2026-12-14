import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.agent import Result
from server.monitor import RequestLog, aggregate, metrics

CLAIM = {"statement": "s", "citations": [{"date": "2026-09-20", "quote": "q"}]}


def result(kept=1, dropped=0, finished=True, steps=2, tokens=(1000, 100), flagged_code=0):
    claims = [dict(CLAIM) for _ in range(kept)]
    for c in claims[:flagged_code]:
        c["code_check"] = {"kind": "relation", "reason": "r"}
    return Result(claims=claims, dropped=[{"statement": "x", "reason": "quote not found"}] * dropped,
                  finished=finished, steps=steps, tool_calls=steps, input_tokens=tokens[0], output_tokens=tokens[1],
                  cache_read_tokens=tokens[0] // 2, trace=[{"step": 1, "calls": []}])


class RequestLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.log = RequestLog(Path(self.tmp.name))

    def ask(self, **kw):
        r = kw.pop("result", result())
        self.log.ask("a1", "How is the knee?", r, retriever="bm25", judge=True, session_id="s1", turn=1,
                     latency_s=3.456, cost=0.01, model="m", **kw)

    def test_ask_writes_one_line_and_a_trace_file(self):
        self.ask()
        lines = self.log.path.read_text().splitlines()
        self.assertEqual(len(lines), 1)
        ev = json.loads(lines[0])
        self.assertEqual((ev["type"], ev["kept"], ev["dropped"], ev["latency_s"], ev["question_chars"]),
                         ("ask", 1, 0, 3.46, 16))
        self.assertNotIn("question", ev)                        # the log holds sizes, not the text
        trace = json.loads((self.log.traces / "a1.json").read_text())
        self.assertEqual(trace["question"], "How is the knee?")   # the trace file does

    def test_errors_and_reviews_are_logged_too(self):
        self.log.error("q", 503, "no key", 0.01)
        self.log.review("a1", True, 2, 1, "Dr Lee")
        types = [e["type"] for e in self.log.events()]
        self.assertEqual(types, ["error", "review"])

    def test_window_filters_old_events(self):
        self.ask()
        old = datetime.now(timezone.utc) - timedelta(hours=1)
        self.assertEqual(len(self.log.events(since=old)), 1)
        future = datetime.now(timezone.utc) + timedelta(seconds=5)
        self.assertEqual(self.log.events(since=future), [])
        self.assertEqual(metrics(self.log, 24)["asks"], 1)


def ask_event(kept=1, dropped=0, latency=2.0, retriever="bm25", turn=1, finished=True):
    return {"ts": "2026-12-15T00:00:00+00:00", "type": "ask", "id": "x", "session": "s", "turn": turn,
            "model": "m", "retriever": retriever, "judge": True, "question_chars": 10, "finished": finished,
            "kept": kept, "dropped": dropped, "abstained": finished and kept == 0 and dropped == 0, "code_flagged": 0,
            "judge_flagged": 0, "steps": 2, "tool_calls": 2, "input_tokens": 1000, "output_tokens": 100,
            "cache_read_tokens": 500, "context_chars": 0, "cost_usd": 0.01, "latency_s": latency}


class AggregateTests(unittest.TestCase):
    LIMITS = {"drop_rate": 0.2, "error_rate": 0.2, "p95_latency_s": 90.0, "min_requests": 5}

    def test_rates(self):
        evs = [ask_event(kept=2), ask_event(kept=0, dropped=2), ask_event(kept=0),
               {"ts": "2026-12-15T00:00:00+00:00", "type": "error", "question_chars": 3, "status": 503,
                "detail": "d", "latency_s": 0.1},
               {"ts": "2026-12-15T00:00:00+00:00", "type": "review", "id": "x", "released": True,
                "approved": 1, "rejected": 1, "reviewer": "r"}]
        m = aggregate(evs, 24, self.LIMITS)
        self.assertEqual((m["asks"], m["errors"], m["error_rate"]), (3, 1, 0.25))
        self.assertEqual((m["claims_kept"], m["claims_dropped"], m["drop_rate"]), (2, 2, 0.5))
        self.assertEqual(m["abstain_rate"], round(1 / 3, 3))
        self.assertEqual(m["reviews"]["approved"], 1)
        self.assertEqual(m["cache_read_share"], 0.5)
        self.assertEqual(m["alerts"], [])                       # fewer than min_requests asks

    def test_alerts_fire_only_with_enough_requests(self):
        bad = [ask_event(kept=1, dropped=1) for _ in range(4)]
        self.assertEqual(aggregate(bad, 24, self.LIMITS)["alerts"], [])
        bad.append(ask_event(kept=1, dropped=1))
        names = [a["metric"] for a in aggregate(bad, 24, self.LIMITS)["alerts"]]
        self.assertEqual(names, ["drop_rate"])

    def test_latency_and_error_alerts(self):
        slow = [ask_event(latency=100.0) for _ in range(5)]
        self.assertIn("latency_p95_s", [a["metric"] for a in aggregate(slow, 24, self.LIMITS)["alerts"]])
        errs = [{"ts": "2026-12-15T00:00:00+00:00", "type": "error", "question_chars": 1, "status": 502,
                 "detail": "", "latency_s": 1} for _ in range(3)] + [ask_event() for _ in range(2)]
        self.assertIn("error_rate", [a["metric"] for a in aggregate(errs, 24, self.LIMITS)["alerts"]])

    def test_empty_log(self):
        m = aggregate([], 24, self.LIMITS)
        self.assertEqual((m["asks"], m["drop_rate"], m["latency_p50_s"], m["alerts"]), (0, None, None, []))
