import unittest

from agent.agent import CONTEXT_HEADER, Result
from agent.llm import ScriptedLLM
from agent.session import Session, Turn, build_recap
from tests.helpers import reply, tiny_diary, tool_use

SWOLLEN = {"date": "2026-01-01", "quote": "Knee swollen and warm"}
WALKED = {"date": "2026-01-03", "quote": "Walked without the stick"}


def capture(llm):
    """Record every prompt the model received."""
    sent = []
    orig = llm.complete
    llm.complete = lambda system, messages, tools: (sent.append(list(messages)), orig(system, messages, tools))[1]
    return sent


class SessionTests(unittest.TestCase):
    def test_follow_up_sees_a_recap_and_may_cite_an_entry_retrieved_earlier(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", note="n1", claims=[
                {"statement": "Swollen after a walk", "citations": [SWOLLEN]}])),
            reply(tool_use("c", "submit_answer", claims=[            # no search: cites turn 1's entry
                {"statement": "Still the swelling day", "citations": [SWOLLEN]}])),
        ])
        sent = capture(llm)
        s = Session(tiny_diary(), llm)
        r1 = s.ask("When was it swollen?")
        self.assertEqual((len(r1.claims), r1.context_chars, s.seen), (1, 0, {"2026-01-01"}))

        r2 = s.ask("And what did that entry say?")
        self.assertEqual((len(r2.claims), r2.dropped), (1, []))
        first_msg = sent[2][0]["content"]
        self.assertTrue(first_msg.startswith(CONTEXT_HEADER))
        for part in ("Q: When was it swollen?", "Swollen after a walk [2026-01-01]", "note: n1"):
            self.assertIn(part, first_msg)
        self.assertTrue(first_msg.endswith("Question: And what did that entry say?"))
        self.assertGreater(r2.context_chars, 0)

    def test_a_follow_up_may_name_a_date_an_earlier_turn_established(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="walked stick")),
            reply(tool_use("b", "submit_answer", claims=[{"statement": "Walked without the stick", "citations": [WALKED]}])),
            reply(tool_use("c", "search_entries", query="swollen")),
            reply(tool_use("d", "submit_answer", claims=[{
                "statement": "Before the walk without the stick (2026-01-03), the knee was swollen on 2026-01-01",
                "citations": [SWOLLEN]}])),
            reply(tool_use("e", "submit_answer", claims=[{                      # the repair turn: resubmitted unchanged
                "statement": "Before the walk without the stick (2026-01-03), the knee was swollen on 2026-01-01",
                "citations": [SWOLLEN]}])),
        ])
        s = Session(tiny_diary(), llm)
        s.ask("When did they first walk without the stick?")
        r2 = s.ask("Had the knee been swollen before that?")
        self.assertEqual(len(r2.claims), 1)                # 01-03 came from turn 1, not from the model
        self.assertEqual(r2.dropped, [])
        self.assertEqual(r2.claims[0]["code_check"]["kind"], "relation")   # still marked: one citation, "before"

    def test_an_entry_never_retrieved_in_the_session_is_still_dropped(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", claims=[{"statement": "s", "citations": [SWOLLEN]}])),
            reply(tool_use("c", "submit_answer", claims=[{"statement": "t", "citations": [WALKED]}])),
        ])
        s = Session(tiny_diary(), llm)
        s.ask("q1")
        r2 = s.ask("q2")
        self.assertEqual(r2.claims, [])
        self.assertIn("not retrieved", r2.dropped[0]["reason"])

    def test_tool_results_are_not_carried_over(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", claims=[{"statement": "s", "citations": [SWOLLEN]}])),
            reply(tool_use("c", "submit_answer", claims=[])),
        ])
        sent = capture(llm)
        s = Session(tiny_diary(), llm)
        s.ask("q1"); s.ask("q2")
        self.assertEqual(len(sent[2]), 1)                            # one user message, no replayed tool results
        self.assertNotIn("after the walk.", sent[2][0]["content"])   # the entry text itself is not in the recap

    def test_memory_notes_come_first_and_are_labelled_as_not_evidence(self):
        llm = ScriptedLLM([reply(tool_use("c", "submit_answer", claims=[]))])
        sent = capture(llm)
        Session(tiny_diary(), llm, memory_notes=["The reviewer rejected 'x' last time"]).ask("q")
        msg = sent[0][0]["content"]
        self.assertIn("not evidence", msg)
        self.assertIn("rejected 'x'", msg)
        self.assertLess(msg.index("not evidence"), msg.index("Question: q"))


def turn(q, statements, note="", dates=("2026-01-01",)):
    claims = [{"statement": st, "citations": [{"date": d, "quote": "q"} for d in dates]} for st in statements]
    return Turn(q, Result(claims=claims, note=note, finished=True))


class RecapTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(build_recap([]).text, "")

    def test_full_recap_has_claims_and_notes(self):
        r = build_recap([turn("q1", ["a"], note="n1"), turn("q2", ["b", "c"], note="n2")])
        self.assertEqual((r.turns, r.full), (2, 2))
        self.assertIn("note: n1", r.text)
        self.assertIn("- c [2026-01-01]", r.text)

    def test_oldest_turn_loses_its_note_first(self):
        turns = [turn(f"q{i}", ["claim"], note="a long note " * 10) for i in range(4)]
        full = build_recap(turns, budget=10_000)
        r = build_recap(turns, budget=len(full.text) - 1)
        self.assertEqual((r.turns, r.full), (4, 3))
        oldest, newest = r.text.split("Q: q1")[0], r.text.split("Q: q3")[1]
        self.assertNotIn("note:", oldest)
        self.assertIn("note:", newest)

    def test_turns_are_dropped_only_when_nothing_else_fits_and_the_recap_says_so(self):
        turns = [turn(f"q{i}", ["x"], note="note") for i in range(5)]
        r = build_recap(turns, budget=40)
        self.assertLess(r.turns, 5)
        self.assertIn("Q: q4", r.text)                               # the newest survives longest
        self.assertNotIn("Q: q0", r.text)
        self.assertEqual(r.omitted, 5 - r.turns)
        self.assertTrue(r.text.startswith(f"({r.omitted} earlier turns omitted for space"))

    def test_nothing_omitted_means_no_notice(self):
        r = build_recap([turn("q0", ["x"]), turn("q1", ["x"])], budget=10_000)
        self.assertEqual(r.omitted, 0)
        self.assertNotIn("omitted", r.text)

    def test_unfinished_turn_is_marked(self):
        self.assertIn("no answer was submitted", build_recap([Turn("q", Result(finished=False))]).text)
