import io
import unittest
from unittest import mock

from agent import chat
from agent.llm import ScriptedLLM
from tests.helpers import reply, tool_use

SWOLLEN = {"date": "2026-09-09", "quote": "Knee swollen and warm after the walk to the shops"}


class ChatTests(unittest.TestCase):
    def test_two_questions_in_one_session_and_eof_ends_it(self):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="swollen")),
            reply(tool_use("b", "submit_answer", claims=[{"statement": "Swollen on 09-09", "citations": [SWOLLEN]}])),
            reply(tool_use("c", "submit_answer", claims=[{"statement": "Same day, iced it", "citations": [SWOLLEN]}])),
        ])
        out = io.StringIO()
        with mock.patch("agent.chat.make_llm", return_value=llm), \
             mock.patch("builtins.input", side_effect=["When was it swollen?", "What did they do that day?", EOFError]), \
             mock.patch("sys.stdout", out):
            code = chat.main(["--no-memory", "--no-judge"])
        text = out.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Swollen on 09-09", text)
        self.assertIn("Same day, iced it", text)           # cited an entry retrieved in turn 1, no new search
        self.assertIn("(context: 1 earlier turn(s), 1 in full", text)
        self.assertEqual(text.count("NEEDS CLINICIAN ATTENTION"), 1)   # shown once per session, not per turn

    def test_no_key_is_a_clear_error(self):
        from agent.llm import LLMError
        with mock.patch("agent.chat.make_llm", side_effect=LLMError("set a key")):
            self.assertEqual(chat.main(["--no-memory"]), 2)

class JudgeDefaultTests(unittest.TestCase):
    """The judge runs unless --no-judge: the claims' support is checked by default, in both entry points."""

    class _Stop(Exception):
        pass

    def session_kwargs(self, module, argv):
        seen = {}

        def capture(*a, **kw):
            seen.update(kw)
            raise self._Stop()

        llm = ScriptedLLM([])
        with mock.patch.object(module, "make_llm", return_value=llm), \
             mock.patch.object(module, "Session", side_effect=capture), \
             mock.patch("sys.stdout", io.StringIO()):
            with self.assertRaises(self._Stop):
                module.main(argv)
        return seen, llm

    def test_cli_judge_on_by_default_and_off_with_no_judge(self):
        from agent import cli
        seen, llm = self.session_kwargs(cli, ["q", "--no-memory"])
        self.assertIs(seen["judge"], llm)
        seen, _ = self.session_kwargs(cli, ["q", "--no-memory", "--no-judge"])
        self.assertIsNone(seen["judge"])

    def test_chat_judge_on_by_default_and_off_with_no_judge(self):
        seen, llm = self.session_kwargs(chat, ["--no-memory"])
        self.assertIs(seen["judge"], llm)
        seen, _ = self.session_kwargs(chat, ["--no-memory", "--no-judge"])
        self.assertIsNone(seen["judge"])

