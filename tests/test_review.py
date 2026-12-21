import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent import cli
from agent.agent import Result
from agent.llm import ScriptedLLM
from agent.review import APPROVE, REJECT, STOP, review
from tests.helpers import reply, tool_use


def result():
    return Result(
        claims=[{"statement": "A", "date": "2026-01-01", "quote": "qa"},
                {"statement": "B", "date": "2026-01-02", "quote": "qb"}],
        attention=[{"date": "2026-01-05", "text": "feels hopeless"}],
        metrics=[{"mean_pain": 4}], note="n", finished=True)


def answers(*decisions):
    it = iter(decisions)
    return lambda claim, i, n: next(it)


class ReviewTests(unittest.TestCase):
    def test_only_approved_claims_are_released(self):
        report = review("q", result(), "Dr Lee", answers((APPROVE, ""), (REJECT, "misread")),
                        lambda line: True)
        self.assertEqual([c["statement"] for c in report["approved_claims"]], ["A"])
        self.assertEqual(report["rejected_claims"][0]["review_note"], "misread")
        self.assertEqual(report["reviewed_by"], "Dr Lee")
        self.assertIn("reviewed_at", report)

    def test_code_found_items_are_released_without_a_vote(self):
        report = review("q", result(), "Dr Lee", answers((REJECT, ""), (REJECT, "")), lambda l: True)
        self.assertEqual(report["approved_claims"], [])
        self.assertEqual(report["attention"][0]["text"], "feels hopeless")
        self.assertEqual(report["metrics"], [{"mean_pain": 4}])

    def test_stopping_part_way_releases_nothing(self):
        confirm = mock.Mock(return_value=True)
        self.assertIsNone(review("q", result(), "Dr Lee", answers((APPROVE, ""), (STOP, "")), confirm))
        confirm.assert_not_called()

    def test_declining_the_final_release_releases_nothing(self):
        self.assertIsNone(review("q", result(), "Dr Lee", answers((APPROVE, ""), (APPROVE, "")),
                                 lambda line: False))

    def test_an_answer_with_no_claims_still_needs_sign_off(self):
        confirm = mock.Mock(return_value=True)
        report = review("q", Result(finished=True), "Dr Lee", answers(), confirm)
        confirm.assert_called_once()
        self.assertEqual(report["approved_claims"], [])

    def test_a_reviewer_name_is_required(self):
        with self.assertRaises(ValueError):
            review("q", result(), "  ", answers(), lambda l: True)


class CliReviewTests(unittest.TestCase):
    def run_cli(self, typed, path):
        llm = ScriptedLLM([
            reply(tool_use("a", "search_entries", query="stick")),
            reply(tool_use("b", "submit_answer", claims=[
                {"statement": "Walked to the park without the stick", "date": "2026-10-01",
                 "quote": "Walked to the park and back without the stick"}])),
        ])
        with mock.patch.object(cli, "make_llm", return_value=llm), \
                mock.patch("builtins.input", side_effect=typed), \
                mock.patch("sys.stdout"):
            return cli.main(["q", "--review", str(path), "--reviewer", "Dr Lee", "--no-memory", "--no-judge"])

    def test_approve_and_release_writes_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.json"
            self.assertEqual(self.run_cli(["a", "y"], path), 0)
            report = json.loads(path.read_text())
            self.assertEqual(len(report["approved_claims"]), 1)

    def test_end_of_input_saves_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.json"
            self.assertEqual(self.run_cli(EOFError(), path), 1)
            self.assertFalse(path.exists())

    def test_review_without_a_reviewer_is_refused(self):
        with mock.patch.dict("os.environ", {"DIARY_AGENT_REVIEWER": ""}), \
                mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            cli.main(["q", "--review", "x.json"])


if __name__ == "__main__":
    unittest.main()
