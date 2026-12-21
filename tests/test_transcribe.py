import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent import cli, transcribe as tr
from agent.llm import ScriptedLLM
from agent.transcribe import TranscribeError, Transcript, Word, parse_output, transcribe, words_from_tokens
from tests.helpers import reply, tiny_diary, tool_use


def tok(text, p, start=0, end=0):
    return {"text": text, "p": p, "offsets": {"from": start, "to": end}}


# The shape whisper-cli writes with --output-json-full, cut down to what we read.
WHISPER_JSON = {
    "model": {"type": "small.en"},
    "transcription": [
        {"text": " Second follow-up is on 3rd of November.",
         "tokens": [tok("[_BEG_]", 1.0), tok(" Second", 0.7, 0, 400), tok(" follow", 0.98, 400, 700),
                    tok("-", 0.53, 700, 710), tok("up", 1.0, 710, 900), tok(" is", 0.99, 900, 1000),
                    tok(" on", 0.99, 1000, 1100), tok(" 3", 0.58, 1100, 1200), tok("rd", 0.92, 1200, 1300),
                    tok(" of", 0.43, 1300, 1400), tok(" November", 0.95, 1400, 1900), tok(".", 0.81, 1900, 1900),
                    tok("[_TT_256]", 0.08)]},
    ],
}


class WordGroupingTest(unittest.TestCase):
    def test_subword_tokens_join_and_take_the_lowest_probability(self):
        words = words_from_tokens(WHISPER_JSON["transcription"][0]["tokens"])
        self.assertEqual([w.text for w in words],
                         ["Second", "follow-up", "is", "on", "3rd", "of", "November."])
        self.assertAlmostEqual(next(w for w in words if w.text == "3rd").p, 0.58)

    def test_punctuation_keeps_the_text_but_not_the_probability(self):
        words = words_from_tokens(WHISPER_JSON["transcription"][0]["tokens"])
        follow = next(w for w in words if w.text == "follow-up")
        self.assertAlmostEqual(follow.p, 0.98)        # not the hyphen's 0.53
        self.assertAlmostEqual(words[-1].p, 0.95)      # "November." not the full stop's 0.81

    def test_special_tokens_are_dropped_and_offsets_span_the_word(self):
        words = words_from_tokens(WHISPER_JSON["transcription"][0]["tokens"])
        self.assertNotIn("[_BEG_]", [w.text for w in words])
        self.assertEqual((words[1].start_ms, words[1].end_ms), (400, 900))

    def test_parse_output_joins_segments_and_strips(self):
        t = parse_output(WHISPER_JSON)
        self.assertEqual(t.text, "Second follow-up is on 3rd of November.")
        self.assertEqual(t.model, "small.en")
        self.assertEqual([w.text for w in t.low_confidence(0.6)], ["3rd", "of"])

    def test_empty_output(self):
        t = parse_output({"transcription": []})
        self.assertEqual((t.text, t.words), ("", ()))


class TranscribeProcessTest(unittest.TestCase):
    """transcribe() runs whisper-cli as a subprocess; here the process is faked."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.audio = Path(self.tmp.name) / "a.wav"
        self.audio.write_bytes(b"RIFF")
        self.model = Path(self.tmp.name) / "ggml-x.bin"
        self.model.write_bytes(b"lmgg")

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, data=WHISPER_JSON, returncode=0, write=True):
        calls = []

        def run(cmd, **kw):
            calls.append(cmd)
            if write:
                out = Path(cmd[cmd.index("--output-file") + 1]).with_suffix(".json")
                out.write_text(json.dumps(data), encoding="utf-8")
            return mock.Mock(returncode=returncode, stdout="", stderr="error: failed to initialize whisper context")
        return run, calls

    def test_runs_whisper_cli_with_the_model_and_file(self):
        run, calls = self.fake_run()
        with mock.patch("agent.transcribe.subprocess.run", side_effect=run), \
                mock.patch("agent.transcribe.shutil.which", return_value="/usr/local/bin/whisper-cli"):
            t = transcribe(self.audio, model=str(self.model))
        self.assertEqual(t.text, "Second follow-up is on 3rd of November.")
        self.assertEqual(t.model, "ggml-x.bin")
        cmd = calls[0]
        self.assertEqual(cmd[0], "whisper-cli")
        self.assertEqual(cmd[cmd.index("-m") + 1], str(self.model))
        self.assertEqual(cmd[cmd.index("-f") + 1], str(self.audio))
        self.assertIn("--output-json-full", cmd)

    def test_model_from_environment(self):
        run, calls = self.fake_run()
        with mock.patch.dict(os.environ, {tr.MODEL_ENV: str(self.model)}), \
                mock.patch("agent.transcribe.subprocess.run", side_effect=run), \
                mock.patch("agent.transcribe.shutil.which", return_value="x"):
            transcribe(self.audio)
        self.assertEqual(calls[0][calls[0].index("-m") + 1], str(self.model))

    def test_missing_model_setting_binary_file_and_format(self):
        with mock.patch.dict(os.environ, {tr.MODEL_ENV: ""}):
            with self.assertRaisesRegex(TranscribeError, tr.MODEL_ENV):
                transcribe(self.audio)
        with self.assertRaisesRegex(TranscribeError, "not found"):
            transcribe(self.audio, model=str(self.model) + ".missing")
        with mock.patch("agent.transcribe.shutil.which", return_value=None), \
                self.assertRaisesRegex(TranscribeError, "install whisper.cpp"):
            transcribe(self.audio, model=str(self.model))
        with self.assertRaisesRegex(TranscribeError, "audio file not found"):
            transcribe(self.audio.with_name("none.wav"), model=str(self.model))
        bad = self.audio.with_suffix(".m4a")
        bad.write_bytes(b"x")
        with self.assertRaisesRegex(TranscribeError, "convert it first"):
            transcribe(bad, model=str(self.model))

    def test_nonzero_exit_and_missing_output_are_errors(self):
        run, _ = self.fake_run(returncode=3, write=False)
        with mock.patch("agent.transcribe.subprocess.run", side_effect=run), \
                mock.patch("agent.transcribe.shutil.which", return_value="x"), \
                self.assertRaisesRegex(TranscribeError, "failed \\(3\\).*whisper context"):
            transcribe(self.audio, model=str(self.model))
        run, _ = self.fake_run(returncode=0, write=False)
        with mock.patch("agent.transcribe.subprocess.run", side_effect=run), \
                mock.patch("agent.transcribe.shutil.which", return_value="x"), \
                self.assertRaisesRegex(TranscribeError, "no output"):
            transcribe(self.audio, model=str(self.model))


class CliAudioTest(unittest.TestCase):
    """--audio adds the transcript as a diary entry for this run only."""

    def run_cli(self, argv, transcript=Transcript("Knee swollen again after the stairs.",
                                                   (Word("Knee", 0.4, 0, 100), Word("swollen", 0.95, 100, 500)),
                                                   "small.en")):
        seen_diaries = []
        llm = ScriptedLLM([
            reply(tool_use("c1", "search_entries", query="swollen")),
            reply(tool_use("c2", "submit_answer", claims=[{
                "statement": "The knee swelled after the stairs.",
                "citations": [{"date": "2026-01-04", "quote": "swollen again after the stairs"}]}], note="")),
        ])
        real_session = cli.Session

        def capture(diary, *a, **kw):
            seen_diaries.append(diary)
            return real_session(diary, *a, **kw)

        with mock.patch.object(cli, "make_llm", return_value=llm), \
                mock.patch.object(cli, "transcribe", return_value=transcript) as t, \
                mock.patch.object(cli, "load_diary", return_value=tiny_diary()), \
                mock.patch.object(cli, "Session", side_effect=capture), \
                mock.patch("sys.stdout") as out:
            code = cli.main(argv + ["--no-judge"])   # the scripted model has no judge replies
        printed = "".join(str(c.args[0]) if c.args else "" for c in out.write.call_args_list)
        return code, seen_diaries, t, printed

    def test_transcript_becomes_the_entry_and_is_shown_first(self):
        code, diaries, t, printed = self.run_cli(
            ["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "6", "--mobility", "3", "--no-memory", "--accept-transcript"])
        self.assertEqual(code, 0)
        t.assert_called_once_with("x.wav")
        entry = diaries[0].by_date("2026-01-04")
        self.assertEqual((entry.text, entry.pain, entry.mobility), ("Knee swollen again after the stairs.", 6, 3))
        self.assertIn("TRANSCRIBED", printed)
        self.assertIn("Knee (0.40)", printed)          # the low-confidence word is listed
        self.assertIn("swollen again after the stairs", printed)  # the claim cites the spoken entry

    def test_transcript_is_confirmed_by_default_and_a_no_adds_nothing(self):
        argv = ["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "6", "--mobility", "3", "--no-memory"]
        with mock.patch("builtins.input", return_value="n"):
            code, diaries, t, printed = self.run_cli(argv)
        self.assertEqual(code, 3)
        self.assertEqual(diaries, [], "the question was not asked")
        self.assertIn("not confirmed", printed)
        with mock.patch("builtins.input", return_value="y"):
            code, diaries, t, printed = self.run_cli(argv)
        self.assertEqual(code, 0)
        self.assertIsNotNone(diaries[0].by_date("2026-01-04"))
        with mock.patch("builtins.input", side_effect=EOFError):
            code, diaries, _, _ = self.run_cli(argv)
        self.assertEqual((code, diaries), (3, []), "no terminal means no confirmation")

    def test_audio_needs_date_and_both_scores(self):
        for argv in (["q", "--audio", "x.wav"],
                     ["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "6"],
                     ["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "11", "--mobility", "3"]):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                cli.main(argv)

    def test_existing_date_and_empty_transcript_are_errors(self):
        code, diaries, _, _ = self.run_cli(
            ["q", "--audio", "x.wav", "--audio-date", "2026-01-01", "--pain", "6", "--mobility", "3", "--no-memory", "--accept-transcript"])
        self.assertEqual((code, diaries), (2, []))
        code, diaries, _, _ = self.run_cli(
            ["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "6", "--mobility", "3", "--no-memory", "--accept-transcript"],
            transcript=Transcript("", (), "small.en"))
        self.assertEqual((code, diaries), (2, []))

    def test_whisper_failure_is_reported_not_raised(self):
        with mock.patch.object(cli, "make_llm", return_value=ScriptedLLM([])), \
                mock.patch.object(cli, "transcribe", side_effect=TranscribeError("whisper-cli not on PATH")), \
                mock.patch.object(cli, "load_diary", return_value=tiny_diary()), \
                mock.patch("sys.stdout"), mock.patch("sys.stderr") as err:
            code = cli.main(["q", "--audio", "x.wav", "--audio-date", "2026-01-04", "--pain", "6", "--mobility", "3", "--accept-transcript",
                             "--no-memory", "--no-judge"])
        self.assertEqual(code, 2)
        self.assertIn("whisper-cli not on PATH", "".join(str(c.args[0]) for c in err.write.call_args_list if c.args))


if __name__ == "__main__":
    unittest.main()
