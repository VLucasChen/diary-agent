import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.transcribe import Transcript, Word
from evals import asr_reference
from evals.asr_reference import read_corpus, sample, score, summarise, tokens


def make_corpus(root: Path) -> None:
    """Two speakers, one chapter each, as LibriSpeech lays them out."""
    for spk, ch, lines in (("1089", "134686", ["HE HOPED THERE WOULD BE STEW FOR DINNER", "MISTER QUILTER IS THE APOSTLE"]),
                           ("1221", "135766", ["THE TWENTY SIX MEN WENT HOME"])):
        d = root / spk / ch
        d.mkdir(parents=True)
        trans = []
        for i, text in enumerate(lines):
            utt = f"{spk}-{ch}-{i:04d}"
            (d / f"{utt}.flac").write_bytes(b"fLaC")
            trans.append(f"{utt} {text}")
        (d / f"{spk}-{ch}.trans.txt").write_text("\n".join(trans) + "\n")


class CorpusTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_corpus(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_corpus_pairs_each_line_with_its_flac(self):
        utts = read_corpus(self.root)
        self.assertEqual([u["id"] for u in utts], ["1089-134686-0000", "1089-134686-0001", "1221-135766-0000"])
        self.assertEqual(utts[2]["speaker"], "1221")
        self.assertEqual(utts[2]["text"], "THE TWENTY SIX MEN WENT HOME")
        self.assertTrue(utts[0]["path"].endswith("1089-134686-0000.flac"))

    def test_read_corpus_skips_a_line_without_audio(self):
        (self.root / "1089" / "134686" / "1089-134686-0001.flac").unlink()
        self.assertEqual(len(read_corpus(self.root)), 2)

    def test_sample_is_reproducible_and_sorted(self):
        utts = read_corpus(self.root)
        a = sample(utts, 2, seed=7)
        b = sample(utts, 2, seed=7)
        self.assertEqual([u["id"] for u in a], [u["id"] for u in b])
        self.assertEqual([u["id"] for u in a], sorted(u["id"] for u in a))
        self.assertEqual(len(sample(utts, 10, seed=7)), 3, "n beyond the corpus returns the whole corpus")

    def test_dry_run_lists_without_transcribing(self):
        with mock.patch("evals.asr_reference.transcribe", side_effect=AssertionError("must not run")):
            self.assertEqual(asr_reference.main(["--root", str(self.root), "--n", "2", "--dry-run"]), 0)

    def test_missing_root_is_an_error(self):
        self.assertEqual(asr_reference.main(["--root", str(self.root / "nope"), "--dry-run"]), 1)


class ScoreTest(unittest.TestCase):
    def test_titles_are_written_as_the_corpus_writes_them(self):
        self.assertEqual(tokens("Mr. Quilter and Dr. Smith"), ["mister", "quilter", "and", "doctor", "smith"])
        self.assertEqual(tokens("MISTER QUILTER"), ["mister", "quilter"])

    def test_score_uses_the_shared_normalisation(self):
        utt = {"id": "x-0-0", "speaker": "x", "path": "x.flac", "text": "THE TWENTY SIX MEN WENT HOME"}
        t = Transcript("The 26 men went home.", (Word("The", 0.9, 0, 1), Word("26", 0.8, 1, 2), Word("men", 0.9, 2, 3),
                                                  Word("went", 0.9, 3, 4), Word("home", 0.9, 4, 5), Word(".", 0.5, 5, 5)), "m")
        r = score(utt, t)
        self.assertEqual(r["errors"], 0)
        self.assertEqual(r["ref_words"], 5, "twenty six is one token, 26")
        self.assertEqual(len(r["words"]), 5, "the full stop is not a word")
        self.assertFalse(any(w["wrong"] for w in r["words"]))

    def test_title_in_a_whisper_word_is_right_not_wrong(self):
        utt = {"id": "x", "speaker": "x", "path": "x", "text": "MISTER QUILTER"}
        t = Transcript("Mr. Quilter", (Word("Mr.", 0.9, 0, 1), Word("Quilter", 0.9, 1, 2)), "m")
        r = score(utt, t)
        self.assertEqual(r["errors"], 0)
        self.assertEqual([w["wrong"] for w in r["words"]], [False, False])

    def test_summarise_reports_corpus_and_mean_wer_separately(self):
        rows = [
            {"speaker": "a", "wer": 0.5, "errors": 1, "ref_words": 2, "sub": 1, "del": 0, "ins": 0, "words": [{"word": "x", "p": 0.2, "wrong": True}]},
            {"speaker": "b", "wer": 0.0, "errors": 0, "ref_words": 18, "sub": 0, "del": 0, "ins": 0, "words": [{"word": "y", "p": 0.9, "wrong": False}]},
        ]
        s = summarise(rows)
        self.assertEqual(s["corpus_wer"], 0.05)            # 1 / 20
        self.assertEqual(s["mean_utterance_wer"], 0.25)    # (0.5 + 0) / 2
        self.assertEqual(s["utterances_with_errors"], 1)
        self.assertEqual(s["speakers"], 2)
        self.assertEqual(s["confidence"][1], {"threshold": 0.5, "wrong_below": 1, "wrong_total": 1, "right_below": 0, "right_total": 1})


if __name__ == "__main__":
    unittest.main()
