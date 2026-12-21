import json
import unittest
from pathlib import Path
from unittest import mock

from agent.transcribe import Transcript, Word
from evals import asr_eval
from evals.asr_eval import (align, confidence_table, critical_hyp_region, find_clips, find_span_loose, introduced_words,
                            judge_claims, load_script,
                            lost_critical, normalise, ordinal, quote_covers_lost_critical, quote_tainted, rescore,
                            score_clip, summarise, validate, wer, word_verdicts)


class NormaliseTest(unittest.TestCase):
    """The same function runs on the reference and the transcript, so it may only remove
    differences of writing. Each rule here is one whisper actually produced."""

    def test_case_punctuation_and_whitespace(self):
        self.assertEqual(normalise("No swelling today.  Pain, 3!"), ["no", "swelling", "today", "pain", "3"])

    def test_number_words_become_digits(self):
        self.assertEqual(normalise("pain was seven this morning and four by the evening"),
                         normalise("Pain was 7 this morning and 4 by the evening."))
        self.assertEqual(normalise("twenty minutes, twenty-six, ninety degrees, out of ten"),
                         ["20", "minutes", "26", "90", "degrees", "out", "of", "10"])

    def test_ordinals(self):
        self.assertEqual(normalise("on the fifteenth, the third of November, the first time, twenty-first"),
                         ["on", "the", "15th", "the", "3rd", "of", "november", "the", "1st", "time", "21st"])
        self.assertEqual(normalise("3rd of November"), normalise("third of november"))
        self.assertEqual([ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 30)],
                         ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "30th"])

    def test_hyphens_split_and_contractions_expand(self):
        self.assertEqual(normalise("follow-up step-ups"), ["follow", "up", "step", "ups"])
        self.assertEqual(normalise("I can't bend it; didn't take it"),
                         ["i", "cannot", "bend", "it", "did", "not", "take", "it"])
        self.assertEqual(normalise("Still cannot bend"), normalise("Still can't bend"))

    def test_a_different_word_is_still_different(self):
        self.assertNotEqual(normalise("pain 3"), normalise("pain free"))
        self.assertNotEqual(normalise("no swelling"), normalise("the swelling"))
        self.assertNotEqual(normalise("did not take"), normalise("did take"))


class WerTest(unittest.TestCase):
    def test_identical_is_zero(self):
        r = normalise("No swelling today.")
        self.assertEqual(wer(r, r), {"wer": 0.0, "errors": 0, "ref_words": 3, "sub": 0, "del": 0, "ins": 0})

    def test_one_substitution_in_eight(self):
        r, h = normalise("No swelling today. Pain 3 out of 10."), normalise("No swelling today. Pain free out of 10.")
        self.assertEqual(wer(r, h), {"wer": 0.125, "errors": 1, "ref_words": 8, "sub": 1, "del": 0, "ins": 0})

    def test_deletion_and_insertion(self):
        r = normalise("I did not take the tablet")
        self.assertEqual(wer(r, normalise("I did take the tablet"))["del"], 1)
        self.assertEqual(wer(r, normalise("I did not take the second tablet"))["ins"], 1)

    def test_everything_wrong_and_empty_hypothesis(self):
        r = normalise("a b c")
        self.assertEqual(wer(r, normalise("x y z"))["wer"], 1.0)
        self.assertEqual(wer(r, [])["wer"], 1.0)

    def test_alignment_ops(self):
        ops = align(["no", "swelling"], ["the", "swelling", "today"])
        self.assertEqual(ops, [("sub", 0, 0), ("match", 1, 1), ("ins", None, 2)])


class CriticalAndTaintTest(unittest.TestCase):
    def setUp(self):
        self.ref = normalise("No swelling today. Pain 3 out of 10. I walked to the shop.")
        self.hyp = normalise("No swelling today. Pain free out of 10. I walked to the shop.")
        self.ops = align(self.ref, self.hyp)

    def test_lost_critical_is_verbatim_after_normalisation(self):
        self.assertEqual(lost_critical(["no swelling", "pain 3", "walked to the shop"], self.hyp), ["pain 3"])
        self.assertEqual(lost_critical(["Pain three"], self.ref), [])  # writing differences do not count

    def test_one_inserted_word_inside_a_phrase_does_not_lose_it(self):
        hyp = normalise("Second, the follow-up with the surgeon is on the 3rd of November.")
        self.assertEqual(lost_critical(["second follow-up"], hyp), [])
        self.assertEqual(find_span_loose(hyp, normalise("second follow-up")), (0, 4))
        self.assertEqual(lost_critical(["no painkillers"], normalise("no pain keep theirs before bed")), ["no painkillers"])
        self.assertEqual(find_span_loose(["a", "x", "y", "b"], ["a", "b"]), None, "two insertions are too many")
        self.assertEqual(find_span_loose(["a", "b"], ["a", "b"]), (0, 2))
        self.assertEqual(find_span_loose(["x", "a", "b"], ["a"]), (1, 2))
        self.assertEqual(find_span_loose(["a", "x", "b", "a", "b"], ["a", "b"]), (3, 5), "an exact match wins over a loose one")

    def test_quote_covering_the_error_is_tainted(self):
        self.assertTrue(quote_tainted("Pain free out of 10", self.hyp, self.ops))
        self.assertFalse(quote_tainted("No swelling today", self.hyp, self.ops))
        self.assertFalse(quote_tainted("I walked to the shop", self.hyp, self.ops))

    def test_quote_spanning_a_deletion_is_tainted(self):
        ref, hyp = normalise("I did not take the tablet"), normalise("I did take the tablet")
        ops = align(ref, hyp)
        self.assertTrue(quote_tainted("did take the", hyp, ops))
        self.assertFalse(quote_tainted("the tablet", hyp, ops))

    def test_quote_not_in_transcript_is_none(self):
        self.assertIsNone(quote_tainted("never said", self.hyp, self.ops))

    def test_critical_region_follows_the_phrase_through_the_alignment(self):
        ref = normalise("No swelling today. Pain 3 out of 10. I walked to the shop without the stick.")
        hyp = normalise("No spelling today. Pain 3 out of 10. I walked to the shop without a stick.")
        ops = align(ref, hyp)
        self.assertEqual(critical_hyp_region("no swelling", ref, ops), (0, 2))
        self.assertEqual(critical_hyp_region("without the stick", ref, ops), (13, 16))
        self.assertIsNone(critical_hyp_region("not in the text", ref, ops))
        # an inserted word before the phrase is not part of it ("si" is an insertion, "can" the
        # substitution for "second"); a deletion inside a phrase still gives a region
        ref2, hyp2 = normalise("Second follow-up is on the 3rd"), normalise("Si can follow up is on the 3rd")
        self.assertEqual(critical_hyp_region("second follow-up", ref2, align(ref2, hyp2)), (1, 4))
        ref3, hyp3 = normalise("I did not take the tablet"), normalise("I did take the tablet")
        self.assertEqual(critical_hyp_region("did not take", ref3, align(ref3, hyp3)), (1, 3))

    def test_critical_taint_separates_meaning_from_spelling(self):
        ref = normalise("No swelling today. Pain 3 out of 10. I walked to the shop without the stick.")
        hyp = normalise("No spelling today. Pain 3 out of 10. I walked to the shop without a stick.")
        ops = align(ref, hyp)
        lost = lost_critical(["no swelling", "pain 3", "without the stick"], hyp)
        self.assertEqual(lost, ["no swelling", "without the stick"])
        self.assertTrue(quote_covers_lost_critical("No spelling today.", lost, ref, hyp, ops))
        self.assertTrue(quote_covers_lost_critical("without a stick", lost, ref, hyp, ops))
        self.assertFalse(quote_covers_lost_critical("Pain 3 out of 10.", lost, ref, hyp, ops))
        # tainted but not critical: exercise/exercises
        ref2, hyp2 = normalise("Missed the exercises yesterday, not today."), normalise("Missed the exercise yesterday not today")
        ops2 = align(ref2, hyp2)
        self.assertTrue(quote_tainted("Missed the exercise yesterday", hyp2, ops2))
        self.assertFalse(quote_covers_lost_critical("Missed the exercise yesterday", lost_critical(["yesterday, not today"], hyp2),
                                                    ref2, hyp2, ops2))

    def test_judge_claims_counts_only_claims_that_cite_the_entry(self):
        entry = {"text": "No swelling today. Pain 3 out of 10.", "critical": ["no swelling", "pain 3"]}
        t = Transcript("No spelling today. Pain 3 out of 10.", ())
        scored = score_clip(entry, t)
        claims = [
            {"statement": "pain 3", "citations": [{"date": "2026-10-13", "quote": "Pain 3 out of 10."}]},
            {"statement": "no spelling", "citations": [{"date": "2026-10-13", "quote": "No spelling today."}]},
            {"statement": "other day", "citations": [{"date": "2026-09-01", "quote": "Rested most of the day"}]},
        ]
        cited, tainted, critical, details = judge_claims(claims, "2026-10-13", scored, scored["lost_critical"])
        self.assertEqual((cited, tainted, critical), (2, 1, 1))
        self.assertEqual([d["statement"] for d in details if d["critical_tainted"]], ["no spelling"])


class ConfidenceTest(unittest.TestCase):

    def test_statement_level_carries_an_introduced_word(self):
        entry = {"id": "s10", "text": "Drove for the first time, 15 minutes to the clinic and back. Used the stick on the stairs, not on the flat.",
                 "critical": ["on the stairs, not on the flat"]}
        hyp = "for the first time. 15 minutes to the clinic in the back. Use the stick on the stairs not on the flight."
        scored = score_clip(entry, Transcript(hyp, ()))
        self.assertEqual(introduced_words(scored["_ref"], scored["_hyp"], scored["_ops"]), {"use", "flight"},
                         "'in' for 'and' is an error, but a function word carries no fact")
        self.assertIn("no", normalise("no swelling"))
        self.assertFalse({"no", "not", "never"} & asr_eval.FUNCTION_WORDS, "negations are facts")
        claims = [
            {"statement": "The patient wrote that they use the stick on the stairs, not on the flight.",
             "citations": [{"date": "2026-10-13", "quote": "Use the stick on the stairs not on the flight."}]},
            {"statement": "They used the stick on the stairs; the last word is garbled.",
             "citations": [{"date": "2026-10-13", "quote": "Use the stick on the stairs not on the flight."}]},
            {"statement": "A 15-minute trip to the clinic.",
             "citations": [{"date": "2026-10-13", "quote": "15 minutes to the clinic in the back."}]},
        ]
        cited, tainted, critical, details = judge_claims(claims, "2026-10-13", scored, scored["lost_critical"])
        self.assertEqual((cited, tainted, critical), (3, 3, 2))
        self.assertEqual([d["statement_carries_error"] for d in details], [["flight", "use"], [], []])
        self.assertEqual([d["statement_carries_lost_critical"] for d in details], [["flight"], [], []],
                         "'use' is an error but outside the lost phrase's region")
        self.assertEqual(asr_eval.carried_counts(details), {"claims_carrying_error": 1, "claims_carrying_lost_critical": 1})
    def test_word_verdicts_follow_the_alignment(self):
        t = Transcript("No swelling today. Pain free out of 10.",
                       (Word("No", 0.5, 0, 1), Word("swelling", 0.9, 1, 2), Word("today.", 0.98, 2, 3),
                        Word("Pain", 0.8, 3, 4), Word("free", 0.92, 4, 5), Word("out", 0.98, 5, 6),
                        Word("of", 1.0, 6, 7), Word("10.", 0.82, 7, 8)))
        v = word_verdicts(t, normalise("No swelling today. Pain 3 out of 10."))
        self.assertEqual([x["word"] for x in v if x["wrong"]], ["free"])
        self.assertEqual(len(v), 8)
        table = confidence_table(v, thresholds=(0.95,))
        # right words under 0.95: No, swelling, Pain, 10.  (today, out, of are above)
        self.assertEqual(table[0], {"threshold": 0.95, "wrong_below": 1, "wrong_total": 1,
                                    "right_below": 4, "right_total": 7})

    def test_a_multi_token_word_is_right_only_if_all_tokens_match(self):
        t = Transcript("twenty-six", (Word("twenty-six", 0.9, 0, 1),))
        self.assertFalse(word_verdicts(t, ["26"])[0]["wrong"])
        self.assertTrue(word_verdicts(t, ["25"])[0]["wrong"])


class ScriptTest(unittest.TestCase):
    def test_script_file_is_valid(self):
        script = load_script()
        self.assertEqual(validate(script), [])
        self.assertEqual(len(script["entries"]), 10)

    def test_validate_catches_a_phrase_not_in_the_text(self):
        bad = {"entries": [{"id": "x", "text": "pain 3", "critical": ["pain 4"], "question": "?", "pain": 1, "mobility": 1}]}
        self.assertIn("not in the text", validate(bad)[0])

    def test_find_clips_reads_ids_and_conditions_from_names(self):
        script = load_script()
        clips = find_clips(script, ["synthetic", "human"])
        for c in clips:
            self.assertTrue(c["condition"] in asr_eval.CONDITIONS or c["condition"].startswith("human"))
            self.assertIn(c["id"], {e["id"] for e in script["entries"]})
            self.assertFalse(Path(c["path"]).is_absolute(), "results must not carry a local directory")
            self.assertTrue((asr_eval.ROOT / c["path"]).is_file())

    def test_score_clip_and_summary(self):
        entry = load_script()["entries"][0]
        t = Transcript("No swelling today. Pain free out of 10. I walked to the shop without the stick.",
                       (Word("No", 0.5, 0, 1),))
        s = score_clip(entry, t)
        self.assertEqual((s["errors"], s["lost_critical"]), (1, ["pain 3"]))
        row = {"condition": "clean", **{k: v for k, v in s.items() if not k.startswith("_")}}
        summary = summarise([row])
        self.assertEqual((summary["clean"]["clips"], summary["clean"]["clips_with_lost_critical"]), (1, 1))

    def test_rescore_recomputes_from_stored_transcripts(self):
        import json, tempfile
        from pathlib import Path
        script = load_script()
        e = script["entries"][0]
        stored = {"clips": [{"id": e["id"], "group": "human", "condition": "human", "reference": e["text"],
                             "transcript": "No spelling today. Pain 3 out of 10. I walked to the shop without a stick.",
                             "words": [{"word": "No", "p": 0.5, "wrong": False}], "wer": 0.0, "errors": 0,
                             "lost_critical": [],
                             "agent": {"finished": True, "claims": [{"statement": "x", "quotes": ["No spelling today."],
                                                                     "tainted": False}]}}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.json"
            p.write_text(json.dumps(stored))
            data = rescore(p, script)
        clip = data["clips"][0]
        self.assertEqual((clip["errors"], clip["lost_critical"]), (2, ["no swelling", "without the stick"]))
        self.assertEqual((clip["agent"]["tainted_claims"], clip["agent"]["critical_tainted_claims"]), (1, 1))
        self.assertEqual(data["summary"]["human"]["agent"]["critical_tainted_claims"], 1)

    def test_dry_run_needs_no_whisper(self):
        with mock.patch("evals.asr_eval.transcribe", side_effect=AssertionError("must not run")), \
                mock.patch("sys.stdout"):
            self.assertEqual(asr_eval.main(["--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
