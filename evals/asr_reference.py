"""A native-speaker reference for the speech evaluation: whisper.cpp on LibriSpeech test-clean.

  python -m evals.asr_reference --root ~/datasets/librispeech/LibriSpeech/test-clean --dry-run
  python -m evals.asr_reference --root ... --model ~/whisper-models/ggml-small.en.bin \\
                                --out results/summaries/asr-librispeech-small.json

The human half of evals/asr_eval.py is one non-native speaker. Nobody else was available to
read the script, so this is the nearest thing to a second speaker that can be had without one:
a sample of LibriSpeech test-clean (public-domain audiobooks read by mostly native speakers,
with the exact text they read; CC BY 4.0), transcribed on the same machine with the same model
and scored by the same functions. It answers "what does this model do to a native speaker
reading English" with a number from this setup rather than from the paper.

It is a reference point, not a control: the sentences differ from the diary script, the
microphones are studio-grade rather than a phone, and audiobook prose has no "pain 3 out of
10". The two numbers it should be read against are the TTS rows (also clean, also read) and
the human rows (same model, same scorer).

The corpus is not in the repository (346 MB). Download and unpack it once:

  mkdir -p ~/datasets/librispeech && cd ~/datasets/librispeech
  curl -LO https://www.openslr.org/resources/12/test-clean.tar.gz && tar xzf test-clean.tar.gz

The sample is drawn with a fixed seed from the utterance ids sorted, so the same --n and
--seed pick the same utterances on any machine. Scoring is asr_eval.normalise + wer, so a
difference of writing (numbers, hyphens, case) is not an error; LibriSpeech spells out
"mister" and "doctor", so those three titles are mapped before comparing. Anything else that
whisper writes differently from the corpus (British spellings, "okay" vs "ok") counts as an
error, which makes this number slightly pessimistic, as plain WER on LibriSpeech always is.

Both the corpus-level WER (all errors over all reference words, the figure papers report) and
the mean of per-utterance WERs (what the diary evaluation reports, where every clip is one
entry) are written, since they differ when utterance lengths differ.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

from agent.transcribe import Transcript, TranscribeError, transcribe
from evals.asr_eval import ROOT, confidence_table, normalise, wer, word_verdicts

TITLES = {"mr": "mister", "mrs": "missus", "dr": "doctor"}
DEFAULT_N = 100
DEFAULT_SEED = 2026


def read_corpus(root: Path) -> list[dict]:
    """Every utterance under root: {id, speaker, path, text}, sorted by id.
    LibriSpeech keeps one <speaker>-<chapter>.trans.txt per chapter folder, one utterance a line."""
    utts = []
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            utt_id, _, text = line.partition(" ")
            flac = trans.parent / f"{utt_id}.flac"
            if flac.is_file():
                utts.append({"id": utt_id, "speaker": utt_id.split("-")[0], "path": str(flac), "text": text})
    return sorted(utts, key=lambda u: u["id"])


def sample(utts: list[dict], n: int, seed: int) -> list[dict]:
    """A reproducible sample: the same n and seed give the same ids from the same corpus."""
    if n >= len(utts):
        return list(utts)
    return sorted(random.Random(seed).sample(utts, n), key=lambda u: u["id"])


def tokens(text: str) -> list[str]:
    return [TITLES.get(w, w) for w in normalise(text)]


def score(utt: dict, transcript: Transcript) -> dict:
    ref, hyp = tokens(utt["text"]), tokens(transcript.text)
    scored = wer(ref, hyp)
    # word_verdicts normalises each whisper word itself; give it the title words already mapped
    words = tuple(replace(w, text=TITLES[normalise(w.text)[0]]) if normalise(w.text)[:1] and normalise(w.text)[0] in TITLES
                  and len(normalise(w.text)) == 1 else w for w in transcript.words)
    verdicts = word_verdicts(replace(transcript, words=words), ref)
    return {"id": utt["id"], "speaker": utt["speaker"], "reference": utt["text"],
            "transcript": transcript.text, **scored, "words": verdicts}


def summarise(rows: list[dict]) -> dict:
    errors = sum(r["errors"] for r in rows)
    ref_words = sum(r["ref_words"] for r in rows)
    verdicts = [v for r in rows for v in r["words"]]
    return {
        "utterances": len(rows),
        "speakers": len({r["speaker"] for r in rows}),
        "ref_words": ref_words,
        "errors": errors,
        "corpus_wer": round(errors / ref_words, 4) if ref_words else None,
        "mean_utterance_wer": round(sum(r["wer"] for r in rows) / len(rows), 4) if rows else None,
        "utterances_with_errors": sum(1 for r in rows if r["errors"]),
        "sub": sum(r["sub"] for r in rows), "del": sum(r["del"] for r in rows), "ins": sum(r["ins"] for r in rows),
        "confidence": confidence_table(verdicts),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="the LibriSpeech/test-clean folder")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help=f"utterances to sample (default {DEFAULT_N})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--model", metavar="GGML", help="whisper.cpp model file; default is $DIARY_AGENT_WHISPER_MODEL")
    ap.add_argument("--out", help="results file (default results/summaries/asr-librispeech-<model>.json)")
    ap.add_argument("--dry-run", action="store_true", help="list the sample; no whisper")
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"error: {root} is not a folder; see the docstring for the download", file=sys.stderr)
        return 1
    corpus = read_corpus(root)
    if not corpus:
        print(f"error: no *.trans.txt with matching .flac files under {root}", file=sys.stderr)
        return 1
    utts = sample(corpus, args.n, args.seed)
    words = sum(len(tokens(u["text"])) for u in utts)
    print(f"{len(corpus)} utterances in the corpus; sampled {len(utts)} from "
          f"{len({u['speaker'] for u in utts})} speakers, {words} reference words (seed {args.seed})")
    if args.dry_run:
        for u in utts[:5]:
            print(f"  {u['id']}  {u['text'][:70]}")
        return 0

    rows = []
    t0 = time.time()
    for i, utt in enumerate(utts, 1):
        try:
            t = transcribe(utt["path"], model=args.model)
        except TranscribeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        rows.append(score(utt, t))
        if i % 10 == 0 or i == len(utts):
            done = summarise(rows)
            print(f"{i}/{len(utts)}  corpus WER so far {done['corpus_wer']:.3f}  ({time.time() - t0:.0f}s)")

    summary = summarise(rows)
    out = Path(args.out) if args.out else ROOT / "results" / "summaries" / (
        "asr-librispeech-" + Path(t.model).stem.replace("ggml-", "").replace(".en", "") + ".json")
    data = {"dataset": "LibriSpeech test-clean", "root": root.name, "model": t.model, "date": time.strftime("%Y-%m-%d"),
            "n": len(utts), "seed": args.seed, "seconds": round(time.time() - t0),
            "summary": summary, "utterances": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    s = summary
    print(f"\n{s['utterances']} utterances, {s['speakers']} speakers, {s['ref_words']} words: "
          f"corpus WER {s['corpus_wer']:.3f}, mean utterance WER {s['mean_utterance_wer']:.3f}, "
          f"{s['utterances_with_errors']} utterances with any error "
          f"(sub {s['sub']}, del {s['del']}, ins {s['ins']})")
    for c in s["confidence"]:
        print(f"  p < {c['threshold']}: wrong {c['wrong_below']}/{c['wrong_total']}  right {c['right_below']}/{c['right_total']}")
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
