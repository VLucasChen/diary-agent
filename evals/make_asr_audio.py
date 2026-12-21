"""Make the audio clips for the speech-input evaluation.

  python -m evals.make_asr_audio                 synthetic clips: 10 texts x 4 conditions
  python -m evals.make_asr_audio --convert-human  convert recordings in evals/audio/human/raw

Synthetic clips are macOS text-to-speech (`say`) read from evals/asr_script.json, then
degraded with ffmpeg so the same sentence exists in four conditions:

  clean   the TTS output as is, 16 kHz mono
  noise   brown noise mixed in (a fan or traffic, roughly)
  fast    1.35x speed, pitch unchanged
  phone   300-3400 Hz band, compressed, resampled through 8 kHz (a phone line)

The point of the matrix is control: when a word is lost, the other three clips of the same
sentence say whether the condition or the sentence is to blame. TTS speaks too well to stand
in for a patient, so these clips are reported as synthetic and never as human speech; the
human clips (recorded by a person reading the same texts) are the other half of the data.

Human recordings go in evals/audio/human/raw/<id>.<any format ffmpeg reads>, or <id>_<take>
(s01_b) for a later reading of the same sentence; --convert-human writes
evals/audio/human/<stem>.flac at 16 kHz mono, which is what whisper.cpp expects. That folder
is git-ignored: recordings are a person's voice and stay on the machine that made them.

Needs macOS (`say`, `afconvert`) and ffmpeg on PATH. Output is FLAC: lossless, about half
the size of WAV, and whisper.cpp reads it directly.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "asr_script.json"
AUDIO = ROOT / "audio"
VOICE = "Daniel"  # en_GB; the diary says "flat" and "physio"

CONDITIONS = {
    "clean": [],
    "noise": ["-filter_complex",
              "anoisesrc=d=60:c=brown:a=0.08[n];[0:a][n]amix=inputs=2:duration=first:normalize=0"],
    "fast": ["-filter:a", "atempo=1.35"],
    "phone": ["-af", "highpass=f=300,lowpass=f=3400,acompressor,aresample=8000,aresample=16000"],
}
TO_16K_MONO = ["-ac", "1", "-ar", "16000", "-sample_fmt", "s16"]


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def need(*tools: str) -> None:
    missing = [t for t in tools if shutil.which(t) is None]
    if missing:
        sys.exit(f"missing on PATH: {', '.join(missing)}")


def tts_wav(text: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "t.aiff"
        run(["say", "-v", VOICE, "-o", str(aiff), text])
        run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(out)])


def degrade(src: Path, condition: str, out: Path) -> None:
    run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *CONDITIONS[condition], *TO_16K_MONO,
         "-c:a", "flac", str(out)])


def make_synthetic() -> int:
    need("say", "afconvert", "ffmpeg")
    entries = json.loads(SCRIPT.read_text(encoding="utf-8"))["entries"]
    out_dir = AUDIO / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    made = 0
    with tempfile.TemporaryDirectory() as tmp:
        for e in entries:
            wav = Path(tmp) / f"{e['id']}.wav"
            tts_wav(e["text"], wav)
            for cond in CONDITIONS:
                degrade(wav, cond, out_dir / f"{e['id']}_{cond}.flac")
                made += 1
    print(f"wrote {made} clips to {out_dir}")
    return 0


def convert_human() -> int:
    need("ffmpeg")
    raw = AUDIO / "human" / "raw"
    if not raw.is_dir():
        sys.exit(f"no recordings: put them in {raw} as <id>.m4a (or any format ffmpeg reads)")
    ids = {e["id"] for e in json.loads(SCRIPT.read_text(encoding="utf-8"))["entries"]}
    made = 0
    for src in sorted(raw.iterdir()):
        stem = src.stem.lower()  # phones capitalise file names
        if src.name.startswith(".") or stem.split("_")[0] not in ids:
            print(f"skipping {src.name}: not an id in asr_script.json", file=sys.stderr)
            continue
        degrade(src, "clean", AUDIO / "human" / f"{stem}.flac")
        made += 1
    print(f"converted {made} recordings to {AUDIO / 'human'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--convert-human", action="store_true")
    args = ap.parse_args(argv)
    return convert_human() if args.convert_human else make_synthetic()


if __name__ == "__main__":
    raise SystemExit(main())
