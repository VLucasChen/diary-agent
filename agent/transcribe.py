"""Speech to text with whisper.cpp, run as a local process.

The agent reads text. A spoken diary entry has to become text first, and that step can be
wrong in ways the rest of the pipeline cannot see: the verifier proves a quote is in the
transcript, not that the transcript is what was said. So this module returns more than a
string: every word carries the probability whisper.cpp assigned it, and the caller decides
what to do with low-confidence words (evals/asr_eval.py measures whether they are the
wrong ones).

Whisper runs on this machine; the audio never leaves it. That needs the `whisper-cli`
binary (brew install whisper.cpp) and a model file (ggml-*.bin), named by
DIARY_AGENT_WHISPER_MODEL. Nothing else in the project depends on either.

    from agent.transcribe import transcribe
    t = transcribe("entry.wav")
    t.text                      # " No swelling today. Pain free out of 10. ..."
    [w for w in t.words if w.p < 0.5]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

MODEL_ENV = "DIARY_AGENT_WHISPER_MODEL"
BIN_ENV = "DIARY_AGENT_WHISPER_BIN"
DEFAULT_BIN = "whisper-cli"
# whisper-cli's own decoder: flac, mp3, ogg, wav. Anything else must be converted first
# (ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav).
AUDIO_SUFFIXES = (".flac", ".mp3", ".ogg", ".wav")
PUNCTUATION = set(",.;:!?\"'()-")


class TranscribeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Word:
    text: str       # as written by whisper, leading space removed
    p: float        # the lowest token probability in the word: a word is as sure as its weakest piece
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class Transcript:
    text: str
    words: tuple[Word, ...] = field(default_factory=tuple)
    model: str = ""

    def low_confidence(self, threshold: float) -> list[Word]:
        return [w for w in self.words if w.p < threshold]


def _config(model: str | None, binary: str | None) -> tuple[str, str]:
    model = model or os.environ.get(MODEL_ENV, "")
    if not model:
        raise TranscribeError(f"set {MODEL_ENV} to a whisper.cpp model file (ggml-*.bin)")
    if not Path(model).is_file():
        raise TranscribeError(f"whisper model not found: {model}")
    binary = binary or os.environ.get(BIN_ENV, DEFAULT_BIN)
    if shutil.which(binary) is None:
        raise TranscribeError(f"{binary} not on PATH; install whisper.cpp (brew install whisper.cpp)")
    return model, binary


def configured(model: str | None = None, binary: str | None = None) -> str | None:
    """None if transcription can run here, else what is missing (for a health check)."""
    try:
        _config(model, binary)
        return None
    except TranscribeError as exc:
        return str(exc)


def words_from_tokens(tokens: list[dict]) -> list[Word]:
    """Group whisper's sub-word tokens into words.

    A token that starts with a space begins a new word; the rest continue the current one
    ("3" + "rd" -> "3rd", " step" + "-" + "ups" -> "step-ups"). Special tokens ([_BEG_],
    [_TT_...]) are skipped. Punctuation tokens stay in the word's text but do not set its
    probability: a doubtful comma is not a doubtful word.
    """
    words: list[Word] = []
    cur_text, cur_p, cur_start, cur_end, cur_has_word = "", 1.0, 0, 0, False
    for tok in tokens:
        text = tok.get("text", "")
        if not text or (text.startswith("[") and text.endswith("]")):
            continue
        is_punct = all(ch in PUNCTUATION for ch in text.strip())
        p = float(tok.get("p", 0.0))
        offsets = tok.get("offsets", {})
        if text.startswith(" ") or not cur_text:
            if cur_has_word:
                words.append(Word(cur_text, cur_p, cur_start, cur_end))
            cur_text, cur_p, cur_has_word = text.strip(), (1.0 if is_punct else p), not is_punct
            cur_start = int(offsets.get("from", 0))
        else:
            cur_text += text.strip()
            if not is_punct:
                cur_p = min(cur_p, p)
                cur_has_word = True
        cur_end = int(offsets.get("to", cur_end))
    if cur_has_word:
        words.append(Word(cur_text, cur_p, cur_start, cur_end))
    return words


def parse_output(data: dict, model: str = "") -> Transcript:
    """Build a Transcript from whisper-cli's --output-json-full file."""
    segments = data.get("transcription") or []
    text = "".join(s.get("text", "") for s in segments).strip()
    words: list[Word] = []
    for s in segments:
        words.extend(words_from_tokens(s.get("tokens") or []))
    return Transcript(text, tuple(words), model or (data.get("model") or {}).get("type", ""))


def transcribe(path: str | Path, model: str | None = None, binary: str | None = None,
               language: str = "en", timeout: float = 300.0) -> Transcript:
    """Run whisper.cpp on one audio file. Raises TranscribeError, never returns a partial result."""
    path = Path(path)
    if not path.is_file():
        raise TranscribeError(f"audio file not found: {path}")
    if path.suffix.lower() not in AUDIO_SUFFIXES:
        raise TranscribeError(f"{path.suffix} is not a format whisper-cli reads ({', '.join(AUDIO_SUFFIXES)}); "
                              "convert it first, e.g. ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav")
    model, binary = _config(model, binary)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        cmd = [binary, "-m", model, "-f", str(path), "-l", language,
               "--no-prints", "--output-json-full", "--output-file", str(out)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise TranscribeError(f"whisper-cli took longer than {timeout:.0f}s on {path.name}") from exc
        if proc.returncode != 0:
            raise TranscribeError(f"whisper-cli failed ({proc.returncode}): {proc.stderr.strip()[-300:]}")
        json_path = out.with_suffix(".json")
        if not json_path.is_file():
            raise TranscribeError(f"whisper-cli produced no output for {path.name}: {proc.stderr.strip()[-300:]}")
        data = json.loads(json_path.read_text(encoding="utf-8"))
    return parse_output(data, model=Path(model).name)
