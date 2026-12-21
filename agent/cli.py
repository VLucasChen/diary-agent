"""Ask one question from the command line (needs GEMINI_API_KEY or ANTHROPIC_API_KEY)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable
from pathlib import Path

from .agent import run_agent
from .corpus import Diary, Entry, load_diary
from .embeddings import EmbeddingError, live_embedder
from .judge import check_lines
from .llm import LLMError, make_llm
from .memory import MemoryStore
from .session import Session
from .retrieval import RETRIEVERS
from .review import review, terminal_ask, terminal_confirm
from .trace import format_trace
from .transcribe import TranscribeError, transcribe

LOW_CONFIDENCE = 0.5  # words whisper gave less than this are listed, not hidden

DEFAULT_DIARY = Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"


class TranscriptRejected(Exception):
    """The speaker did not confirm the transcript; nothing was added."""


def confirm_transcript(_text: str) -> bool:
    try:
        return input("Is that what was said? Use it as the entry [y/N]: ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def add_spoken_entry(diary: Diary, audio: str, date: str, pain: int, mobility: int,
                     confirm: Callable[[str], bool] | None = confirm_transcript) -> Diary:
    """Transcribe one audio file and return a diary with it as the entry for `date`.

    The transcript is printed first, with any low-confidence words, and then the speaker is
    asked to confirm it, because from here on the pipeline treats it as what the patient
    wrote: the verifier will prove quotes come from this text, not that this text is what was
    said, and nothing automatic found in the evaluation separates the wrong words (see the
    README). `confirm` is the question; None skips it (--accept-transcript). A declined
    transcript raises TranscriptRejected. The diary file on disk is not changed.
    """
    if diary.by_date(date) is not None:
        raise ValueError(f"the diary already has an entry for {date}")
    t = transcribe(audio)
    if not t.text:
        raise ValueError(f"whisper heard no words in {audio}")
    print(f"TRANSCRIBED ({t.model}) as the entry for {date}, pain {pain}, mobility {mobility}:")
    print(f"  \"{t.text}\"")
    low = t.low_confidence(LOW_CONFIDENCE)
    if low:
        print(f"  low-confidence words (p < {LOW_CONFIDENCE}): "
              + ", ".join(f"{w.text} ({w.p:.2f})" for w in low))
    print("  Quotes below can only be as right as this text.")
    if confirm is not None and not confirm(t.text):
        raise TranscriptRejected("transcript not confirmed; nothing was added and the question was not asked")
    print()
    return Diary(diary.patient_id, diary.entries + (Entry(date, pain, mobility, t.text),))


def print_result(r, show_attention: bool = True) -> None:
    """Print an answer the way the command line shows it."""
    if show_attention and r.attention:
        print("NEEDS CLINICIAN ATTENTION (found by code, shown verbatim):")
        for a in r.attention:
            print(f"  {a['date']}: {a['text']}")
        print()
    if not r.finished:
        print("The model did not submit an answer (it hit the step limit or stopped early).")
    for c in r.claims:
        print(f"- {c['statement']}")
        for cit in c["citations"]:
            print(f"    [{cit['date']}] \"{cit['quote']}\"")
        for line in check_lines(c):
            print(f"    {line}")
    if r.dropped:
        print(f"\n{len(r.dropped)} claim(s) dropped for failing verification:")
        for d in r.dropped:
            print(f"  x {d.get('statement', '?')}  ({d['reason']})")
    for m in r.metrics:
        print(f"\npain {m['first_pain']} -> {m['last_pain']} (mean {m['mean_pain']}) "
              f"over {m['entries']} entries, {m['start_date']} to {m['end_date']}")
    for c in r.comparisons:
        a, b = c["first_period"], c["second_period"]
        print(f"\nmean pain {a['mean_pain']} ({a['start_date']} to {a['end_date']}) -> "
              f"{b['mean_pain']} ({b['start_date']} to {b['end_date']}), change {c['pain_diff']:+}; "
              f"mean mobility {a['mean_mobility']} -> {b['mean_mobility']}, change {c['mobility_diff']:+}")
    if r.note:
        print(f"\nnote: {r.note}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ask a question about a recovery diary.")
    ap.add_argument("question")
    ap.add_argument("--diary", default=str(DEFAULT_DIARY))
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--trace", action="store_true", help="print every step and tool call")
    ap.add_argument("--retriever", choices=RETRIEVERS,
                    default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    ap.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True,
                    help="a second model call checks each verified claim's quotes against its statement; on by "
                         "default, --no-judge skips it (cheaper, and the claims are then unchecked for support)")
    ap.add_argument("--repair", action=argparse.BooleanOptionalAction, default=True,
                    help="when a code check drops or marks a claim, give the model one turn to cite the entry it "
                         "relied on or reword; on by default")
    ap.add_argument("--review", metavar="SAVE_PATH",
                    help="approve or reject each claim, then save the signed-off report here")
    ap.add_argument("--reviewer", default=os.environ.get("DIARY_AGENT_REVIEWER", ""),
                    help="name recorded on the report (required with --review)")
    ap.add_argument("--memory", default=str(DEFAULT_DIARY.parent.parent / "reports" / "memory.json"),
                    help="earlier reviewers' decisions, recalled as hints and recorded on release")
    ap.add_argument("--no-memory", action="store_true", help="neither recall nor record")
    ap.add_argument("--audio", metavar="FILE",
                    help="a spoken entry (wav/flac/mp3/ogg): transcribe it with whisper.cpp and add it to the diary "
                         "for this run as the entry for --audio-date, then answer the question")
    ap.add_argument("--audio-date", metavar="YYYY-MM-DD", help="date of the spoken entry")
    ap.add_argument("--pain", type=int, help="pain score 0-10 logged with the spoken entry")
    ap.add_argument("--mobility", type=int, help="mobility score 0-10 logged with the spoken entry")
    ap.add_argument("--accept-transcript", action="store_true",
                    help="do not ask the speaker to confirm the transcript (for scripts; the default asks)")
    args = ap.parse_args(argv)
    if args.review and not args.reviewer.strip():
        ap.error("--review needs --reviewer NAME (or DIARY_AGENT_REVIEWER)")
    if args.audio and (not args.audio_date or args.pain is None or args.mobility is None):
        ap.error("--audio needs --audio-date, --pain and --mobility (the scores are logged, not transcribed)")
    if args.audio and not all(0 <= s <= 10 for s in (args.pain, args.mobility)):
        ap.error("--pain and --mobility are 0 to 10")

    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diary = load_diary(args.diary)
    if args.audio:
        try:
            diary = add_spoken_entry(diary, args.audio, args.audio_date, args.pain, args.mobility,
                                     confirm=None if args.accept_transcript else confirm_transcript)
        except TranscriptRejected as exc:
            print(str(exc))
            return 3
        except (TranscribeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    memory = None if args.no_memory else MemoryStore(args.memory)
    notes = memory.recall(args.question, diary.patient_id) if memory else []
    session = Session(diary, llm, max_steps=args.max_steps, retriever=args.retriever, embedder=embedder,
                      judge=llm if args.judge else None, memory_notes=notes, repair=args.repair)
    r = session.ask(args.question)
    if notes:
        print("FROM EARLIER SESSIONS (reviewer decisions, not evidence):")
        for n in notes:
            print(f"  - {n}")
        print()

    print_result(r)
    if args.trace:
        print("\ntrace:\n" + format_trace(r.trace))
    print(f"\n{r.steps} steps, {r.tool_calls} tool calls, "
          f"{r.input_tokens} in" + (f" ({r.cache_read_tokens} from cache)" if r.cache_read_tokens else "")
          + f" / {r.output_tokens} out tokens"
          + (f"; judge {r.judge_input_tokens + r.judge_output_tokens} tokens" if args.judge else ""))

    if args.review:
        report = review(args.question, r, args.reviewer, terminal_ask, terminal_confirm)
        if report is None:
            print("Not released. Nothing was saved.")
            return 1
        out = Path(args.review)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Released by {report['reviewed_by']}: wrote {out}")
        if memory:
            memory.record(report, diary.patient_id)
            print(f"Recorded the decisions in {memory.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
