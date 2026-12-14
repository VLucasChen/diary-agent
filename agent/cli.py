"""Ask one question from the command line (needs GEMINI_API_KEY or ANTHROPIC_API_KEY)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .agent import run_agent
from .corpus import load_diary
from .embeddings import EmbeddingError, live_embedder
from .judge import check_lines
from .llm import LLMError, make_llm
from .memory import MemoryStore
from .session import Session
from .retrieval import RETRIEVERS
from .review import review, terminal_ask, terminal_confirm
from .trace import format_trace

DEFAULT_DIARY = Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"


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
    ap.add_argument("--judge", action="store_true",
                    help="have the model check each verified claim's quotes against its statement")
    ap.add_argument("--review", metavar="SAVE_PATH",
                    help="approve or reject each claim, then save the signed-off report here")
    ap.add_argument("--reviewer", default=os.environ.get("DIARY_AGENT_REVIEWER", ""),
                    help="name recorded on the report (required with --review)")
    ap.add_argument("--memory", default=str(DEFAULT_DIARY.parent.parent / "reports" / "memory.json"),
                    help="earlier reviewers' decisions, recalled as hints and recorded on release")
    ap.add_argument("--no-memory", action="store_true", help="neither recall nor record")
    args = ap.parse_args(argv)
    if args.review and not args.reviewer.strip():
        ap.error("--review needs --reviewer NAME (or DIARY_AGENT_REVIEWER)")

    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diary = load_diary(args.diary)
    memory = None if args.no_memory else MemoryStore(args.memory)
    notes = memory.recall(args.question, diary.patient_id) if memory else []
    session = Session(diary, llm, max_steps=args.max_steps, retriever=args.retriever, embedder=embedder,
                      judge=llm if args.judge else None, memory_notes=notes)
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
