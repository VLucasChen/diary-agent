"""Ask one question from the command line (needs GEMINI_API_KEY or ANTHROPIC_API_KEY)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import run_agent
from .corpus import load_diary
from .embeddings import EmbeddingError, live_embedder
from .llm import LLMError, make_llm
from .retrieval import RETRIEVERS
from .trace import format_trace

DEFAULT_DIARY = Path(__file__).resolve().parent.parent / "data" / "synthetic_diary.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ask a question about a recovery diary.")
    ap.add_argument("question")
    ap.add_argument("--diary", default=str(DEFAULT_DIARY))
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--trace", action="store_true", help="print every step and tool call")
    ap.add_argument("--retriever", choices=RETRIEVERS,
                    default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    args = ap.parse_args(argv)

    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diary = load_diary(args.diary)
    r = run_agent(args.question, diary, llm, max_steps=args.max_steps,
                  retriever=args.retriever, embedder=embedder)

    if r.attention:
        print("NEEDS CLINICIAN ATTENTION (found by code, shown verbatim):")
        for a in r.attention:
            print(f"  {a['date']}: {a['text']}")
        print()
    if not r.finished:
        print("The model did not submit an answer within the step limit.")
    for c in r.claims:
        print(f"- {c['statement']}\n    [{c['date']}] \"{c['quote']}\"")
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
    if args.trace:
        print("\ntrace:\n" + format_trace(r.trace))
    print(f"\n{r.steps} steps, {r.tool_calls} tool calls, "
          f"{r.input_tokens} in / {r.output_tokens} out tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
