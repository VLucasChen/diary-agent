"""Ask follow-up questions in one session from the command line.

  python3 -m agent.chat [--no-judge] [--retriever bm25|embed|hybrid] [--budget N]

Each answer prints like agent.cli; the next question sees a recap of the earlier turns and
may cite entries retrieved earlier in the session (agent.session). Ctrl-D ends it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .cli import DEFAULT_DIARY, print_result
from .corpus import load_diary
from .embeddings import EmbeddingError, live_embedder
from .llm import LLMError, make_llm
from .memory import MemoryStore
from .retrieval import RETRIEVERS
from .session import DEFAULT_BUDGET, Session


def main(argv: list[str] | None = None, stdin=sys.stdin) -> int:
    ap = argparse.ArgumentParser(description="A conversation about a recovery diary.")
    ap.add_argument("--diary", default=str(DEFAULT_DIARY))
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--retriever", choices=RETRIEVERS, default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    ap.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True,
                    help="second-model check of each claim; on by default")
    ap.add_argument("--repair", action=argparse.BooleanOptionalAction, default=True,
                    help="one repair turn for claims the code checks drop or mark; on by default")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="recap size in characters")
    ap.add_argument("--memory", default=str(DEFAULT_DIARY.parent.parent / "reports" / "memory.json"))
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args(argv)
    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    diary = load_diary(args.diary)
    memory = None if args.no_memory else MemoryStore(args.memory)
    session = Session(diary, llm, max_steps=args.max_steps, retriever=args.retriever,
                      embedder=embedder, judge=llm if args.judge else None, budget=args.budget, repair=args.repair)
    while True:
        try:
            question = input("\nquestion> " if stdin is sys.stdin else "").strip()
        except EOFError:
            break
        if not question:
            continue
        session.memory_notes = memory.recall(question, diary.patient_id) if memory else []
        try:
            r = session.ask(question)
        except (LLMError, EmbeddingError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print_result(r, show_attention=len(session.turns) == 1)
        recap = session.last_recap
        if recap.turns:
            print(f"(context: {recap.turns} earlier turn(s), {recap.full} in full, {recap.chars} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
