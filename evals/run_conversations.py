"""Multi-turn evaluation: conversations of two or three questions, scored per turn.

  python3 -m evals.run_conversations --dry-run     check the conversation file (no model)
  python3 -m evals.run_conversations [--judge] [--retriever ...] [--budget N] [--out ...]

Each turn is scored exactly like a single question (evals.run_evals.score: citation
precision, gold recall, abstention, traps, flags) plus what only a conversation has:
  context_chars   size of the recap of earlier turns the model was given
  recap_turns     how many earlier turns the recap still held, and how many in full
  searched        whether the turn ran any search or get_entry (a follow-up that can be
                  answered from entries retrieved earlier may need none)
Follow-up questions use pronouns ("that", "them", "afterwards") on purpose; a turn's gold
dates can only be reached by resolving them against the earlier turns.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from agent.corpus import load_diary
from agent.embeddings import EmbeddingError, live_embedder
from agent.llm import LLMError, make_llm
from agent.retrieval import RETRIEVERS
from agent.session import DEFAULT_BUDGET, Session
from evals.run_evals import ROOT, score, validate


def load_conversations(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_conversations(convs: list[dict], diary) -> list[str]:
    problems = []
    ids = [t["id"] for c in convs for t in c["turns"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate turn ids")
    for c in convs:
        if len(c["turns"]) < 2:
            problems.append(f"{c['id']}: a conversation needs at least two turns")
        problems += validate(c["turns"], diary)
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conversations", default=str(ROOT / "evals" / "conversations.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "conversations.json"))
    ap.add_argument("--retriever", choices=RETRIEVERS, default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--repair", action=argparse.BooleanOptionalAction, default=True,
                    help="one repair turn for claims the code checks drop or mark; --no-repair to compare without it")
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="recap size in characters")
    args = ap.parse_args(argv)

    diary = load_diary(args.diary)
    convs = load_conversations(Path(args.conversations))
    problems = validate_conversations(convs, diary)
    if problems:
        print("conversation file problems:\n  " + "\n  ".join(problems))
        return 1
    n_turns = sum(len(c["turns"]) for c in convs)
    if args.dry_run:
        print(f"ok: {len(convs)} conversations, {n_turns} turns, all gold dates exist in the diary")
        return 0

    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rows = []
    for c in convs:
        session = Session(diary, llm, retriever=args.retriever, embedder=embedder,
                          judge=llm if args.judge else None, budget=args.budget, repair=args.repair)
        for i, t in enumerate(c["turns"]):
            if args.pause and rows:
                time.sleep(args.pause)
            t0 = time.time()
            try:
                result = session.ask(t["question"])
            except (LLMError, EmbeddingError) as exc:
                print(f"error on {t['id']}: {exc}", file=sys.stderr)
                return 2
            row = score(t, result, time.time() - t0, getattr(llm, "model", ""))
            row.update({"conversation": c["id"], "turn": i + 1, "context_chars": result.context_chars,
                        "recap_turns": session.last_recap.turns, "recap_full": session.last_recap.full,
                        "searched": any(call["tool"] in ("search_entries", "get_entry")
                                        for step in result.trace for call in step["calls"]),
                        "retrieved_this_turn": result.retrieved})
            rows.append(row)
            print(f"{row['id']}: finished={row['finished']} verified={row['verified']} recall={row['recall']} "
                  f"steps={row['steps']} tokens={row['tokens']} context={row['context_chars']}ch "
                  f"searched={row['searched']}"
                  + (f" abstained={row['abstained']}" if "abstained" in row else "")
                  + (f" trap_only={len(row['trap_only_claims'])}" if row.get("trap_only_claims") else "")
                  + (f" flagged={len(row['flagged'])}" if "flagged" in row else ""))

    claims = sum(r["claims"] for r in rows)
    verified = sum(r["verified"] for r in rows)
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    follow = [r for r in rows if r["turn"] > 1]
    summary = {
        "model": llm.model, "retriever": args.retriever, "budget": args.budget,
        "conversations": len(convs), "turns": len(rows),
        "citation_precision": round(verified / claims, 3) if claims else None,
        "mean_gold_recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "follow_up_recall": (round(sum(r["recall"] for r in follow if r["recall"] is not None)
                                   / max(1, sum(1 for r in follow if r["recall"] is not None)), 3)),
        "follow_ups_without_search": sum(1 for r in follow if not r["searched"]),
        "total_tokens": sum(r["tokens"] for r in rows),
        "mean_context_chars": round(sum(r["context_chars"] for r in follow) / max(1, len(follow))),
        "cost_usd": (round(sum(r["cost"] for r in rows), 4) if all(r["cost"] is not None for r in rows) else None),
        "code_flagged": sum(len(r["code_flagged"]) for r in rows),
    }
    if args.judge:
        summary["judge_flagged"] = sum(len(r.get("flagged", [])) for r in rows)
        summary["judge_tokens"] = sum(r.get("judge_tokens", 0) for r in rows)
    print("\n" + json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
