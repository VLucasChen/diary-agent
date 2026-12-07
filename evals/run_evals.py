"""Evaluate the agent on questions with known answers.

  python -m evals.run_evals --dry-run   check the question file against the diary (no model)
  python -m evals.run_evals             run every question against the live model

Metrics, per question and in total:
  citation precision  verified claims / all claims the model submitted
                      (a low number means the model invents quotes and the verifier is working)
  gold recall         gold dates the model cited (after verification) / gold dates
  abstained           for questions the diary cannot answer: did it submit no claims?
  metrics returned    for trend questions: did it call pain_trend?
  steps, tokens, seconds

The synthetic diary is small and clean, so these numbers will look better than they
would on messy real notes. Treat them as a regression harness, not as a claim about
clinical accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from agent.agent import run_agent
from agent.corpus import load_diary
from agent.embeddings import EmbeddingError, live_embedder
from agent.llm import LLMError, make_llm
from agent.retrieval import RETRIEVERS

ROOT = Path(__file__).resolve().parent.parent


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(questions: list[dict], diary) -> list[str]:
    problems = []
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        problems.append("duplicate question ids")
    for q in questions:
        for d in q.get("gold_dates", []):
            if diary.by_date(d) is None:
                problems.append(f"{q['id']}: gold date {d} is not in the diary")
        if q.get("expect_abstain") and q.get("gold_dates"):
            problems.append(f"{q['id']}: expects abstention but lists gold dates")
    return problems


def score(q: dict, result, seconds: float) -> dict:
    submitted = len(result.claims) + len(result.dropped)
    cited = {c["date"] for c in result.claims}
    gold = set(q.get("gold_dates", []))
    row = {
        "id": q["id"], "finished": result.finished, "claims": submitted,
        "verified": len(result.claims),
        "precision": (len(result.claims) / submitted) if submitted else None,
        "recall": (len(gold & cited) / len(gold)) if gold else None,
        "steps": result.steps, "tokens": result.input_tokens + result.output_tokens,
        "seconds": round(seconds, 1),
        "trace": result.trace,
    }
    if q.get("expect_abstain"):
        row["abstained"] = result.finished and not result.claims
    if q.get("expect_metrics"):
        row["metrics_returned"] = bool(result.metrics)
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to wait between questions (free-tier rate limits)")
    ap.add_argument("--out", default=str(ROOT / "results" / "latest.json"))
    ap.add_argument("--retriever", choices=RETRIEVERS,
                    default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    args = ap.parse_args(argv)

    diary = load_diary(args.diary)
    questions = load_questions(Path(args.questions))
    problems = validate(questions, diary)
    if problems:
        print("question file problems:\n  " + "\n  ".join(problems))
        return 1
    if args.dry_run:
        print(f"ok: {len(questions)} questions, all gold dates exist in the diary "
              f"({len(diary.entries)} entries)")
        return 0

    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rows = []
    for i, q in enumerate(questions):
        if i and args.pause:
            time.sleep(args.pause)
        t0 = time.time()
        try:
            result = run_agent(q["question"], diary, llm, retriever=args.retriever, embedder=embedder)
        except (LLMError, EmbeddingError) as exc:
            print(f"error on {q['id']}: {exc}", file=sys.stderr)
            return 2
        rows.append(score(q, result, time.time() - t0))
        r = rows[-1]
        print(f"{r['id']}: finished={r['finished']} claims={r['claims']} verified={r['verified']} "
              f"recall={r['recall']} steps={r['steps']} tokens={r['tokens']} {r['seconds']}s")

    claims = sum(r["claims"] for r in rows)
    verified = sum(r["verified"] for r in rows)
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    summary = {
        "model": llm.model, "retriever": args.retriever, "questions": len(rows),
        "citation_precision": round(verified / claims, 3) if claims else None,
        "mean_gold_recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "total_tokens": sum(r["tokens"] for r in rows),
    }
    print("\n" + json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
