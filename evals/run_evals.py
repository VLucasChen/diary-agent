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
  cache read          input tokens served from the prompt cache (DIARY_AGENT_CACHE=0 turns it off)
  cost                estimated USD at list prices, for models in agent.llm.PRICES
  trap_cited          trap dates (entries that look like an answer but are not) cited by any
                      verified claim. Since a claim may cite several entries, citing a trap
                      beside a gold date can be a correct contrast ("on 09-24 still with a
                      crutch"), so this over-counts; see trap_only_claims
  trap_only_claims    verified claims that cite a trap date and no gold date: the claim rests
                      on the trap. The stricter measure (questions with trap_dates only)
  kept / dropped      every verified claim (statement, citations, judge verdict) and every
                      dropped one, so a run can be audited without re-running it
  repair              when a code check dropped or marked a claim: how many were offered a
                      repair turn, how many it fixed, and the steps it took
  code_flagged        verified claims code marked: one citation plus a relation word
                      ("before", "later", "again") the cited entry does not contain
  flagged             with --judge: verified claims the judge says their quotes do not support,
                      or whose "first" or "only" another entry contradicts

The synthetic diaries are small and templated, so these numbers will look better than they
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
from agent.judge import check_lines, is_flagged
from agent.verify import claim_dates
from agent.llm import LLMError, estimate_cost, make_llm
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


def score(q: dict, result, seconds: float, model: str = "") -> dict:
    submitted = len(result.claims) + len(result.dropped)
    cited = {d for c in result.claims for d in claim_dates(c)}
    gold = set(q.get("gold_dates", []))
    row = {
        "id": q["id"], "finished": result.finished, "claims": submitted,
        "verified": len(result.claims),
        "precision": (len(result.claims) / submitted) if submitted else None,
        "recall": (len(gold & cited) / len(gold)) if gold else None,
        "cited": sorted(cited),
        "steps": result.steps, "tokens": result.input_tokens + result.output_tokens,
        "cache_read": result.cache_read_tokens, "cache_write": result.cache_write_tokens,
        "cost": estimate_cost(model, result.input_tokens, result.cache_read_tokens,
                              result.cache_write_tokens, result.output_tokens),
        "seconds": round(seconds, 1),
        "kept": [{k: c[k] for k in ("statement", "citations", "judge") if k in c} for c in result.claims],
        "dropped": [{"statement": d.get("statement"), "reason": d.get("reason")} for d in result.dropped],
        "trace": result.trace,
    }
    if "trap_dates" in q:
        traps = set(q["trap_dates"])
        row["trap_cited"] = sorted(cited & traps)
        row["trap_only_claims"] = [c["statement"] for c in result.claims
                                   if set(claim_dates(c)) & traps and not set(claim_dates(c)) & gold]
    if q.get("expect_abstain"):
        row["abstained"] = result.finished and not result.claims
    if q.get("expect_metrics"):
        row["metrics_returned"] = bool(result.metrics)
    if result.repair:
        row["repair"] = result.repair   # asked, fixed, steps, outcome, the originals and each revision's outcome
    row["code_flagged"] = [{"dates": claim_dates(c), "statement": c["statement"],
                            "reason": c["code_check"]["reason"]} for c in result.claims if "code_check" in c]
    if any("judge" in c for c in result.claims):
        row["flagged"] = [{"dates": claim_dates(c), "statement": c["statement"],
                           "checks": check_lines(c)} for c in result.claims
                          if "judge" in c and is_flagged(c["judge"])]
        row["judge_tokens"] = result.judge_input_tokens + result.judge_output_tokens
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
    ap.add_argument("--repair", action=argparse.BooleanOptionalAction, default=True,
                    help="one repair turn for claims the code checks drop or mark (the agent's default); "
                         "--no-repair for a comparison without it")
    ap.add_argument("--judge", action="store_true",
                    help="also have the model check each verified claim's quotes against its statement")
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
            result = run_agent(q["question"], diary, llm, retriever=args.retriever, embedder=embedder,
                               judge=llm if args.judge else None, repair=args.repair)
        except (LLMError, EmbeddingError) as exc:
            print(f"error on {q['id']}: {exc}", file=sys.stderr)
            return 2
        rows.append(score(q, result, time.time() - t0, getattr(llm, "model", "")))
        r = rows[-1]
        print(f"{r['id']}: finished={r['finished']} claims={r['claims']} verified={r['verified']} "
              f"recall={r['recall']} steps={r['steps']} tokens={r['tokens']} "
              f"cached={r['cache_read']} {r['seconds']}s"
              + (f" trap_cited={r['trap_cited']}" if r.get("trap_cited") else "")
              + (f" trap_only_claims={len(r['trap_only_claims'])}" if r.get("trap_only_claims") else "")
              + (f" code_flagged={len(r['code_flagged'])}" if r.get("code_flagged") else "")
              + (f" flagged={len(r['flagged'])}" if "flagged" in r else ""))

    claims = sum(r["claims"] for r in rows)
    verified = sum(r["verified"] for r in rows)
    recalls = [r["recall"] for r in rows if r["recall"] is not None]
    summary = {
        "model": llm.model, "retriever": args.retriever, "questions": len(rows),
        "citation_precision": round(verified / claims, 3) if claims else None,
        "mean_gold_recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "total_tokens": sum(r["tokens"] for r in rows),
        "cache": getattr(llm, "cache", None),
        "cache_read_tokens": sum(r["cache_read"] for r in rows),
        "cache_write_tokens": sum(r["cache_write"] for r in rows),
        "cost_usd": (round(sum(r["cost"] for r in rows), 4)
                     if all(r["cost"] is not None for r in rows) else None),
    }
    if any("trap_cited" in r for r in rows):
        summary["trap_cited"] = sum(len(r.get("trap_cited", [])) for r in rows)
        summary["trap_only_claims"] = sum(len(r.get("trap_only_claims", [])) for r in rows)
    summary["code_flagged"] = sum(len(r["code_flagged"]) for r in rows)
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
