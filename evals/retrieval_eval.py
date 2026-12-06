"""Retrieval-only evaluation: no model, no network, no cost.

For each question with gold dates, search the diary with the question text exactly as
asked and check whether the gold entry comes back. This is a STRESS TEST: in the real
agent the model rewrites the query (e.g. "swelling" -> "swollen"), so these numbers
are a floor for retrieval quality, not the agent's accuracy.

  python -m evals.retrieval_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agent.corpus import load_diary
from agent.retrieval import BM25Index
from evals.run_evals import ROOT, load_questions

KS = (1, 3, 5)


def evaluate(diary, questions, ks=KS) -> dict:
    index = BM25Index(diary)
    rows = []
    for q in questions:
        gold = set(q.get("gold_dates", []))
        if not gold:
            continue
        ranked = [e.date for _, e in index.search(q["question"], limit=max(ks))]
        ranks = [ranked.index(d) + 1 for d in gold if d in ranked]
        rows.append({
            "id": q["id"],
            "hit": {k: bool(gold & set(ranked[:k])) for k in ks},
            "rr": (1 / min(ranks)) if ranks else 0.0,
        })
    n = len(rows)
    return {
        "questions": n,
        "recall": {k: sum(r["hit"][k] for r in rows) / n for k in ks} if n else {},
        "mrr": sum(r["rr"] for r in rows) / n if n else 0.0,
        "misses_at_5": [r["id"] for r in rows if not r["hit"][5]],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    args = ap.parse_args(argv)
    r = evaluate(load_diary(args.diary), load_questions(Path(args.questions)))
    print(f"questions with gold dates: {r['questions']}")
    for k, v in r["recall"].items():
        print(f"  recall@{k}: {v:.2f}")
    print(f"  MRR: {r['mrr']:.2f}")
    print(f"  missed at k=5: {r['misses_at_5'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
