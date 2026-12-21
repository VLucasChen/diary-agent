"""Retrieval-only evaluation: BM25 vs embeddings vs hybrid. No model calls.

Two query sets, each query with the diary dates that answer it:
  - the gold questions from questions.json, asked exactly as written;
  - evals/retrieval_queries.json: 10 findings each asked as a keyword version and a
    paraphrase, plus 8 more paraphrases. evals/retrieval_queries_v2.json does the same
    for the harder diary, with misspelt queries added (--queries).

Each query is labelled by its WORD OVERLAP with the gold entries (after the same
tokenising and stemming BM25 uses), computed here rather than hand-labelled:
  overlap      shares at least one word with a gold entry
  no-overlap   shares none, so only meaning can find it

Embeddings come from data/embeddings_cache.json (python -m evals.build_embeddings);
if the cache is missing, only BM25 is reported.

The queries were written by the person who built the system, before any embedding
results existed, and there are under 40 of them over one synthetic diary. Read the
numbers as a comparison on this data, not as general accuracy.

  python -m evals.retrieval_eval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.corpus import load_diary
from agent.embeddings import DOCUMENT, QUERY, CachedEmbedder
from agent.retrieval import RETRIEVERS, make_index, tokenize
from evals.run_evals import ROOT, load_questions

KS = (1, 3, 5)


def load_queries(questions_path: Path, queries_path: Path) -> list[dict]:
    out = [{"id": q["id"], "query": q["question"], "gold_dates": q["gold_dates"]}
           for q in load_questions(questions_path) if q.get("gold_dates")]
    if queries_path.exists():
        out += json.loads(queries_path.read_text(encoding="utf-8"))
    return out


def overlap(query: str, gold_texts: list[str]) -> bool:
    q = set(tokenize(query))
    return any(q & set(tokenize(t)) for t in gold_texts)


def evaluate(index, queries: list[dict], ks=KS) -> dict:
    rows = []
    for q in queries:
        gold = set(q["gold_dates"])
        ranked = [e.date for _, e in index.search(q["query"], limit=max(ks))]
        ranks = [ranked.index(d) + 1 for d in gold if d in ranked]
        rows.append({
            "id": q["id"], "kind": q.get("kind", ""),
            "hit": {k: bool(gold & set(ranked[:k])) for k in ks},
            "rr": (1 / min(ranks)) if ranks else 0.0,
        })
    return {"rows": rows, **summarise(rows, ks)}


def summarise(rows: list[dict], ks=KS) -> dict:
    n = len(rows)
    return {
        "queries": n,
        "recall": {k: sum(r["hit"][k] for r in rows) / n for k in ks} if n else {},
        "mrr": sum(r["rr"] for r in rows) / n if n else 0.0,
        "misses_at_5": [r["id"] for r in rows if not r["hit"][5]],
    }


THRESHOLDS = (None, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def threshold_sweep(diary, cache, queries: list[dict], abstain: list[dict], limit: int = 10,
                    thresholds=THRESHOLDS) -> list[dict]:
    """Embedding search at each similarity threshold: recall@5 (all queries and the
    no-overlap ones), how many entries a limit-10 search returns on average for the gold
    queries, and how many for the questions the diary cannot answer (ideally none: that is
    the "zero results" signal BM25 has and plain embedding search lacks)."""
    from agent.retrieval import EmbeddingIndex
    rows = []
    for t in thresholds:
        index = EmbeddingIndex(diary, cache, threshold=t)
        r = evaluate(index, queries)
        no = [x for x in r["rows"] if x["kind"] == "no-overlap"]
        returned = [len(index.search(q["query"], limit=limit)) for q in queries]
        returned_abstain = [len(index.search(q["question"], limit=limit)) for q in abstain]
        rows.append({"threshold": t,
                     "recall_at_5": round(r["recall"][5], 3),
                     "recall_at_5_no_overlap": round(sum(x["hit"][5] for x in no) / len(no), 3) if no else None,
                     "mrr": round(r["mrr"], 3),
                     "mean_returned_gold": round(sum(returned) / len(returned), 1),
                     "mean_returned_abstain": round(sum(returned_abstain) / len(returned_abstain), 1) if returned_abstain else None,
                     "abstain_with_zero": sum(1 for n in returned_abstain if n == 0),
                     "misses_at_5": r["misses_at_5"]})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.json"))
    ap.add_argument("--queries", default=str(ROOT / "evals" / "retrieval_queries.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--retriever", choices=RETRIEVERS + ("all",), default="all")
    ap.add_argument("--json", help="also write the results to this file")
    ap.add_argument("--threshold-sweep", action="store_true",
                    help="embedding search only: recall and entries returned at each similarity threshold")
    args = ap.parse_args(argv)

    diary = load_diary(args.diary)
    queries = load_queries(Path(args.questions), Path(args.queries))
    by_date = {e.date: e.text for e in diary.entries}
    for q in queries:
        q["kind"] = "overlap" if overlap(q["query"], [by_date[d] for d in q["gold_dates"]]) else "no-overlap"

    cache = CachedEmbedder()  # offline: cache only, never a live call
    cached = (cache.has([e.text for e in diary.entries], DOCUMENT)
              and cache.has([q["query"] for q in queries], QUERY))
    kinds = RETRIEVERS if args.retriever == "all" else (args.retriever,)
    if not cached:
        if args.retriever not in ("all", "bm25"):
            print("embeddings cache incomplete: run `python -m evals.build_embeddings`")
            return 2
        kinds = ("bm25",)
        print("embeddings cache incomplete: reporting BM25 only "
              "(run `python -m evals.build_embeddings` to compare)\n")

    if args.threshold_sweep:
        if not cached:
            print("embeddings cache incomplete: the sweep needs the cached query vectors")
            return 2
        abstain = [q for q in load_questions(Path(args.questions)) if q.get("expect_abstain")]
        abstain = [q for q in abstain if cache.has([q["question"]], QUERY)]
        rows = threshold_sweep(diary, cache, queries, abstain)
        print(f"{'threshold':<10}{'R@5':<8}{'R@5 no-overlap':<16}{'MRR':<8}{'returned/10 gold':<18}"
              f"{'returned/10 unanswerable':<26}{'unanswerable with 0':<20}misses")
        for r in rows:
            t = "none" if r["threshold"] is None else f"{r['threshold']:.2f}"
            print(f"{t:<10}{r['recall_at_5']:<8}{r['recall_at_5_no_overlap']!s:<16}{r['mrr']:<8}"
                  f"{r['mean_returned_gold']:<18}{r['mean_returned_abstain']!s:<26}"
                  f"{r['abstain_with_zero']}/{len(abstain):<17}{', '.join(r['misses_at_5'])}")
        if args.json:
            Path(args.json).write_text(json.dumps({"diary": Path(args.diary).name, "limit": 10,
                                                   "unanswerable_questions": [q["id"] for q in abstain],
                                                   "rows": rows}, indent=1), encoding="utf-8")
            print(f"\nwrote {args.json}")
        return 0

    groups = {"all": None, "overlap": "overlap", "no-overlap": "no-overlap"}
    counts = {g: sum(1 for q in queries if f is None or q["kind"] == f) for g, f in groups.items()}
    print(f"{len(queries)} queries: {counts['overlap']} share a word with the answer, "
          f"{counts['no-overlap']} share none\n")
    print(f"{'retriever':<10}{'queries':<17}" + "".join(f"R@{k:<6}" for k in KS) + "MRR")
    results = {}
    for kind in kinds:
        r = evaluate(make_index(diary, kind, cache), queries)
        results[kind] = {"all": {k: v for k, v in r.items() if k != "rows"}}
        for g, f in groups.items():
            s = summarise([row for row in r["rows"] if f is None or row["kind"] == f])
            results[kind][g] = s
            if not s["queries"]:
                continue
            print(f"{kind:<10}{g + ' (' + str(s['queries']) + ')':<17}"
                  + "".join(f"{s['recall'][k]:<8.2f}" for k in KS) + f"{s['mrr']:.2f}")
        print(f"{'':<10}missed at k=5: {', '.join(r['misses_at_5']) or 'none'}\n")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
