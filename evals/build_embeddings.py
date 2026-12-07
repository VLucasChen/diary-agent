"""Fill data/embeddings_cache.json: every diary entry and every evaluation query.

Run once with GEMINI_API_KEY set (free tier is enough: about 80 short texts in two
batch calls). After that the retrieval evaluation and CI need no key.

  python -m evals.build_embeddings
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent.corpus import load_diary
from agent.embeddings import DOCUMENT, QUERY, CachedEmbedder, EmbeddingError, GeminiEmbedder
from evals.run_evals import ROOT, load_questions

QUERIES = ROOT / "evals" / "retrieval_queries.json"


def eval_queries(questions_path: Path, queries_path: Path) -> list[str]:
    texts = [q["question"] for q in load_questions(questions_path)]
    texts += [q["query"] for q in json.loads(queries_path.read_text(encoding="utf-8"))]
    return list(dict.fromkeys(texts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.json"))
    ap.add_argument("--queries", default=str(QUERIES))
    args = ap.parse_args(argv)
    try:
        cache = CachedEmbedder(live=GeminiEmbedder())
        docs = [e.text for e in load_diary(args.diary).entries]
        queries = eval_queries(Path(args.questions), Path(args.queries))
        before = len(cache.vectors)
        cache.embed(docs, DOCUMENT)
        cache.embed(queries, QUERY)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cache.save()
    print(f"{len(docs)} entries, {len(queries)} queries; "
          f"{len(cache.vectors) - before} new vector(s); wrote {cache.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
