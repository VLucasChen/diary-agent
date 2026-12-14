"""Does a remembered rejection change what the model submits?

  python3 -m evals.memory_eval --dry-run
  python3 -m evals.memory_eval [--runs 5] [--out results/memory_eval.json]

For each case in evals/memory_cases.json a reviewer's decision is recorded in a fresh
MemoryStore exactly as a release would record it (one approved claim, one rejected claim
with its note). The question is then asked --runs times in each of two arms:

  control    a session with no memory notes
  memory     a session whose notes are what MemoryStore.recall returns for the question

and each run is scored on whether any kept claim cites one of the case's watch dates (the
entries the rejected claim rested on), plus tokens. Memory never changes what the verifier
accepts; this measures only whether the note steers what the model chooses to say.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from agent.corpus import load_diary
from agent.embeddings import EmbeddingError, live_embedder
from agent.llm import LLMError, make_llm
from agent.memory import MemoryStore
from agent.retrieval import RETRIEVERS
from agent.session import Session
from agent.verify import claim_dates
from evals.run_evals import ROOT

ARMS = ("control", "memory")


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(cases: list[dict], diary) -> list[str]:
    problems = []
    for c in cases:
        for d in c["rejected"]["dates"] + c["approved"]["dates"] + c["watch_dates"]:
            if diary.by_date(d) is None:
                problems.append(f"{c['id']}: {d} is not in the diary")
    return problems


def seeded_notes(case: dict, patient_id: str, path: Path) -> list[str]:
    """Record the reviewer's decision the way a release does, then recall for the question."""
    store = MemoryStore(path)
    report = {
        "question": case["question"], "reviewed_by": "Dr Lee", "reviewed_at": "2026-12-10T13:10:35+00:00",
        "approved_claims": [{"statement": case["approved"]["statement"],
                             "citations": [{"date": d, "quote": "q"} for d in case["approved"]["dates"]],
                             "review_note": ""}],
        "rejected_claims": [{"statement": case["rejected"]["statement"],
                             "citations": [{"date": d, "quote": "q"} for d in case["rejected"]["dates"]],
                             "review_note": case["rejected"]["note"]}],
    }
    store.record(report, patient_id)
    return store.recall(case["question"], patient_id)


def run_case(case: dict, diary, llm, embedder, retriever: str, runs: int, pause: float, log=print) -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        notes = seeded_notes(case, diary.patient_id, Path(tmp) / "memory.json")
        for arm in ARMS:
            for i in range(runs):
                if pause and rows:
                    time.sleep(pause)
                session = Session(diary, llm, retriever=retriever, embedder=embedder,
                                  memory_notes=notes if arm == "memory" else [])
                t0 = time.time()
                result = session.ask(case["question"])
                cited = sorted({d for c in result.claims for d in claim_dates(c)})
                watched = sorted(set(cited) & set(case["watch_dates"]))
                row = {"case": case["id"], "arm": arm, "run": i + 1, "finished": result.finished,
                       "kept": len(result.claims), "dropped": len(result.dropped), "cited": cited,
                       "cited_watch": watched, "recurred": bool(watched),
                       "tokens": result.input_tokens + result.output_tokens, "steps": result.steps,
                       "seconds": round(time.time() - t0, 1),
                       "claims": [{"statement": c["statement"], "dates": claim_dates(c)} for c in result.claims],
                       "note": result.note}
                rows.append(row)
                log(f"{case['id']} {arm:7} run {i + 1}: kept={row['kept']} cited={cited} "
                    f"recurred={row['recurred']} tokens={row['tokens']}")
    return {"case": case["id"], "notes": notes, "rows": rows}


def summarise(results: list[dict]) -> dict:
    out = {}
    for r in results:
        per = {}
        for arm in ARMS:
            rows = [x for x in r["rows"] if x["arm"] == arm]
            per[arm] = {"runs": len(rows), "recurred": sum(x["recurred"] for x in rows),
                        "mean_tokens": round(sum(x["tokens"] for x in rows) / max(1, len(rows))),
                        "mean_kept": round(sum(x["kept"] for x in rows) / max(1, len(rows)), 2)}
        out[r["case"]] = per
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(ROOT / "evals" / "memory_cases.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--pause", type=float, default=0.0)
    ap.add_argument("--retriever", choices=RETRIEVERS, default=os.environ.get("DIARY_AGENT_RETRIEVER", "bm25"))
    ap.add_argument("--out", default=str(ROOT / "results" / "memory_eval.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    diary = load_diary(args.diary)
    cases = load_cases(Path(args.cases))
    problems = validate(cases, diary)
    if problems:
        print("case file problems:\n  " + "\n  ".join(problems))
        return 1
    if args.dry_run:
        for c in cases:
            with tempfile.TemporaryDirectory() as tmp:
                notes = seeded_notes(c, diary.patient_id, Path(tmp) / "m.json")
            print(f"ok: {c['id']} recalls {len(notes)} note(s): {notes[0][:90]}...")
        return 0
    try:
        llm = make_llm()
        embedder = live_embedder(args.retriever)
    except (LLMError, EmbeddingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = []
    for c in cases:
        try:
            results.append(run_case(c, diary, llm, embedder, args.retriever, args.runs, args.pause))
        except (LLMError, EmbeddingError) as exc:
            print(f"error on {c['id']}: {exc}", file=sys.stderr)
            return 2
    summary = {"model": llm.model, "retriever": args.retriever, "runs_per_arm": args.runs, "cases": summarise(results)}
    print("\n" + json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
