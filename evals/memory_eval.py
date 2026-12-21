"""Does a remembered rejection change what the model submits?

  python3 -m evals.memory_eval --dry-run
  python3 -m evals.memory_eval [--runs 5] [--out results/memory_eval.json]

For each case in evals/memory_cases.json a reviewer's decision is recorded in a fresh
MemoryStore exactly as a release would record it (one approved claim, one rejected claim
with its note). The question is then asked --runs times in each of two arms:

  control    a session with no memory notes
  memory     a session whose notes are what MemoryStore.recall returns for the question

and each run is scored two ways, plus tokens:
  recurred_wording   a kept claim matches the case's watch_pattern, the rejected content
                     itself (an inferred "resumed", a restated score). The measure that
                     matters: it is what the reviewer objected to.
  recurred_date      a kept claim cites one of the watch_dates, the entries the rejected
                     claim rested on. Citing the same entry again with a different, acceptable
                     statement is fine, so this is the looser measure.
Memory never changes what the verifier accepts; this measures only whether the note steers
what the model chooses to say. A case may set "ask", a rewording of the recorded question,
to test whether the note is still recalled and still steers; --recall-check tests the recall
rule alone, without a model, on each case's "rewordings" and on the other questions. --rescore re-reads a saved results file and recomputes both
measures from the stored claims, without a model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from agent.corpus import load_diary
from agent.embeddings import EmbeddingError, live_embedder
from agent.llm import LLMError, make_llm
from agent.memory import MemoryStore
from agent.retrieval import RETRIEVERS, tokenize
from agent.session import Session
from agent.verify import claim_dates
from evals.run_evals import ROOT, load_questions

ARMS = ("control", "memory")


def load_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(cases: list[dict], diary) -> list[str]:
    problems = []
    for c in cases:
        try:
            re.compile(c["watch_pattern"])
        except (KeyError, re.error) as exc:
            problems.append(f"{c['id']}: watch_pattern: {exc}")
        for d in c["rejected"]["dates"] + c["approved"]["dates"] + c["watch_dates"]:
            if diary.by_date(d) is None:
                problems.append(f"{c['id']}: {d} is not in the diary")
    return problems


def asked(case: dict) -> str:
    """The question put to the model: case["ask"] when the case rewords the recorded question,
    else the recorded question itself."""
    return case.get("ask") or case["question"]


def seeded_store(case: dict, patient_id: str, path: Path) -> MemoryStore:
    """A store holding the reviewer's decision, recorded the way a release records it."""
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
    return store


def seeded_notes(case: dict, patient_id: str, path: Path) -> list[str]:
    """What the model is given: the notes recalled for the question actually asked."""
    return seeded_store(case, patient_id, path).recall(asked(case), patient_id)


def recall_check(cases: list[dict], diary, distractors: list[dict]) -> list[dict]:
    """No model. For each case: is the recorded review recalled for the recorded question,
    for each rewording in case["rewordings"], and (wrongly) for each distractor question?
    Recall is by word overlap, so this measures the recall rule itself."""
    out = []
    for c in cases:
        with tempfile.TemporaryDirectory() as tmp:
            store = seeded_store(c, diary.patient_id, Path(tmp) / "m.json")
            def hit(q):
                return bool(store.recall(q, diary.patient_id))
            own_words = set(tokenize(c["question"]))
            rewordings = [{"question": q, "recalled": hit(q),
                           "shared_words": sorted(own_words & set(tokenize(q)))}
                          for q in c.get("rewordings", [])]
            wrong = [{"id": d["id"], "question": d["question"], "recalled": hit(d["question"]),
                      "shared_words": sorted(own_words & set(tokenize(d["question"])))}
                     for d in distractors if d["question"] != c["question"]]
            out.append({"case": c["id"], "question": c["question"], "recorded_recalled": hit(c["question"]),
                        "rewordings": rewordings, "distractors": wrong,
                        "summary": {"rewordings_recalled": f"{sum(r['recalled'] for r in rewordings)}/{len(rewordings)}",
                                    "distractors_recalled": f"{sum(d['recalled'] for d in wrong)}/{len(wrong)}"}})
    return out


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
                result = session.ask(asked(case))
                cited = sorted({d for c in result.claims for d in claim_dates(c)})
                watched = sorted(set(cited) & set(case["watch_dates"]))
                claims = [{"statement": c["statement"], "dates": claim_dates(c)} for c in result.claims]
                row = {"case": case["id"], "arm": arm, "run": i + 1, "finished": result.finished,
                       "kept": len(result.claims), "dropped": len(result.dropped), "cited": cited,
                       "cited_watch": watched, "recurred_date": bool(watched),
                       "recurred_wording": wording_recurs(case, claims),
                       "tokens": result.input_tokens + result.output_tokens, "steps": result.steps,
                       "seconds": round(time.time() - t0, 1),
                       "claims": claims, "note": result.note}
                rows.append(row)
                log(f"{case['id']} {arm:7} run {i + 1}: kept={row['kept']} cited={cited} "
                    f"wording={row['recurred_wording']} date={row['recurred_date']} tokens={row['tokens']}")
    return {"case": case["id"], "notes": notes, "rows": rows}


def wording_recurs(case: dict, claims: list[dict]) -> bool:
    pat = re.compile(case["watch_pattern"], re.I)
    return any(pat.search(c["statement"]) for c in claims)


def rescore(results: list[dict], cases: list[dict]) -> list[dict]:
    """Recompute both measures from the stored claims (older files have only the date one)."""
    by_id = {c["id"]: c for c in cases}
    for r in results:
        case = by_id[r["case"]]
        for row in r["rows"]:
            row["recurred_date"] = bool(set(row["cited"]) & set(case["watch_dates"]))
            row["recurred_wording"] = wording_recurs(case, row["claims"])
            row.pop("recurred", None)
    return results


def summarise(results: list[dict]) -> dict:
    out = {}
    for r in results:
        per = {}
        for arm in ARMS:
            rows = [x for x in r["rows"] if x["arm"] == arm]
            per[arm] = {"runs": len(rows),
                        "recurred_wording": sum(x["recurred_wording"] for x in rows),
                        "recurred_date": sum(x["recurred_date"] for x in rows),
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
    ap.add_argument("--rescore", metavar="RESULTS", help="recompute the measures of a saved run; no model")
    ap.add_argument("--recall-check", action="store_true",
                    help="no model: is each review recalled for its rewordings, and wrongly for the other questions?")
    ap.add_argument("--questions", default=str(ROOT / "evals" / "questions.json"),
                    help="distractor questions for --recall-check")
    args = ap.parse_args(argv)
    diary = load_diary(args.diary)
    cases = load_cases(Path(args.cases))
    problems = validate(cases, diary)
    if problems:
        print("case file problems:\n  " + "\n  ".join(problems))
        return 1
    if args.rescore:
        data = json.loads(Path(args.rescore).read_text(encoding="utf-8"))
        data["results"] = rescore(data["results"], cases)
        data["summary"]["cases"] = summarise(data["results"])
        print(json.dumps(data["summary"], indent=2))
        Path(args.rescore).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"rescored {args.rescore}")
        return 0
    if args.recall_check:
        distractors = [{"id": q["id"], "question": q["question"]} for q in load_questions(Path(args.questions))]
        checks = recall_check(cases, diary, distractors)
        for ch in checks:
            print(f"{ch['case']}: recorded question recalled: {ch['recorded_recalled']}; "
                  f"rewordings {ch['summary']['rewordings_recalled']}; distractors wrongly recalled "
                  f"{ch['summary']['distractors_recalled']}")
            for r in ch["rewordings"]:
                print(f"   {'hit ' if r['recalled'] else 'miss'} {r['question']}  shared={r['shared_words']}")
            for d in ch["distractors"]:
                if d["recalled"]:
                    print(f"   WRONG {d['id']}: {d['question']}  shared={d['shared_words']}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": {"mode": "recall-check", "cases": {c["case"]: c["summary"] for c in checks}},
                                   "results": checks}, indent=2), encoding="utf-8")
        print(f"wrote {out}")
        return 0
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
