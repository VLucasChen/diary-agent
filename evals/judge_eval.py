"""How often is the judge right? Measured on hand-labelled claims.

  python -m evals.judge_eval --dry-run   check every case passes verify.py's rules (no model)
  python -m evals.judge_eval             ask the live model to judge every case

Every case has a real quote from a real entry, so all of them pass the string-matching
verifier. Half are labelled supported, half not_supported (the quote is real, the statement
is wrong). The not_supported half is exactly what verify.py cannot catch; the question is
how many the judge does. j25 to j28 were added after the first live agent run, where the
judge flagged two true statements about pain scores; they test that case directly.

  caught        not_supported cases the judge flagged   (higher is better)
  false alarms  supported cases the judge flagged        (lower is better; each one is a
                correct claim a clinician would be told to doubt)
  errors        the judge gave no usable verdict

j01 to j24 were written and labelled by the person who built the system, so they test the
failure kinds that person thought of. Treat a perfect score as "no failure seen on these",
not as a measured error rate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from agent.corpus import load_diary
from agent.judge import ERROR, NOT_SUPPORTED, SUPPORTED, judge_claim
from agent.llm import LLMError, make_llm
from agent.verify import verify_claims

ROOT = Path(__file__).resolve().parent.parent


def validate(cases: list[dict], diary) -> list[str]:
    """Every case must pass the string verifier, or it is not testing the judge."""
    problems = []
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        problems.append("duplicate case ids")
    for c in cases:
        if c["label"] not in (SUPPORTED, NOT_SUPPORTED):
            problems.append(f"{c['id']}: unknown label {c['label']!r}")
        _, dropped = verify_claims([c], diary, {c["date"]})
        if dropped:
            problems.append(f"{c['id']}: fails verify.py ({dropped[0]['reason']})")
    return problems


def summarise(rows: list[dict]) -> dict:
    bad = [r for r in rows if r["label"] == NOT_SUPPORTED]
    good = [r for r in rows if r["label"] == SUPPORTED]
    return {
        "cases": len(rows),
        "caught": f"{sum(r['verdict'] == NOT_SUPPORTED for r in bad)}/{len(bad)}",
        "false_alarms": f"{sum(r['verdict'] == NOT_SUPPORTED for r in good)}/{len(good)}",
        "errors": sum(r["verdict"] == ERROR for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(ROOT / "evals" / "judge_cases.json"))
    ap.add_argument("--diary", default=str(ROOT / "data" / "synthetic_diary.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "judge.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds to wait between cases (free-tier rate limits)")
    args = ap.parse_args(argv)

    diary = load_diary(args.diary)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    problems = validate(cases, diary)
    if problems:
        print("case file problems:\n  " + "\n  ".join(problems))
        return 1
    if args.dry_run:
        n_bad = sum(c["label"] == NOT_SUPPORTED for c in cases)
        print(f"ok: {len(cases)} cases ({len(cases) - n_bad} supported, {n_bad} not_supported), "
              f"all pass the string verifier")
        return 0

    try:
        llm = make_llm()
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rows = []
    for i, c in enumerate(cases):
        if i and args.pause:
            time.sleep(args.pause)
        try:
            v = judge_claim(llm, c["statement"], [(diary.by_date(c["date"]), c["quote"])])
        except LLMError as exc:
            print(f"error on {c['id']}: {exc}", file=sys.stderr)
            return 2
        rows.append({**c, "verdict": v["verdict"], "reason": v["reason"],
                     "tokens": v["input_tokens"] + v["output_tokens"]})
        mark = "ok " if v["verdict"] == c["label"] else "XX "
        print(f"{mark}{c['id']} label={c['label']:<13} judge={v['verdict']:<13} {c['kind']}")

    summary = {"model": llm.model, **summarise(rows)}
    print("\n" + json.dumps(summary, indent=2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
