"""Show the trace of one question from a saved evaluation run.

  python -m evals.show_trace q6                       # from results/latest.json
  python -m evals.show_trace q6 --file results/x.json
"""
from __future__ import annotations

import argparse
import json
import sys

from agent.trace import format_trace
from evals.run_evals import ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question_id")
    ap.add_argument("--file", default=str(ROOT / "results" / "latest.json"))
    args = ap.parse_args(argv)
    data = json.loads(open(args.file, encoding="utf-8").read())
    rows = [r for r in data["rows"] if r["id"] == args.question_id]
    if not rows:
        print(f"no question {args.question_id!r} in {args.file}", file=sys.stderr)
        return 1
    if "trace" not in rows[0]:
        print("this run was saved before traces were recorded; run the evaluation again",
              file=sys.stderr)
        return 1
    print(format_trace(rows[0]["trace"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
