"""Write compact, committable summaries of evaluation runs.

The full result files (results/*.json) carry a per-step trace for every question and are
kept out of git. The README quotes their numbers, so this script writes a small summary
per run into results/summaries/, which IS committed: the run's summary block, one compact
row per question (scores, steps, tokens, cited dates, flags, every kept claim's statement
and citations when the run recorded them) and the SHA-256 of the source file, so a quoted
number can be traced to a file and a file to its summary.

  python3 -m evals.summarise_runs            # (re)write summaries for every file in MANIFEST
  python3 -m evals.summarise_runs --check    # exit 1 if a committed summary is stale

Runs 1 and 2 on the first diary (2026-12-06) left no file; their figures exist only in the
README. The BM25 single-citation run on the harder diary was overwritten before it was
copied, so it has no summary either.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "summaries"

# label -> (file, note). Labels are what the README calls the runs.
MANIFEST = {
    "v1-run3-bm25": ("latest.json", "First diary, run 3 (2026-12-07): BM25, tracing on, no judge"),
    "v1-run4-embed": ("embed.json", "First diary, run 4 (2026-12-07): embedding search"),
    "v1-run5-hybrid": ("hybrid.json", "First diary, run 5 (2026-12-08): hybrid search"),
    "v1-judge-cases-24": ("judge_v1.json", "Judge on 24 labelled claims, before the scores fix (2026-12-11)"),
    "v1-judge-cases-28": ("judge.json", "Judge on 28 labelled claims, after the scores fix (2026-12-11)"),
    "v1-judge-in-agent-first": ("judge_agent_v1.json", "First diary with --judge, first run: 2 false alarms (2026-12-11)"),
    "v1-judge-in-agent-second": ("judge_agent.json", "First diary with --judge, second run: 1 flag (2026-12-11)"),
    "v1-cache-on": ("cached.json", "Prompt caching comparison, cache on (2026-12-11)"),
    "v1-cache-off": ("uncached.json", "Prompt caching comparison, DIARY_AGENT_CACHE=0 (2026-12-11)"),
    "v2-retrieval": ("v2_retrieval.json", "Harder diary, retrieval only (2026-12-14)"),
    "v2-single-citation-embed": ("before-citations/v2_embed.json", "Harder diary, single-citation claims, embedding (2026-12-14)"),
    "v2-single-citation-hybrid": ("before-citations/v2_hybrid.json", "Harder diary, single-citation claims, hybrid (2026-12-14)"),
    "v2-multi-citation-bm25-first": ("after-citations/v2_bm25_run1_2227.json", "Harder diary, first multi-citation run, BM25 (2026-12-14 22:27)"),
    "v2-multi-citation-bm25-single": ("v2_bm25.json", "Harder diary, multi-citation, one run per retriever: BM25 (2026-12-14 22:39)"),
    "v2-multi-citation-embed-single": ("v2_embed.json", "Harder diary, multi-citation, one run per retriever: embedding"),
    "v2-multi-citation-hybrid-single": ("v2_hybrid.json", "Harder diary, multi-citation, one run per retriever: hybrid"),
}
for _r in ("bm25", "embed", "hybrid"):
    for _i in (1, 2, 3):
        MANIFEST[f"v2-multi-citation-{_r}-run{_i}"] = (
            f"v2_{_r}_run{_i}.json", f"Harder diary, multi-citation, three runs per retriever: {_r} run {_i} (2026-12-14)")
for _i in (1, 2, 3):
    MANIFEST[f"v1-multi-citation-bm25-run{_i}"] = (
        f"v1_bm25_run{_i}.json", f"First diary, multi-citation claims, judge on, BM25 run {_i} (2026-12-15)")
MANIFEST["v1-gemini-chat-run1"] = ("v1_gemini_run1.json", "First diary with the Gemini chat adapter as agent and judge (2026-12-15)")
for _i in (1, 2, 3):
    MANIFEST[f"conversations-run{_i}"] = (
        f"conversations_run{_i}.json", f"Three conversations of three turns, judge on, BM25, run {_i} (2026-12-15), before dates from earlier turns were exempt")
    MANIFEST[f"conversations-exempt-run{_i}"] = (
        f"conversations_v2_run{_i}.json", f"Three conversations of three turns, judge on, BM25, run {_i} (2026-12-15), dates established by earlier turns exempt")

for _b in (350, 600, 2500):
    for _i in (1, 2, 3):
        MANIFEST[f"long-conversation-budget{_b}-run{_i}"] = (
            f"long_b{_b}_run{_i}.json", f"Eight-turn conversation, recap budget {_b} chars, run {_i} (2026-12-15)")
for _i in (1, 2, 3):
    MANIFEST[f"long-conversation-budget350-notice-run{_i}"] = (
        f"long_b350_notice_run{_i}.json", f"Eight-turn conversation, budget 350, recap announces omitted turns, run {_i} (2026-12-15)")
MANIFEST["memory-eval"] = ("memory_eval.json", "Memory experiment: five runs per arm per case, BM25 (2026-12-15); rescored on the rejected wording")
MANIFEST["memory-eval-wrong"] = ("memory_eval_wrong.json", "Memory experiment with WRONG rejections: does the model drop a true claim to please the note? (2026-12-15)")
for _b in (600, 2500):
    for _i in (1, 2, 3):
        MANIFEST[f"longer-conversation-budget{_b}-run{_i}"] = (
            f"longer_b{_b}_run{_i}.json", f"Fourteen-turn conversation, recap budget {_b} chars, run {_i} (2026-12-15)")
for _r in ("bm25", "embed", "hybrid"):
    for _i in (1, 2, 3):
        MANIFEST[f"v2-code-checks-live-{_r}-run{_i}"] = (
            f"v2_live_{_r}_run{_i}.json", f"Harder diary with the code checks live (named-date drop, relation mark): {_r} run {_i} (2026-12-15)")

for _r in ("bm25", "embed", "hybrid"):
    for _i in (1, 2, 3):
        MANIFEST[f"v1-retriever-{_r}-run{_i}"] = (
            f"v1_cmp_{_r}_run{_i}.json", f"First diary, retriever comparison with the current code, judge off: {_r} run {_i} (2026-12-21)")
for _i in (1, 2, 3):
    MANIFEST[f"v2-repair-bm25-run{_i}"] = (
        f"v2_repair_run{_i}.json", f"Harder diary, judge on, BM25, with the repair turn for code-checked claims: run {_i} (2026-12-21)")
for _i in (2, 3):
    MANIFEST[f"v1-judge-cases-28-gemini-run{_i}"] = (
        f"judge_gemini_run{_i}.json", f"Judge on 28 labelled claims with gemini-3.5-flash-lite as judge, run {_i} (2026-12-22; run 1 died on a network timeout)")
    MANIFEST[f"v1-gemini-chat-run{_i}"] = (
        f"v1_gemini_run{_i}.json", f"First diary with the Gemini chat adapter as agent and judge, run {_i} (2026-12-22)")
for _i in (1, 2, 3):
    MANIFEST[f"v2-embed-threshold-0.65-run{_i}"] = (
        f"v2_embed_t065_run{_i}.json", f"Harder diary, embedding search with similarity threshold 0.65, judge on: run {_i} (2026-12-22)")
MANIFEST["memory-eval-reworded"] = ("memory_eval_reworded.json", "Memory experiment with the question asked in other words (ask), five runs per arm, BM25 (2026-12-22)")
MANIFEST["memory-recall-check"] = ("memory_recall_check.json", "Memory recall rule alone: rewordings and distractor questions, no model (2026-12-22, after the generic-word fix)")
MANIFEST["threshold-sweep-v1"] = ("threshold_sweep_v1.json", "Embedding similarity threshold sweep from the cache, first diary (2026-12-22)")
MANIFEST["threshold-sweep-v2"] = ("threshold_sweep_v2.json", "Embedding similarity threshold sweep from the cache, harder diary (2026-12-22)")
for _i in (2, 3):
    MANIFEST[f"v1-judge-cases-28-run{_i}"] = (
        f"judge_run{_i}.json", f"Judge on 28 labelled claims, repeat run {_i} (2026-12-21)")

ROW_KEYS = ("id", "finished", "claims", "verified", "precision", "recall", "steps", "tokens", "cache_read",
            "cost", "seconds", "cited", "abstained", "metrics_returned", "trap_cited", "trap_only_claims",
            "judge_tokens", "kept", "dropped", "flagged", "code_flagged", "label", "verdict", "reason", "kind",
            "conversation", "turn", "context_chars", "recap_turns", "recap_full", "searched", "retrieved_this_turn",
            "repair")


def compact_row(row: dict) -> dict:
    out = {k: row[k] for k in ROW_KEYS if k in row}
    if "trace" in row:
        out["tool_calls"] = sum(len(s.get("calls", [])) for s in row["trace"])
    return out


def summarise(path: Path, label: str, note: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if "rows" in data and "summary" in data:   # an agent or judge-case run
        return {"label": label, "note": note, "source": path.name, "sha256": digest,
                "summary": data["summary"], "rows": [compact_row(r) for r in data["rows"]]}
    return {"label": label, "note": note, "source": path.name, "sha256": digest, "summary": data}


def index_lines(summaries: list[dict]) -> list[str]:
    lines = ["# Evaluation run summaries", "",
             "Written by `python3 -m evals.summarise_runs` from the full result files, which are not committed.",
             "Each file holds the run's summary block, a compact row per question and the SHA-256 of its source.", "",
             "| Label | Note | Model | Retriever | Questions | Precision | Recall | Flags | Tokens | Cost |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        m = s["summary"] if isinstance(s["summary"], dict) else {}
        def g(k):
            v = m.get(k)
            return "" if v is None else (f"{v:,}" if isinstance(v, int) and k == "total_tokens" else str(v))
        lines.append(f"| `{s['label']}` | {s['note']} | {g('model')} | {g('retriever')} | {g('questions') or g('cases')} | "
                     f"{g('citation_precision')} | {g('mean_gold_recall')} | {g('judge_flagged')} | {g('total_tokens')} | "
                     f"{g('cost_usd')} |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report summaries that are missing or stale")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    written, stale, missing = [], [], []
    for label, (rel, note) in MANIFEST.items():
        src = RESULTS / rel
        if not src.exists():
            missing.append(label)
            continue
        s = summarise(src, label, note)
        dst = OUT / f"{label}.json"
        text = json.dumps(s, indent=1, ensure_ascii=False) + "\n"
        if args.check:
            if not dst.exists() or json.loads(dst.read_text(encoding="utf-8")).get("sha256") != s["sha256"]:
                stale.append(label)
        else:
            dst.write_text(text, encoding="utf-8")
        written.append(s)
    if not args.check:
        (OUT / "README.md").write_text("\n".join(index_lines(written)) + "\n", encoding="utf-8")
    print(f"{len(written)} summaries{' checked' if args.check else ' written'}; "
          f"{len(missing)} source file(s) not present locally: {', '.join(missing) or '-'}")
    if stale:
        print("stale or missing summaries: " + ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
