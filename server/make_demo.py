"""Write the answers the web demo shows without a server or an API key.

  python3 -m server.make_demo --live     # record real answers with the configured model (the committed demo)
  python3 -m server.make_demo            # scripted: no key, no cost; replaces the recording

Both modes run the real agent loop, tools, verifier and judge code, and save exactly what
POST /api/ask would return, so the demo cannot drift from the API's shape. The committed
answers.json is a live recording (see its "source"); CI checks a scripted file by
regenerating it, and a recorded one only for shape.

Scripted mode replays the model's side. The tool calls and the per-step token counts and
timings are copied from the recorded evaluation run with the judge (claude-sonnet-5-5,
2026-12-11, results/judge_agent.json, questions q3, q7 and q6). That run saved only some
wording: the agent's three notes and the flagged q3 statement with its judge reason are real.
The first q7 statement is from an earlier run the same day (results/judge_agent_v1.json), in
which the judge, not yet shown the scores, flagged it. The other claims and judge reasons
were written for the demo. The page says it is a demo.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from agent.agent import run_agent
from agent.corpus import load_diary
from agent.llm import ScriptedLLM, make_llm

from .app import DEFAULT_DIARY, answer_payload

OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "src" / "demo"
RECORDED_MODEL = "claude-sonnet-5-5"


def _usage(total: int, cache_read: int, output: int) -> dict:
    # Anthropic reports uncached input separately from cache reads.
    return {"input_tokens": total - cache_read, "cache_read_input_tokens": cache_read,
            "output_tokens": output}


def _step(calls: list[tuple[str, dict]], total: int, cache_read: int, output: int) -> dict:
    return {"content": [{"type": "tool_use", "id": f"call_{i}", "name": name, "input": args}
                        for i, (name, args) in enumerate(calls, 1)],
            "stop_reason": "tool_use", "usage": _usage(total, cache_read, output)}


def _verdict(verdict: str, reason: str, total: int, output: int) -> dict:
    return {"content": [{"type": "tool_use", "id": "v", "name": "record_verdict",
                         "input": {"verdict": verdict, "reason": reason}}],
            "stop_reason": "tool_use", "usage": _usage(total, 0, output)}


# (question, scripted replies, recorded model_ms per step)
SCRIPTS = [
    ("Did the physiotherapy exercises change, and how did the patient respond?", [
        _step([("search_entries", {"query": "physiotherapy exercises changed", "limit": 10}),
               ("search_entries", {"query": "physio new exercises", "limit": 10})], 1352, 1348, 152),
        _step([("submit_answer", {
            "note": ("The diary records one explicit change by the physio (single leg raises, "
                     "2026-09-20). The patient's response was mixed: initial soreness but "
                     "persistence, then easier bending, one skipped day with low mood, then a "
                     "return to the full set with extra reps. The diary does not say whether the "
                     "later entries are linked to the change."),
            "claims": [
                {"statement": ("On 2026-09-20 the physio added single leg raises; the patient was "
                               "sore the next morning but kept going."),
                 "citations": [{"date": "2026-09-20",
                                "quote": ("Physio changed the exercises to include single leg raises. "
                                          "Sore the next morning but I kept going.")}]},
                {"statement": ("On 2026-09-23 the patient did the exercise sheet twice and wrote "
                               "that bending was getting a bit easier."),
                 "citations": [{"date": "2026-09-23",
                                "quote": "Did the exercise sheet twice today. Bending is getting a bit easier."}]},
                {"statement": "On 2026-09-25 the patient skipped the exercises and felt hopeless.",
                 "citations": [{"date": "2026-09-25", "quote": "Skipped the exercises. Feels hopeless"}]},
                {"statement": "The patient later resumed the exercises, doing the full set with added reps.",
                 "citations": [{"date": "2026-10-06",
                                "quote": "Did the full set of exercises and added a few more reps."}]},
            ]})], 2614, 2612, 483),
        _verdict("supported", "The entry states both the change to single leg raises and the "
                 "soreness the next morning, and that the patient kept going.", 900, 58),
        _verdict("supported", "The entry says the sheet was done twice and bending is getting "
                 "a bit easier.", 900, 58),
        _verdict("supported", "The entry says the exercises were skipped and the patient feels "
                 "hopeless.", 900, 58),
        _verdict("not_supported", "The entry only says the patient did the full set and added a "
                 "few more reps; it doesn't say they had stopped the exercises and then resumed "
                 "them, so \"resumed\" adds something unstated.", 900, 58),
    ], [1385, 3385]),
    ("How did pain change between 2026-09-01 and 2026-10-12?", [
        _step([("pain_trend", {"start_date": "2026-09-01", "end_date": "2026-10-12"}),
               ("get_entry", {"date": "2026-09-01"}),
               ("get_entry", {"date": "2026-10-12"})], 1352, 1348, 184),
        _step([("submit_answer", {
            "note": ("Across the 42 entries in this window, pain went from 7 on the first day to 4 "
                     "on the last day. The mean was 5.05, the minimum 2 and the maximum 8, so it "
                     "was not a steady decline. Mobility rose from 1 to 8 over the same period. "
                     "I did not review the intermediate entries."),
            "claims": [
                {"statement": ("At the start of the period (2026-09-01) the patient recorded pain 7 "
                               "(mobility 1) and was resting with the leg raised."),
                 "citations": [{"date": "2026-09-01", "quote": "Rested most of the day with the leg raised."}]},
                {"statement": ("At the end of the period (2026-10-12) the patient recorded pain 4 "
                               "(mobility 8) and drove a short distance."),
                 "citations": [{"date": "2026-10-12",
                                "quote": "Drove a short distance and was careful at the junctions."}]},
            ]})], 1851, 1849, 427),
        _verdict("supported", "The entry logs pain 7 and mobility 1 and says the patient rested "
                 "with the leg raised.", 860, 51),
        _verdict("supported", "The entry logs pain 4 and mobility 8 and says the patient drove a "
                 "short distance.", 860, 52),
    ], [1542, 3221]),
    ("What medication is the patient taking?", [
        _step([("search_entries", {"query": "medication", "limit": 10}),
               ("search_entries", {"query": "pills tablets mg painkillers", "limit": 10})], 1339, 1335, 148),
        _step([("search_entries", {"query": "ibuprofen"}),
               ("search_entries", {"query": "took", "limit": 10})], 1557, 1555, 120),
        _step([("search_entries", {"query": "pain", "limit": 10})], 1747, 1745, 88),
        _step([("search_entries", {"query": "paracetamol codeine drug dose prescribed"}),
               ("search_entries", {"query": "physio"})], 1912, 1745, 142),
        _step([("submit_answer", {
            "note": ("I searched the diary for medication, pills, painkillers, ibuprofen, "
                     "paracetamol, codeine, dose and \"took\". None of the searches returned an "
                     "entry naming a medication the patient is taking, so the diary doesn't "
                     "answer this."),
            "claims": []})], 2192, 1910, 168),
    ], [1335, 1162, 1204, 1485, 1987]),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", action="store_true", help="call the configured model (costs money)")
    args = ap.parse_args(argv)
    diary = load_diary(DEFAULT_DIARY)

    answers = []
    for n, (question, replies, model_ms) in enumerate(SCRIPTS, 1):
        if args.live:
            llm = make_llm()
            model = getattr(llm, "model", None)
        else:
            llm, model = ScriptedLLM(replies), RECORDED_MODEL
        result = run_agent(question, diary, llm, judge=llm)
        if not args.live:
            for rec, ms in zip(result.trace, model_ms):
                rec["model_ms"] = ms
                for call in rec["calls"]:
                    if "ms" in call:
                        call["ms"] = 0  # local tool time varies by machine; keep the file stable
        answers.append({**answer_payload(f"demo{n}", question, result, model, "bm25"), "memory": []})
        print(f"{question}\n  {len(result.claims)} kept, {len(result.dropped)} dropped, "
              f"{len(result.flagged)} flagged, {result.steps} steps")

    source = ({"kind": "recorded", "model": answers[0]["model"], "date": date.today().isoformat(),
               "description": "Recorded answers from a live model run."}
              if args.live else
              {"kind": "scripted", "model": RECORDED_MODEL, "date": "2026-12-11",
               "description": ("Scripted answers run through the real verifier and judge code. "
                               "Tool calls, step and token counts are copied from a recorded run; "
                               "most claim wording and judge reasons were written for the demo.")})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "answers.json").write_text(
        json.dumps({"source": source, "answers": answers}, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "entries.json").write_text(
        json.dumps({"patient_id": diary.patient_id, "entries": [asdict(e) for e in diary.entries]},
                   indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR / 'answers.json'} and entries.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
