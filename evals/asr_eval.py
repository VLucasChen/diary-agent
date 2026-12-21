"""Speech input: how well is a spoken entry transcribed, and does a wrong word reach the answer?

  python -m evals.asr_eval --dry-run           check the script and list the clips (no whisper)
  python -m evals.asr_eval                     transcribe every clip, score it, write results
  python -m evals.asr_eval --agent human       also ask the agent about each transcribed entry
  python -m evals.asr_eval --model ~/whisper-models/ggml-medium.en.bin --groups human \
                           --out results/summaries/asr-human-medium.json
                                               same clips, another model size, separate file

Clips are evals/audio/synthetic/<id>_<condition>.flac (macOS TTS, four conditions, see
evals/make_asr_audio.py) and evals/audio/human/<id>.flac, or <id>_<take>.flac for a later reading
of the same sentence, reported as its own condition "human-<take>" (a person reading the same text; not
committed, since they are someone's voice, so only the synthetic clips can be re-run from a
checkout. The human transcripts and scores are in results/summaries/asr.json and the
asr-human-*.json files beside it).
The reference for each clip is its entry's `text` in evals/asr_script.json.

Per clip:
  WER              word error rate: substitutions + deletions + insertions, over reference
                   words, after both texts go through the same normalisation (lower case,
                   punctuation off, hyphens split, contractions expanded, number words to
                   digits, ordinal words to 1st/2nd/...). Without the number rule every "3"
                   whisper writes as "three" would count as an error.
  lost critical    the entry's critical phrases (negations, numbers, sides) that no longer
                   appear verbatim in the normalised transcript. WER treats "no" -> "the"
                   as one error in sixteen; this column says the meaning flipped.
  confidence       every word's whisper probability, and whether that word is wrong (not in
                   the alignment as a match). Across all clips this gives, for a threshold,
                   how many wrong words fall below it and how many right words do too.

With --agent, each transcript becomes the diary entry for the script's date, the agent is
asked the entry's question, and every kept claim that cites that entry is checked against
the alignment: a claim is TAINTED if its quote covers a transcription error, and CRITICALLY
tainted if the error it covers is where a critical phrase was lost ("exercise" for
"exercises" taints; "spelling" for "swelling" is critical). A second, finer level asks
whether the claim's own statement CARRIES a word the transcription introduced (a wrong
word that is nowhere in the reference): a quote can be tainted while the statement says
"the wording is garbled". That is the number this evaluation exists for: the verifier
proves the quote is in the transcript, so a transcription error passes it and reaches the
clinician as a verified claim.

--rescore FILE recomputes every derived number in a results file from the stored
transcripts and claims, so the scoring can change without paying for the run again.
--agent-runs FILE... prints, per condition, the mean and range of the agent counts across
several runs (the model is not deterministic; one run is one sample).

Synthetic clips are TTS: spoken too well to stand in for a patient, but the same sentence
exists in four conditions, so a lost word can be blamed on the condition or the sentence.
Human clips are one speaker reading a script, once. Neither is patient speech. Read the
numbers as "what this model does to these sentences", not as an accuracy rate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

from agent.corpus import Diary, Entry, load_diary
from agent.transcribe import Transcript, TranscribeError, Word, transcribe

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "evals" / "asr_script.json"
AUDIO = ROOT / "evals" / "audio"
DIARY = ROOT / "data" / "synthetic_diary.json"
RESULTS = ROOT / "results" / "summaries" / "asr.json"
CONDITIONS = ("clean", "noise", "fast", "phone")

# ---- normalisation -------------------------------------------------------------------

UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
         "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
            "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
            "nineteenth": 19, "twentieth": 20, "thirtieth": 30}
CONTRACTIONS = {"can't": "cannot", "won't": "will not", "shan't": "shall not", "i'm": "i am",
                "it's": "it is", "that's": "that is", "there's": "there is", "he's": "he is",
                "she's": "she is", "i've": "i have", "we've": "we have", "they've": "they have",
                "i'd": "i would", "i'll": "i will", "didn't": "did not", "doesn't": "does not",
                "don't": "do not", "isn't": "is not", "wasn't": "was not", "weren't": "were not",
                "haven't": "have not", "hasn't": "has not", "couldn't": "could not",
                "wouldn't": "would not", "shouldn't": "should not"}


def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def normalise(text: str) -> list[str]:
    """Tokens for scoring. The same function runs on the reference and on the transcript,
    so it can only hide differences of writing, never a different word."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(\w)-(\w)", r"\1 \2", text)            # follow-up -> follow up
    text = re.sub(r"(\d)%", r"\1 percent", text)
    words = re.findall(r"[a-z0-9']+", text)
    words = [CONTRACTIONS.get(w, w) for w in words]
    words = " ".join(words).split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in TENS and i + 1 < len(words) and words[i + 1] in UNITS and UNITS[words[i + 1]] < 10:
            out.append(str(TENS[w] + UNITS[words[i + 1]]))
            i += 2
        elif w in TENS and i + 1 < len(words) and words[i + 1] in ORDINALS and ORDINALS[words[i + 1]] < 10:
            out.append(ordinal(TENS[w] + ORDINALS[words[i + 1]]))
            i += 2
        elif w in TENS or w in UNITS:
            out.append(str(TENS.get(w, UNITS.get(w))))
            i += 1
        elif w in ORDINALS:
            out.append(ordinal(ORDINALS[w]))
            i += 1
        elif re.fullmatch(r"\d+(st|nd|rd|th)", w):
            out.append(ordinal(int(re.match(r"\d+", w).group())))  # 3rd stays 3rd, 15TH -> 15th
            i += 1
        else:
            out.append(w.strip("'"))
            i += 1
    return [w for w in out if w]


# ---- alignment and WER -------------------------------------------------------------

def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment: a list of (op, ref_index, hyp_index) with op in
    match / sub / del / ins. Deletions have hyp_index None, insertions ref_index None."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = 0 if ref[i - 1] == hyp[j - 1] else 1
            cost[i][j] = min(cost[i - 1][j - 1] + same, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("match" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def wer(ref: list[str], hyp: list[str]) -> dict:
    ops = align(ref, hyp)
    counts = {op: sum(1 for o in ops if o[0] == op) for op in ("sub", "del", "ins")}
    errors = sum(counts.values())
    return {"wer": round(errors / len(ref), 4) if ref else None, "errors": errors,
            "ref_words": len(ref), **counts}


def wrong_hyp_indices(ops) -> set[int]:
    """Transcript word positions that are substitutions or insertions."""
    return {j for op, _, j in ops if op in ("sub", "ins") and j is not None}


def deletion_points(ops) -> set[int]:
    """Transcript positions where a reference word is missing just before them."""
    points, j = set(), 0
    for op, _, hj in ops:
        if op == "del":
            points.add(j)
        elif hj is not None:
            j = hj + 1
    return points


def find_span(hay: list[str], needle: list[str]) -> tuple[int, int] | None:
    if not needle or len(needle) > len(hay):
        return None
    for s in range(len(hay) - len(needle) + 1):
        if hay[s:s + len(needle)] == needle:
            return s, s + len(needle)
    return None


def find_span_loose(hay: list[str], needle: list[str], max_inserted: int = 1) -> tuple[int, int] | None:
    """find_span, but tolerating up to max_inserted extra tokens between the needle's words
    (not before the first or after the last). "second the follow up" still holds
    "second follow up"; "no pain keep theirs" does not hold "no painkillers"."""
    exact = find_span(hay, needle)
    if exact or not needle:
        return exact
    for s in range(len(hay)):
        if hay[s] != needle[0]:
            continue
        j, budget = s + 1, max_inserted
        for word in needle[1:]:
            while j < len(hay) and hay[j] != word and budget > 0:
                j, budget = j + 1, budget - 1
            if j >= len(hay) or hay[j] != word:
                break
            j += 1
        else:
            return s, j
    return None


def lost_critical(critical: list[str], hyp_tokens: list[str]) -> list[str]:
    """Critical phrases that are not in the transcript, allowing one inserted token inside the
    phrase (a comma's "the", an "er"): the meaning survives that, and the exact rule counted
    "Second, the follow-up" as a lost "second follow-up"."""
    return [c for c in critical if find_span_loose(hyp_tokens, normalise(c)) is None]


def quote_tainted(quote: str, hyp_tokens: list[str], ops) -> bool | None:
    """Does a (verbatim) quote from the transcript cover a transcription error?
    None if the quote cannot be located in the transcript."""
    span = find_span(hyp_tokens, normalise(quote))
    if span is None:
        return None
    s, e = span
    if any(s <= j < e for j in wrong_hyp_indices(ops)):
        return True
    return any(s < p < e for p in deletion_points(ops))


def critical_hyp_region(critical: str, ref_tokens: list[str], ops) -> tuple[int, int] | None:
    """Where a critical phrase of the reference landed in the transcript: the smallest
    transcript span covering every reference word of the phrase (matched, substituted or,
    if deleted, the position the deletion sits at). None if the phrase is not in the reference."""
    span = find_span(ref_tokens, normalise(critical))
    if span is None:
        return None
    rs, re_ = span
    lo, hi, j = None, None, 0
    for op, ri, hj in ops:
        if hj is not None:
            j = hj
        if ri is not None and rs <= ri < re_:
            pos = hj if hj is not None else j + (1 if op == "del" and lo is not None else 0)
            lo = pos if lo is None else min(lo, pos)
            hi = pos + 1 if hi is None else max(hi, pos + 1)
    return (lo, hi) if lo is not None else None


def quote_covers_lost_critical(quote: str, lost: list[str], ref_tokens: list[str], hyp_tokens: list[str],
                               ops) -> bool:
    """Tainted in the way that matters: the quote covers the place where a critical phrase
    (negation, number, side) was mis-transcribed. 'exercise' for 'exercises' taints a quote
    too, but does not flip its meaning; this separates the two."""
    span = find_span(hyp_tokens, normalise(quote))
    if span is None:
        return False
    s, e = span
    for c in lost:
        region = critical_hyp_region(c, ref_tokens, ops)
        if region and region[0] < e and s < region[1]:
            return True
    return False


# ---- confidence ------------------------------------------------------------------

def word_verdicts(transcript: Transcript, ref_tokens: list[str]) -> list[dict]:
    """Each whisper word with its probability and whether it is right. Whisper's words are
    aligned to the normalised transcript tokens by position after normalising each word on
    its own; a word that normalises to several tokens (twenty-six) counts as right only if
    all of them match."""
    hyp_tokens: list[str] = []
    spans: list[tuple[int, int]] = []
    for w in transcript.words:
        toks = normalise(w.text)
        spans.append((len(hyp_tokens), len(hyp_tokens) + len(toks)))
        hyp_tokens.extend(toks)
    ops = align(ref_tokens, hyp_tokens)
    wrong = wrong_hyp_indices(ops)
    out = []
    for w, (s, e) in zip(transcript.words, spans):
        if s == e:                       # punctuation-only word, nothing to judge
            continue
        out.append({"word": w.text, "p": round(w.p, 3), "wrong": any(s <= j < e for j in wrong)})
    return out


def confidence_table(verdicts: list[dict], thresholds=(0.3, 0.5, 0.7, 0.9)) -> list[dict]:
    rows = []
    wrong = [v for v in verdicts if v["wrong"]]
    right = [v for v in verdicts if not v["wrong"]]
    for t in thresholds:
        rows.append({"threshold": t,
                     "wrong_below": sum(1 for v in wrong if v["p"] < t), "wrong_total": len(wrong),
                     "right_below": sum(1 for v in right if v["p"] < t), "right_total": len(right)})
    return rows


# ---- clips ---------------------------------------------------------------------------

def load_script() -> dict:
    return json.loads(SCRIPT.read_text(encoding="utf-8"))


def validate(script: dict) -> list[str]:
    problems = []
    ids = [e["id"] for e in script["entries"]]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    for e in script["entries"]:
        toks = normalise(e["text"])
        for c in e.get("critical", []):
            if find_span(toks, normalise(c)) is None:
                problems.append(f"{e['id']}: critical phrase {c!r} is not in the text after normalisation")
        for key in ("question", "pain", "mobility"):
            if key not in e:
                problems.append(f"{e['id']}: missing {key}")
    return problems


def find_clips(script: dict, groups: list[str]) -> list[dict]:
    """[{id, group, condition, path}] for every clip on disk that matches an entry.
    path is relative to the repository, so the results file carries no local directory."""
    ids = {e["id"] for e in script["entries"]}
    clips = []
    if "synthetic" in groups:
        for p in sorted((AUDIO / "synthetic").glob("*.flac")):
            id_, _, cond = p.stem.partition("_")
            if id_ in ids and cond in CONDITIONS:
                clips.append({"id": id_, "group": "synthetic", "condition": cond,
                              "path": str(p.relative_to(ROOT))})
    if "human" in groups:
        for p in sorted((AUDIO / "human").glob("*.flac")):
            id_, _, take = p.stem.partition("_")
            if id_ in ids:
                # <id>.flac is the first take ("human"); <id>_b.flac a later one ("human-b")
                cond = "human" + (f"-{take}" if take else "")
                clips.append({"id": id_, "group": "human", "condition": cond,
                              "path": str(p.relative_to(ROOT))})
    return clips


def score_clip(entry: dict, transcript: Transcript) -> dict:
    ref, hyp = normalise(entry["text"]), normalise(transcript.text)
    ops = align(ref, hyp)
    return {"transcript": transcript.text, **wer(ref, hyp),
            "lost_critical": lost_critical(entry.get("critical", []), hyp),
            "words": word_verdicts(transcript, ref), "_ref": ref, "_ops": ops, "_hyp": hyp}


# ---- the agent on a transcribed entry -----------------------------------------------

# Function words cannot carry a mis-heard fact into a statement, so a wrong "that" or "but" is
# not counted as introduced. Negations ("no", "not", "never") are facts and stay in.
FUNCTION_WORDS = set("""a an the this that these those and but or so if in on at to of for from by with as
    is was were be been being am are has have had do did does will would shall should can could may might
    must it its they them their he she his her him i me my we us our you your there here then than""".split())


def introduced_words(ref: list[str], hyp: list[str], ops, regions: list[tuple[int, int]] | None = None) -> set[str]:
    """Transcript words that are errors and occur nowhere in the reference: what the
    transcription put into the patient's mouth ("flight", "spelling", "depth"). A wrong "the"
    is not one when the reference has a "the" elsewhere, and function words are left out, so
    this undercounts rather than flags common words. With regions, only errors inside those
    transcript spans."""
    wrong = wrong_hyp_indices(ops)
    if regions is not None:
        wrong = {j for j in wrong if any(lo <= j < hi for lo, hi in regions)}
    return {hyp[j] for j in wrong} - set(ref) - FUNCTION_WORDS


def judge_claims(claims: list, date: str, scored: dict, lost: list[str]) -> tuple[int, int, int, list[dict]]:
    """(claims citing the entry, tainted, critically tainted, details) for the agent's kept
    claims against one transcript's alignment.

    Two levels. The quote level (tainted / critical_tainted) asks whether the quoted span
    contains an error: a sentence-long quote with one wrong word is tainted, which says the
    claim rests on bad text, not that the claim repeats it. The statement level
    (statement_carries_error / statement_carries_lost_critical) asks whether the claim's own
    words contain a word the transcription introduced: "used the stick on the stairs, not on
    the flight" carries "flight"; a claim that says "the wording is garbled" and quotes the
    garble does not. Carrying a word is still not asserting it ("'No spelling' is most likely
    a typo for swelling" carries "spelling"), so the statement level is the upper bound on
    what reached the reader, and the hedged cases need reading."""
    ref, hyp, ops = scored["_ref"], scored["_hyp"], scored["_ops"]
    regions = [r for r in (critical_hyp_region(c, ref, ops) for c in lost) if r]
    introduced = introduced_words(ref, hyp, ops)
    introduced_critical = introduced_words(ref, hyp, ops, regions)
    cited = tainted = critical = 0
    details = []
    for c in claims:
        quotes = [cit["quote"] for cit in c["citations"] if cit["date"] == date]
        if not quotes:
            continue
        cited += 1
        verdicts = [quote_tainted(q, hyp, ops) for q in quotes]
        is_tainted = any(v is True for v in verdicts)
        is_critical = any(quote_covers_lost_critical(q, lost, ref, hyp, ops) for q in quotes)
        tainted += is_tainted
        critical += is_critical
        said = set(normalise(c["statement"]))
        details.append({"statement": c["statement"], "quotes": quotes, "tainted": is_tainted,
                        "critical_tainted": is_critical,
                        "statement_carries_error": sorted(said & introduced),
                        "statement_carries_lost_critical": sorted(said & introduced_critical),
                        "unlocated": any(v is None for v in verdicts)})
    return cited, tainted, critical, details


def carried_counts(details: list[dict]) -> dict:
    return {"claims_carrying_error": sum(1 for d in details if d["statement_carries_error"]),
            "claims_carrying_lost_critical": sum(1 for d in details if d["statement_carries_lost_critical"])}


def agent_on_transcript(entry: dict, date: str, scored: dict, llm, max_steps: int = 8) -> dict:
    from agent.agent import run_agent  # imported here so --dry-run needs no model code
    base = load_diary(DIARY)
    diary = Diary(base.patient_id, base.entries + (Entry(date, entry["pain"], entry["mobility"], scored["transcript"]),))
    t0 = time.time()
    r = run_agent(entry["question"], diary, llm, max_steps=max_steps)
    cited, tainted, critical, details = judge_claims(r.claims, date, scored, scored["lost_critical"])
    return {"question": entry["question"], "finished": r.finished, "claims_citing_entry": cited,
            "tainted_claims": tainted, "critical_tainted_claims": critical, **carried_counts(details),
            "claims": details, "steps": r.steps, "tokens": r.input_tokens + r.output_tokens, "seconds": round(time.time() - t0, 1)}


def rescore(path: Path, script: dict) -> dict:
    """Recompute every derived field of a results file from its stored transcripts and claims,
    without whisper or a model. For when the scoring changes after an expensive run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = {e["id"]: e for e in script["entries"]}
    for row in data["clips"]:
        entry = entries[row["id"]]
        words = tuple(Word(w["word"], w["p"], 0, 0) for w in row["words"])
        scored = score_clip(entry, Transcript(row["transcript"], words))
        row.update({k: v for k, v in scored.items() if not k.startswith("_")})
        if row.get("agent"):
            claims = [{"statement": c["statement"], "citations": [{"date": script["date"], "quote": q} for q in c["quotes"]]}
                      for c in row["agent"]["claims"]]
            cited, tainted, critical, details = judge_claims(claims, script["date"], scored, scored["lost_critical"])
            row["agent"].update({"claims_citing_entry": cited, "tainted_claims": tainted,
                                 "critical_tainted_claims": critical, **carried_counts(details), "claims": details})
    data["summary"] = summarise(data["clips"])
    return data


# ---- main ----------------------------------------------------------------------------

AGENT_KEYS = ("claims_citing_entry", "tainted_claims", "critical_tainted_claims",
              "claims_carrying_error", "claims_carrying_lost_critical")


def agent_runs(paths: list[Path]) -> dict:
    """{condition: {key: {"runs": [..], "mean": x, "min": a, "max": b}, "tokens": {...}}} across
    results files that each hold one agent run (a condition missing from a file is skipped)."""
    out: dict[str, dict] = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for cond, s in data["summary"].items():
            if "agent" not in s:
                continue
            slot = out.setdefault(cond, {k: [] for k in AGENT_KEYS + ("tokens",)})
            for k in AGENT_KEYS:
                slot[k].append(s["agent"].get(k))
            slot["tokens"].append(sum(c["agent"]["tokens"] for c in data["clips"]
                                      if c["condition"] == cond and c.get("agent")))
    return {cond: {k: {"runs": v, "mean": round(sum(v) / len(v), 1), "min": min(v), "max": max(v)}
                   for k, v in slot.items() if v and None not in v}
            for cond, slot in out.items()}


def print_agent_runs(table: dict) -> None:
    for cond, keys in table.items():
        n = len(next(iter(keys.values()))["runs"])
        print(f"{cond}: {n} run{'s' if n != 1 else ''}")
        for k, v in keys.items():
            spread = f"{v['min']}" if v["min"] == v["max"] else f"{v['min']}–{v['max']}"
            print(f"  {k:32} mean {v['mean']:>8}  range {spread:>14}  {v['runs']}")


def summarise(rows: list[dict]) -> dict:
    by_cond: dict[str, dict] = {}
    conds = list(CONDITIONS) + sorted({r["condition"] for r in rows} - set(CONDITIONS))
    for cond in conds:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        verdicts = [v for r in sub for v in r["words"]]
        agent_rows = [r["agent"] for r in sub if r.get("agent")]
        by_cond[cond] = {
            "clips": len(sub),
            "mean_wer": round(sum(r["wer"] for r in sub) / len(sub), 4),
            "clips_with_errors": sum(1 for r in sub if r["errors"]),
            "clips_with_lost_critical": sum(1 for r in sub if r["lost_critical"]),
            "lost_critical_phrases": sum(len(r["lost_critical"]) for r in sub),
            "confidence": confidence_table(verdicts),
            **({"agent": {"clips": len(agent_rows),
                          "claims_citing_entry": sum(a["claims_citing_entry"] for a in agent_rows),
                          "tainted_claims": sum(a["tainted_claims"] for a in agent_rows),
                          "critical_tainted_claims": sum(a.get("critical_tainted_claims", 0) for a in agent_rows),
                          "claims_carrying_error": sum(a.get("claims_carrying_error", 0) for a in agent_rows),
                          "claims_carrying_lost_critical": sum(a.get("claims_carrying_lost_critical", 0) for a in agent_rows),
                          "unfinished": sum(1 for a in agent_rows if not a["finished"])}}
               if agent_rows else {}),
        }
    return by_cond


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="validate the script and list clips; no whisper")
    ap.add_argument("--groups", default="synthetic,human", help="comma list of synthetic,human")
    ap.add_argument("--agent", metavar="GROUP", help="run the agent on each transcribed clip of this group")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--model", metavar="GGML", help="whisper.cpp model file; default is $DIARY_AGENT_WHISPER_MODEL. "
                    "Pair it with --out so a second model does not overwrite the first run")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--rescore", metavar="RESULTS", help="recompute the scores in an existing results file; no whisper, no model")
    ap.add_argument("--agent-runs", metavar="RESULTS", nargs="+",
                    help="mean and range of the agent counts across these results files")
    args = ap.parse_args(argv)
    if args.agent_runs:
        print_agent_runs(agent_runs([Path(f) for f in args.agent_runs]))
        return 0

    script = load_script()
    problems = validate(script)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.rescore:
        data = rescore(Path(args.rescore), script)
        Path(args.rescore).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print_summary(data["summary"])
        print(f"rescored {args.rescore}")
        return 0
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    clips = find_clips(script, groups)
    if args.dry_run:
        print(f"script ok: {len(script['entries'])} entries; {len(clips)} clips: "
              + ", ".join(f"{c}={sum(1 for x in clips if x['condition'] == c)}"
                          for c in dict.fromkeys([*CONDITIONS, *(x["condition"] for x in clips)])
                          if any(x["condition"] == c for x in clips)))
        return 0
    if not clips:
        print("no clips found; run python -m evals.make_asr_audio", file=sys.stderr)
        return 1

    llm = None
    if args.agent:
        from agent.llm import LLMError, make_llm
        try:
            llm = make_llm()
        except LLMError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    entries = {e["id"]: e for e in script["entries"]}
    rows = []
    for clip in clips:
        entry = entries[clip["id"]]
        try:
            t = transcribe(ROOT / clip["path"], model=args.model)
        except TranscribeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        scored = score_clip(entry, t)
        row = {**clip, "reference": entry["text"], "model": t.model,
               **{k: v for k, v in scored.items() if not k.startswith("_")}}
        flag = f"  LOST {scored['lost_critical']}" if scored["lost_critical"] else ""
        print(f"{clip['id']} {clip['condition']:<6} WER {scored['wer']:.3f} ({scored['errors']}/{scored['ref_words']}){flag}")
        if llm and clip["group"] == args.agent:
            row["agent"] = agent_on_transcript(entry, script["date"], scored, llm, args.max_steps)
            a = row["agent"]
            print(f"    agent: {a['claims_citing_entry']} claims cite the entry, {a['tainted_claims']} tainted "
                  f"({a['critical_tainted_claims']} on a lost critical phrase), {a['steps']} steps, {a['tokens']} tokens")
        rows.append(row)

    summary = summarise(rows)
    out = {"model": rows[0]["model"] if rows else "", "date": time.strftime("%Y-%m-%d"),
           "agent_group": args.agent, "summary": summary, "clips": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print_summary(summary)
    print(f"wrote {args.out}")
    return 0


def print_summary(summary: dict) -> None:
    for cond, s in summary.items():
        line = (f"{cond:<6} {s['clips']} clips  mean WER {s['mean_wer']:.3f}  "
                f"with errors {s['clips_with_errors']}  lost critical {s['clips_with_lost_critical']}")
        if "agent" in s:
            a = s["agent"]
            line += (f"  | agent: {a['tainted_claims']}/{a['claims_citing_entry']} claims tainted, "
                     f"{a['critical_tainted_claims']} on a lost critical phrase; "
                     f"{a.get('claims_carrying_error', '?')} statements carry an introduced word, "
                     f"{a.get('claims_carrying_lost_critical', '?')} a critical one")
        print(line)


if __name__ == "__main__":
    raise SystemExit(main())
