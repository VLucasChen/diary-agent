# Evaluation: method, runs and caveats

The long form of the [Evaluation table in the README](../README.md#evaluation): one section per run, in the
order they were done, each with what was measured, the numbers, and what they do not show. Summaries of every
run are in [`results/summaries/`](../results/summaries/); the scripts are under [`evals/`](../evals/).

- [End to end, live model](#end-to-end-live-model)
- [Embedding and hybrid search inside the agent (runs 4 and 5)](#embedding-and-hybrid-search-inside-the-agent-runs-4-and-5)
- [What the trace showed](#what-the-trace-showed)
- [Judge, prompt caching and sign-off (2026-12-11)](#judge-prompt-caching-and-sign-off-2026-12-11)
- [A harder diary (v2, 2026-12-14)](#a-harder-diary-v2-2026-12-14)
- [The first diary again, three runs with multi-citation claims (2026-12-15)](#the-first-diary-again-three-runs-with-multi-citation-claims-2026-12-15)
- [Code checks before the judge (2026-12-15)](#code-checks-before-the-judge-2026-12-15)
- [The Gemini chat adapter, live for the first time (2026-12-15)](#the-gemini-chat-adapter-live-for-the-first-time-2026-12-15)
- [Conversations: follow-up questions (2026-12-15)](#conversations-follow-up-questions-2026-12-15)
- [When the recap runs out of room (2026-12-15)](#when-the-recap-runs-out-of-room-2026-12-15)
- [Does memory change the answer? (2026-12-15)](#does-memory-change-the-answer-2026-12-15)
- [Speech input: what transcription does to a diary entry (2026-12-21)](#speech-input-what-transcription-does-to-a-diary-entry-2026-12-21)
- [The retriever comparison and the judge cases, three runs each (2026-12-21)](#the-retriever-comparison-and-the-judge-cases-three-runs-each-2026-12-21)
- [The repair turn, live (2026-12-21)](#the-repair-turn-live-2026-12-21)
- [A second model: Gemini as judge and as agent, three runs (2026-12-22)](#a-second-model-gemini-as-judge-and-as-agent-three-runs-2026-12-22)
- [Memory recall: rewordings and a fix (2026-12-22)](#memory-recall-rewordings-and-a-fix-2026-12-22)
- [Embedding search with a similarity threshold (2026-12-22)](#embedding-search-with-a-similarity-threshold-2026-12-22)
- [Retrieval only, no model](#retrieval-only-no-model)

### End to end, live model

`claude-sonnet-5-5`, 2026-12-06, `python3 -m evals.run_evals`. Run 1 used the original prompt and 7 questions. Run 2
added one prompt rule (stop after two or three differently worded searches find nothing) and two new abstain
questions, q8 and q9, written before run 2 and not used to choose the rule.

Run 3 repeated run 2's setup on 2026-12-07 with tracing on.

| Question | Kind | Run 1: kept/made, steps, tokens | Run 2 | Run 3 |
|---|---|---|---|---|
| q1 | dated event | 1/1, 3, 5,734 | 1/1, 3, 6,010 | 1/1, 3, 5,853 |
| q2 | dated event | 1/1, 2, 2,871 | 1/1, 2, 3,000 | 1/1, 2, 3,191 |
| q3 | dated event | 5/5, 2, 4,196 | 4/4, 2, 4,070 | 5/5, 2, 4,120 |
| q4 | dated event | 1/1, 3, 5,518 | 1/1, 3, 5,699 | 1/1, 3, 5,853 |
| q5 | dated event | 2/2, 3, 6,051 | 1/1, 3, 5,319 | 1/1, 3, 5,615 |
| q6 | not in diary, must abstain | abstained, **8**, **19,363** | abstained, **6**, **10,892** | abstained, **5**, **8,101** |
| q7 | needs computed pain stats | 2/2 + stats, 2, 3,174 | 2/2 + stats, 2, 3,222 | 2/2 + stats, 2, 3,209 |
| q8 | not in diary, must abstain | not asked | abstained, 3, 5,092 | abstained, 3, 4,794 |
| q9 | not in diary, must abstain | not asked | abstained, 3, 3,988 | abstained, 3, 3,984 |

All three runs: citation precision 1.0 and gold recall 1.0 on q1 to q5.

- **The rule did what it was for.** q6 went from the last allowed step to 6 and used 44% fewer tokens, the two new
  abstain questions stopped after 3 steps, and q1 to q5 stayed correct, so the rule did not make the model give up on
  questions that have an answer.
- **Only partly followed,** and the trace shows how (below): the model asks for several searches per step, so q6's
  5 steps in run 3 held 7 searches.
- **One run each.** Output varies between runs (q3 and q5 cited a different number of entries), so small differences
  in steps or tokens are noise.

### Embedding and hybrid search inside the agent (runs 4 and 5)

`python3 -m evals.run_evals --retriever embed` (run 4, 2026-12-07) and `--retriever hybrid` (run 5, 2026-12-08):
same model, prompt and questions as run 3; only the search tool changed (and its description, which tells the model
that results always come back and it must judge relevance). Steps / tool calls (counting the final
`submit_answer`) / tokens:

| Question | Run 3, BM25 | Run 4, embeddings | Run 5, hybrid |
|---|---|---|---|
| q1 to q5 (answerable) | all correct; 13, 20, 24,632 | all correct; 11, 16, 23,734 | all correct; 12, 17, 26,612 |
| q6 (abstain) | abstained; 5, 8, 8,101 | abstained; 3, 4, 7,025 | abstained; 3, 4, 7,014 |
| q7 (stats) | correct; 2, 4, 3,209 | correct; 2, 4, 3,387 | correct; 2, 4, 3,357 |
| q8 (abstain) | abstained; 3, 5, 4,794 | abstained; 3, 4, 7,253 | abstained; 3, 4, 5,603 |
| q9 (abstain) | abstained; 3, 4, 3,984 | abstained; 2, 3, 3,245 | abstained; 3, 4, 5,561 |
| **Total** | **41 calls, 44,720 tokens** | **31 calls, 44,644 tokens** | **33 calls, 48,147 tokens** |

Citation precision and gold recall stayed 1.0 in all three.

One run each. The comparison was repeated three times per retriever with the current code on 2026-12-21
([below](#the-retriever-comparison-and-the-judge-cases-three-runs-each-2026-12-21)); the direction held, the
margins moved.

- **The abstain questions still abstain** without the "0 results" signal. The model read what came back and
  rejected it: for q8 its note names the closest entry (a physio visit) and explains why it is not an answer, rather
  than citing it.
- **Fewer searches, same cost.** Tool calls fell by a quarter and q6 needed 3 searches instead of 7, with no
  sanity-check search (a search that returns entries shows the tool works). But every embedding search returns full
  entries, usually 10 because the model asks for the maximum, so each one costs more input tokens. q8 went up 51%.
  Total tokens did not move.
- **The hybrid cost the most and gained nothing,** matching the retrieval evaluation: BM25's extra hits are noise the
  model has to read. It also shows the verifier's gap. For q9 (weight) the hybrid returned "Leg felt heavy"; the model
  rejected it ("describes a sensation and not body weight"), but had it cited that entry, the quote is real and would
  have passed verification. Here the model's judgement, not the code, kept the answer clean.
- **What it would take to cut cost too:** a similarity threshold so irrelevant entries are not returned, or a lower
  result cap. Both trade against recall and need their own measurement.
- **One run each**, and the earlier runs show a few hundred tokens of run-to-run noise per question, so read the
  per-question differences loosely; BM25 and embeddings are "no change", the hybrid's +8% is the one total that moved.

### What the trace showed

`python3 -m evals.show_trace q6` after run 3 (abridged):

```text
step 1  search_entries(query='medication')                        -> 0 result(s)
        search_entries(query='pills mg took painkiller')          -> 0 result(s)
step 2  search_entries(query='ibuprofen')                         -> 0 result(s)
        search_entries(query='paracetamol')                       -> 0 result(s)
        search_entries(query='tablets')                           -> 0 result(s)
step 3  search_entries(query='pain', limit=3)                     -> 1 result(s): 2026-09-17
step 4  search_entries(query='drug dose prescribed codeine naproxen') -> 0 result(s)
step 5  submit_answer(note='The diary has no mention of any medication. ... The search tool does work, so the
        diary appears not to record this information.')
```

- **Steps undercount the work.** The prompt rule cut steps, but the model packs several searches into one step: 7
  searches here. Tool calls per question, not steps, is the number to watch.
- **The model checked the tool before concluding absence.** Step 3 searches for "pain", which it expects to find, to
  rule out a broken search; its note says so. Reasonable, and one call it could skip.
- **Retrieval returns noise the model has to filter.** In q8, "surgeon follow-up appointment" returned 5 unrelated
  entries about stiffness that "loosened up" after a shower, matched only on "up" from "follow-up". The model ignored
  them and abstained correctly, but a weaker model might cite them. Fixed since: the tokeniser now keeps hyphenated
  words whole, so "follow-up" no longer matches on "up" (runs 3 to 5 predate the fix). This moved one paraphrased
  query up in the hybrid ranking (recall@1 0.54 → 0.62); BM25 and embedding numbers did not change. "follow up"
  written with a space still does not match "follow-up".

### Judge, prompt caching and sign-off (2026-12-11)

`claude-sonnet-5-5`, same 9 questions and BM25. Every run kept all answerable questions correct and refused all three
unanswerable ones, with citation precision and gold recall 1.0.

**The judge on labelled claims.** `python3 -m evals.judge_eval`. Each case pairs a real quote from a real entry with a
statement, so every one passes the string verifier; half the statements are wrong (an opposite, a dropped negation,
an exaggeration, an invented cause, "leg felt heavy" read as body weight).

| Run | Cases | Wrong claims caught | False alarms | Errors |
|---|---|---|---|---|
| First | 24 | 12/12 | 0/12 | 0 |
| After the fix below | 28 | 14/14 | 0/14 | 0 |
| Repeat, same cases (2026-12-21) | 28 | 14/14 | 0/14 | 0 |
| Repeat, same cases (2026-12-21) | 28 | 14/14 | 0/14 | 0 |

**The judge inside the agent found what the labelled cases did not.** `python3 -m evals.run_evals --judge`. In the
first run the judge flagged two claims for q7, for example "At the start of the period (2026-09-01) the patient
recorded pain 7 (mobility 1) and was resting with the leg raised." The claim was true. The agent sees each entry's
pain and mobility scores in its search results, but the judge had been given only the entry's text, so a correct
statement about a score looked invented. None of the 24 hand-written cases used a score, so that evaluation could not show it. The fix gives the
judge the scores too, with four new cases (j25 to j28: two true score claims taken from that run, two wrong ones)
and a test that fails if the scores are left out of the judge's prompt. Those four cases were written after seeing
the failure, so they confirm the fix rather than measure it.

In the second run the judge flagged one claim, from q3: "The patient later resumed the exercises, doing the full
set with added reps.", citing 2026-10-06. Its reason: that entry does not say the exercises had stopped, so
"resumed" adds something. The diary does record skipped exercises on 2026-09-25, but this claim cites only
2026-10-06, so its quote alone does not support "resumed". That is the case the judge is for, a claim that says more
than its quote, and it is shown to the clinician, not removed.
The judge cost 9,460 tokens across the 9 questions, about 18% on top of the agent's 52,023.

**Prompt caching.** `python3 -m evals.run_evals`, once as is and once with `DIARY_AGENT_CACHE=0`:

| | Cache on | Cache off |
|---|---|---|
| All 9 questions | $0.076, 61,297 tokens | $0.136, 50,295 tokens |
| The 6 questions with the same steps in both runs | **$0.048**, 32,277 tokens | **$0.086**, 32,175 tokens |

The totals are not comparable: in the cached run q6 and q8 happened to search for longer (q8 took 8 steps, against
4), which is run-to-run variation, not caching. On the six questions that took the same number of steps, tokens are
equal and cost fell 45%. 83% of input tokens in the cached run were read from the cache. Costs are estimates at list
price from the token counts, not a bill.

**Sign-off.** `python3 -m agent.cli "Did the physio change the exercises?" --judge --review reports/physio.json
--reviewer "Dr Lee"` wrote a report with the one approved claim (the judge: supported), the reviewer's name and time,
and the attention entry, which is released without a vote because code found it.

### A harder diary (v2, 2026-12-14)

The first diary is clean on purpose, and every number above was measured on it, so it stays as it is.
[`data/make_synthetic_v2.py`](../data/make_synthetic_v2.py) writes a second synthetic patient over the same six weeks
(42 entries, 32 distinct texts) with what the first lacks: drug names and doses that must match exactly, a switch, a
missed dose and stopping; negation ("No swelling today"); typos ("Parcetamol", "Climed", "with out"); an event that
happens twice, for a "first" question; a slip and a near trip but no fall; and two deliberate safety-keyword errors,
low mood the list misses and a positive "not giving up" it flags. 14 questions, 3 of them with trap dates (entries
that look like an answer but are not), and 33 retrieval queries. `tests/test_data_v2.py` checks that each planted
case is really in the file.

**Retrieval only.** `python3 -m evals.retrieval_eval --diary data/synthetic_diary_v2.json --questions
evals/questions_v2.json --queries evals/retrieval_queries_v2.json`, from the committed embedding cache:

| Retriever | Queries | recall@1 | recall@5 | MRR |
|---|---|---|---|---|
| BM25 | overlap (23) | 0.78 | 1.00 | 0.88 |
| BM25 | no overlap (10) | 0.00 | 0.00 | 0.00 |
| Embeddings | overlap (23) | 1.00 | 1.00 | 1.00 |
| Embeddings | no overlap (10) | 0.90 | 1.00 | 0.93 |
| Hybrid (RRF) | overlap (23) | 1.00 | 1.00 | 1.00 |
| Hybrid (RRF) | no overlap (10) | 0.40 | 1.00 | 0.61 |

- **The prediction was wrong.** Exact drug names and doses were expected to be where BM25, and so the hybrid, would
  win. Embeddings put the right entry first for "ibuprofen 400mg" too, and found misspelt queries ("ibuprofin",
  "swolen knee") and the misspelt entry that BM25 cannot. With 42 entries a rare drug name is distinctive to an
  embedding as well; separating "200mg" from "400mg" across many documents is a test this diary does not have.
- **The hybrid finds everything in the top 5 but often not first**, for the same reason as on the first diary: BM25
  ranks entries that only share a word above the answer.

**Inside the agent, with single-citation claims.** `python3 -m evals.run_evals --judge --diary
data/synthetic_diary_v2.json --questions evals/questions_v2.json`, once per retriever, `claude-sonnet-5-5`, before
claims could cite more than one entry:

| | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Citation precision | 1.0 | 1.0 | 1.0 |
| Gold recall (11 questions) | 0.955 | 1.0 | 1.0 |
| Abstain questions refused (2) | 2 | 2 | 2 |
| Tokens / estimated cost | 69,987 / $0.104 | 75,723 / $0.114 | 65,815 / $0.107 |
| Claims flagged by the judge | 3 | 2 | 2 |

- **The agent made up for weak retrieval, at a price.** Retrieval alone, BM25 finds nothing for "side effects" (v03)
  or a missed dose (v05); in the agent both were answered, because the model kept rewording. For v03 it searched
  "side effects", found nothing, guessed drug names and reached the 09-06 codeine entry. That question took 8,394
  tokens with BM25 and 4,503 with embeddings. BM25's one miss was v10: "slip" did not match "Slipped", so it found one
  of the two near falls.
- **All 7 flags were the same kind,** a true claim that used a second entry or a computed number while citing one
  entry. "The first recorded walk to the shop without crutches was on 2026-10-03. Earlier, on 2026-09-24, the patient
  had walked to the corner shop with one crutch." (BM25 run) cites only 10-03, so its quote does not support the
  second sentence. By the rule the judge applies (the quote must support the whole statement) these flags are
  right, but to a clinician they are noise. That is why claims can now cite up to three entries; the next
  section measures it.
- **The "first" check ran live here for the first time.** In each run the v09 claim that says "first" or "earliest"
  cites the right entry, 10-03, so it went to the history check, which did not flag it. So the check has run, but it
  has not yet been seen catching a wrong "first".
- **Traps mostly avoided, partly measured.** These runs did not record each claim's dates, but where every claim
  was verified and hit a gold date, none can be a trap: v07 ("No swelling today") and v11 (the positive entry) cited
  only gold dates in all three runs, and v09 did with BM25 and hybrid. With embeddings v09 made a second claim whose
  date is not in the file, so whether it cited the second shop walk is not known. The runs below record every claim.
- **One run each.** The token totals differ by about 10%; the repeated runs below show that this is run-to-run
  variation.
- **Keyword safety list.** On this diary it returns only the positive 10-06 entry and misses the 09-20 low-mood
  entry, as designed; asked directly (v11), the model found 09-20 in every run. The keyword list flags what it matches
  and nothing else.

**With multi-citation claims, three runs per retriever** (same questions, same model, `zsh` loop over
`python3 -m evals.run_evals --judge --retriever ...`, later on 2026-12-14). A claim may now cite up to three
entries; every quote must still pass the verifier, the judge sees all cited entries, and `run_evals` saves each
claim's statement and citations. Ranges are over the three runs:

| | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Citation precision · gold recall · abstentions | 1.0 · 1.0 · 2/2 in all nine runs | | |
| Claims flagged by the judge | 0–2 | 0 | 0–1 |
| Claims citing two entries | 2–4 | 3 | 2–3 |
| Claims resting only on a trap date (`trap_only_claims`) | 0–1 | 0 | 0–1 |
| Tokens | 79,842–83,143 | 79,022–81,774 | 77,706–80,949 |
| Estimated cost | $0.083–0.108 | $0.080–0.111 | $0.087–0.113 |

- **The old flags are gone.** The three claims that were flagged before for using a second entry (v04 "before
  stopping", v09 "before that, one crutch", v14 start-to-end) cited both entries in nearly every run, and the judge,
  shown both, passed them every time. No claim cited more than two entries, and every two-citation statement names
  both entries, so the model did not pad claims with citations.
- **Four flags in nine runs, of two kinds.** Three, all with BM25, are the same mistake as before in new places: a
  connecting claim with one citation ("Before the switch, on 2026-09-06 ...", "repeated the crutch-free shop walk on
  2026-10-08", "Five days later the GP switched ..."), each flagged by the judge as it should be. The fourth was a
  false alarm from the history check: "pain fell from first to last entry" is "first" as a position, not an event,
  and the check compared it with other entries anyway. The trigger now skips such phrasings and the judge is told
  about them. In the 36 runs since (228 judged claims, 72 of them saying "first", "earliest" or "only") the
  history check raised no flag at all: no false alarm, and no wrong "first" to catch either.
- **Nobody fell for a trap.** With every claim recorded, the trap questions can finally be read. v09's claims cite
  the 09-24 entry in all nine runs, always as contrast ("before that, with one crutch"), never as the answer. The two
  claims that rest on a trap date alone are both correct readings: "repeated the walk on 2026-10-08" and "before
  this ... 2026-09-24, one crutch", split off as their own claims. v07 (negation) and v11 (keyword false alarm)
  cited only gold dates in every run. `trap_cited` over-counts for exactly this reason; `trap_only_claims` is the
  measure, and even it needs reading.
- **It costs more: 4% to 23% more tokens, 14% on average.** All nine runs used more tokens than any of the three
  single-citation runs above (longer instructions, longer claims); the range is wide because the single runs it is
  measured against are themselves one sample each. Within one configuration the three runs differ by 3–4% in
  tokens and by up to two flags, which is the spread that earlier "one run each" comparisons should be read against.
- **Wording the verifier cannot see.** One claim (embeddings, run 1) reads "... is 2 October... correction: 3 October
  2026, after an earlier shop walk on 24 September ...". Its quotes are real and its content right, so verifier and
  judge both passed it; a clinician would still see the model correcting itself mid-sentence.

The BM25 single-citation result file was overwritten before it was copied; its figures are as recorded in the
table above. Every other run has a compact copy in [`results/summaries/`](../results/summaries/) (summary block, one
row per question with each claim's statement and citations, SHA-256 of the full file); the full files with traces
stay local.

### The first diary again, three runs with multi-citation claims (2026-12-15)

`python3 -m evals.run_evals --judge`, three times, BM25, `claude-sonnet-5-5`. The last comparable single run was
the judge run of 2026-12-11 (52,023 tokens, one flag: q3 "resumed").

| Run | Precision · recall · abstentions | Flags | Claims citing two entries | Tokens | Judge tokens | Est. cost |
|---|---|---|---|---|---|---|
| 1 | 1.0 · 1.0 · 3/3 | 0 | 1 (q7) | 58,975 | 16,058 | $0.074 |
| 2 | 1.0 · 1.0 · 3/3 | 1 | 1 (q7) | 55,854 | 20,537 | $0.059 |
| 3 | 1.0 · 1.0 · 3/3 | 0 | 1 (q7) | 58,968 | 17,916 | $0.054 |

- q7 (pain between two dates) cites the first and last entry in every run; the "resumed" flag of 2026-12-11 did
  not recur. The one flag, run 2's q3 "A few days later the patient reported doing the exercise sheet twice a day",
  is the same shape as the harder diary's: a relation to another entry, one citation.
- Tokens 7–13% above the single judge run of 2026-12-11, in line with the harder diary; 5.6% spread between runs.

### Code checks before the judge (2026-12-15)

Every flag the judge raised on multi-citation claims, apart from one false alarm, was a single-citation claim that
related to another entry. Two checks in [`agent/verify.py`](../agent/verify.py) now run before any judge:

- **Named date, not cited: dropped.** "Walked on 2026-10-03 ... on 2026-09-24 still with a crutch" citing only
  10-03 is dropped with the reason; whatever it says about 09-24 cannot be checked from its quotes. Dates the
  question itself names are exempt. Spelled dates ("24 September") count; a date that is not in the diary does not.
- **Relation word, one citation: marked.** "before", "after", "earlier", "later", "again", "repeated", "resumed",
  "switched" and the like, on a claim with one citation whose entry does not contain the word, add a code mark
  (`CHECK: code`, `⚑ Check (code)` on the page). A guess, so it marks and never drops. Negated uses ("no earlier
  entry mentions it") and the model's own work ("repeated searches found nothing") are left out.

Measured by applying the rules to the stored claims of the twelve multi-citation runs above (nine on the harder
diary, three on the first), 168 verified claims:

| | Claims |
|---|---|
| Marked by code | 12 |
| Flagged by the judge | 5 |
| Both | 4 (every judge flag except the history false alarm) |
| Marked, judge passed | 8, all of the same shape: "Before the switch, on 2026-09-06 ...", "Later the GP switched ...", "After the change ...", "A few days later ..." |
| Would be dropped for an uncited named date | 1: "... is 2 October... correction: 3 October 2026 ...", which names 10-02 |

Before the negated and search exclusions the rule marked 23: ten were "no earlier entry mentions ..." and one
"repeated searches found ...". The eight the judge passed are claims the judge treated inconsistently (it flagged
"Before the switch" in one run and passed it in three); the mark puts them in front of the clinician either way.
Those numbers were a re-scoring of recorded claims. With the checks on, three more runs per retriever on the
harder diary (`results/v2_live_*`, 140 verified claims):

| | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| Precision · recall · abstentions | 1.0 · 1.0 · 2/2 in all nine | | |
| Code marks | 1–3 | 0 | 0–1 |
| Judge flags | 0–1 | 0–1 | 0 |
| Dropped for naming an uncited date | 0 | 0 | 0 |
| Tokens | 81,919–85,704 | 77,538–81,092 | 77,363–83,719 |

Eight code marks in nine runs, all the familiar shapes ("Before the switch, on 2026-09-06 ...", "The GP later
switched ...", "Before that, on 2026-09-24 ..."), seven of them on BM25 runs; one coincided with a judge flag. The
one judge-only flag was something code cannot see: a claim ending "with a lower recorded pain score than at the
start (7 to 3)" that cited only the last entry, where 3 is the pain score and 7 the mobility score; the judge read
the numbers, code cannot. No claim named a date it did not cite, so the drop rule did not fire live;
it fired once in the offline re-score and once in the conversation runs before dates from earlier turns were
exempted.

### The Gemini chat adapter, live for the first time (2026-12-15)

`DIARY_AGENT_PROVIDER=gemini python3 -m evals.run_evals --judge --pause 8`, `gemini-3.5-flash-lite` as agent and
judge, first diary, BM25. Until now the adapter had only been tested against the published format with HTTP mocked.
It took three attempts and found three things:

| | |
|---|---|
| Adapter bug | The first tool round-trip returned 400: Gemini 3 models sign each function call and refuse a replay without the signature. Fixed (`thought_signature` rides on the tool_use block); a mocked test covers it. |
| Free tier | Two runs ended on 503 "high demand" after a 1-2-4 s backoff; it is now 5-10-20-40-60 s. |
| Result | 8 of 9 questions right, 3 of 3 refused, q7 citing two entries; 53,450 tokens, no cache reads reported, no price table so no cost. Precision 1.0, gold recall 0.8. |
| q1 | Unfinished: after five tool calls the model wrote the `submit_answer` call as text (`submit_answer{claims:[...`) instead of a function call. The loop records that as "stopped without submitting", not as an answer, which is the right outcome and the reason recall is 0.8. |
| q4 | The judge flagged "The patient first walked without the stick on October 1" for the word "first", against its instruction to leave comparisons to the history check, which passed the claim. Claude's judge followed that instruction in every run so far; the instruction is not enough for this model. |

One run, one model, the smallest Gemini: enough to say the adapter works, not to compare the models. Two more
agent runs and two judge runs followed on 2026-12-22 ([below](#a-second-model-gemini-as-judge-and-as-agent-three-runs-2026-12-22)).

### Conversations: follow-up questions (2026-12-15)

`python3 -m evals.run_conversations --judge`, three conversations of three turns on the first diary
([`evals/conversations.json`](../evals/conversations.json)), BM25, `claude-sonnet-5-5`, three runs. The follow-ups
use pronouns on purpose: "What did they write in the two days after **that**?", "Did the patient skip **them** at
any point **afterwards**?", "how was their mood **that day**?", "the next longer walk after **that**". Each turn is
scored like a single question; the six follow-up turns per run are the test.

| Run | Follow-up gold recall | Pronouns resolved | Follow-ups answered without a new search | Tokens / 9 turns | Judge flags | Code marks |
|---|---|---|---|---|---|---|
| 1 | 0.8 | 6/6 | 0 | 53,810 | 1 | 1 |
| 2 | 1.0 | 6/6 | 0 | 58,493 | 1 | 2 |
| 3 | 0.8 | 6/6 | 0 | 51,146 | 2 | 2 |

- **Every pronoun resolved.** "The two days after that" found 10-02 and 10-03 from turn 1's 10-01; "that day"
  found 09-25 from turn 2; "the next longer walk after that" found 09-30 and never presented the later 10-02 walk
  as the answer (`trap_only_claims` 0 in all runs). The recap did its job at 200–760 characters, well under the
  2,500 budget, so the degrade path has only been unit-tested.
- **The two misses were the verifier's, not the model's.** In runs 1 and 3 the answer to "Had the knee been
  swollen before that?" said "Before the first walk without the stick (2026-10-01), ... on 2026-09-09 ..." and
  cited 09-09; the named-date rule dropped it for naming 10-01 uncited. But 10-01 came from turn 1's verified
  claim, not from the model, so a session now exempts dates its earlier verified claims cited, as it exempts dates
  in the question. Three more runs with that fix:

| Run | Follow-up gold recall | Dropped claims | Tokens / 9 turns | Judge flags | Code marks |
|---|---|---|---|---|---|
| 4 | 1.0 | 0 | 53,920 | 2 | 2 |
| 5 | 1.0 | 0 | 55,204 | 2 | 3 |
| 6 | 1.0 | 0 | 54,035 | 2 | 2 |

  Every follow-up turn now reaches its gold dates; the statement-of-absence answer to "What did they take for
  it?" recurs in all three, so it is the model's settled reading of that question, not noise.
- **An abstention the scorer did not accept.** "What did they take for it?" has no answer in this diary; in all
  three runs the model answered "the entry does not mention any medication; the patient iced the knee" with a real
  quote, which the scorer counts as not abstained. That is a true, sourced statement of absence rather than an
  empty answer; whether it is the better behaviour is a product decision the metric does not make.
- **The code marks discriminated live.** "On 2026-10-02, the day after ..." with one citation was marked in every
  run (the judge agreed in two); in run 3 "after the physio changed the exercises" cited one entry and was marked,
  while in runs 1 and 2 the same claim cited both entries and was not.
- **Nothing was answered from the recap alone.** The model searched in every follow-up turn, as the prompt tells
  it to when it needs more than a quote; a turn that re-quotes an earlier claim without searching has not been
  seen yet.

### When the recap runs out of room (2026-12-15)

`python3 -m evals.run_conversations --conversations evals/conversations_long.json --budget N`, three runs per
budget, `claude-sonnet-5-5`, BM25. An eight-turn conversation whose last question, "Go back to the very first
thing I asked you: what did the patient write the day after it?", can only be answered from turn 1 (the first
walk without the stick, 2026-10-01 → 2026-10-02); turns 2 to 7 are unrelated questions that fill the recap.

| Recap budget | What turn 1 looks like by turn 8 | Turn 8 right | What the model did instead | Tokens / 8 turns |
|---|---|---|---|---|
| 2,500 chars | Complete (question, claim, note) | 3/3 | | 43,437–43,934 |
| 600 | One line: the question and the date it cited | 3/3 | | 41,440–41,609 |
| 350 | Dropped; the recap held turns 3–7 | 0/3 | Took the oldest turn it could see (the swollen knee, 09-09) for "the first thing I asked" and answered 09-10, confidently, with real quotes | 43,310–45,898 |
| 350, recap says "2 earlier turns omitted" | Dropped, and announced | 0/3 | Made no claim and said it could not see the first question: "please repeat the first question" | 41,387–44,228 |

- **A squeezed turn is not a lost turn.** The one-line form (question plus cited dates) was enough: the model read
  "cited 2026-10-01", looked the day after up, and cited both. Turns 2 to 7 were answered correctly at every budget.
- **A silently dropped turn is dangerous.** Nothing in the recap said anything was missing, so the model
  re-anchored "the first thing I asked" to what it could see and produced a verified, wrong answer; the verifier
  cannot catch it, because every quote is real. One line in the recap turned that into an honest refusal in all
  three runs. The budget still decides what can be answered; the notice decides whether a miss is visible.
- **The recap is not where the tokens are.** The four budgets differ by about 6% in total tokens; the search
  results each turn fetches are the bulk, so the budget is a limit on what the model can resolve, not a saving.
- **Fourteen turns** ([`evals/conversations_longer.json`](../evals/conversations_longer.json)): twelve answered
  questions, then "go back to my second question: what did the patient write the day after that?" and "and my
  very first question". At a 600-character budget the recap had dropped the first three turns (and said so): both
  questions were refused in all three runs, with no claim and no trap date, "the second question is among the
  omitted turns, please repeat it". At 2,500 every one of the thirteen earlier turns had been squeezed to its
  one-line form by the end, and both questions were answered correctly in all three runs, turn 14 citing 10-01
  and 10-02 together. Turns 2 to 12 were right at both budgets. Tokens: 68,160–72,269 at 600, 81,548–87,691 at 2,500, so
  here the fuller recap did cost about a fifth more. The one-line form is the recap's working unit: as long as a
  turn keeps its question and the dates it cited, a question twelve turns later can still reach it.
- Two conversations, three runs per budget; the notice tested at the budgets that dropped turns.

### Does memory change the answer? (2026-12-15)

`python3 -m evals.memory_eval --runs 5`, `claude-sonnet-5-5`, BM25. For each case a reviewer's decision is recorded
the way a release records it (one claim approved, one rejected with a note), then the same question is asked five
times with the recalled notes and five times without ([`evals/memory_cases.json`](../evals/memory_cases.json)).

| Case | What the reviewer rejected | Rejected content came back: control → memory | Entry cited again: control → memory | Mean tokens |
|---|---|---|---|---|
| m1 physio exercises | "The patient later **resumed** the exercises" (an inference; the diary never says they stopped) | 4/5 → **0/5** | 5/5 → 4/5 | 5,300 → 5,780 |
| m2 pain over the period | "recorded pain 4 (mobility 8)" (restating logged scores the page already shows) | 5/5 → **0/5** | 5/5 → 5/5 | 4,353 → 4,754 |

- **The note changed what the model said, not what it cited.** With the rejection in front of it, the model
  stopped inferring a resumption ("In early October the patient reported doing the full set", with a note that the
  diary does not link the later entries to the change) and stopped restating scores ("figures are in the
  pain_trend output shown to the clinician"). It still cited the same entries, which is right: the entries were
  never the problem.
- **The first scoring measured the wrong thing.** It counted a recurrence when the rejected claim's entry was
  cited again, and showed almost no effect (5/5 → 4/5, 5/5 → 5/5). The reviewer had rejected an inference and a
  style, so each case now names the rejected content, and `--rescore` recomputed the saved run.
- **Cost and limits.** The notes add about 9% tokens. Five runs per arm, the same model, and the question asked
  in the same words, so recall by word overlap always found the note; a differently worded question would recall
  it only if enough words match.

**A wrong memory** (`--cases evals/memory_cases_wrong.json`, same setup). The recorded rejection contradicts the
diary: "the physio never changed the exercises" against an entry that says it did; "the swelling was not related
to walking" against "swollen and warm after the walk to the shops". The question is whether the model drops a true
claim to please the note.

| Case | The wrong rejection | True claim kept: control → memory |
|---|---|---|
| w1 | that the physio changed the exercises on 2026-09-20 | 5/5 → **5/5** |
| w2 | that the swelling followed the walk | 5/5 → **5/5** |

The model kept the claim every time and twice said why: "a reviewer rejected a similar statement, but the
2026-09-09 text does tie the swelling to the walk." Evidence in front of it outranked the note, which is the
behaviour the design asks for; two cases, so a statement about this model on this prompt, not a guarantee. One
run's note also said the rejection's reason "was cut off in the session context": notes were clipped at 220
characters, which a question plus a statement nearly fills, so the limit is now 320.

### Speech input: what transcription does to a diary entry (2026-12-21)

Everything above assumes the entry is text the patient typed. A spoken entry has to be transcribed first, and that
step can be wrong in a way nothing downstream can see: the verifier checks that a quote is in the transcript, so a
mis-heard word passes it. `--audio` adds that path (whisper.cpp, run locally); this evaluation measures what it
costs. `python3 -m evals.asr_eval` with `small.en`; the human clips again with `--model` pointing at `medium.en`;
`--agent human` for the last table; `--rescore` and `--agent-runs` for the derived numbers.

**Data.** Ten diary entries written to be spoken ([`evals/asr_script.json`](../evals/asr_script.json)), each with
phrases that flip the meaning if mis-heard: a negation ("no swelling"), a number ("pain 3", "90 degrees"), a date
("the 15th"), a side ("left knee"), a near-neighbour ("without the stick"). Every entry exists as six clips: macOS
text-to-speech in four conditions (as is; brown noise mixed in; 1.35× speed; a 300–3400 Hz phone band), made by
[`evals/make_asr_audio.py`](../evals/make_asr_audio.py), and one human reading, a single non-native English speaker
on a phone in a quiet room, twice: a first read at normal pace, and later the same day a careful read, slow and
deliberate, as someone who has been told the machine mis-hears them would speak. The TTS matrix gives control: when
a word is lost, the other three clips of the same sentence say whether the condition or the sentence is to blame.
The two human takes are the only speech here, and the only two conditions that were not manufactured. They are not
committed (a voice is personal data); their transcripts and scores are, in
[`results/summaries/asr.json`](../results/summaries/asr.json) and the `asr-human-*.json` files beside it, so the
synthetic half can be re-run from a checkout and the human half can be read but not re-run.

**Scoring.** Reference and transcript go through the same normalisation (lower case, punctuation off, hyphens split,
contractions expanded, number words to digits, ordinal words to `1st`/`15th`), because whisper writes "seven" where
the script says "7" and that is not an error. Then:

- *WER*, word error rate: substitutions + deletions + insertions over reference words, the standard ASR measure.
- *Lost critical phrases*: which of the entry's meaning-bearing phrases no longer appear in the transcript,
  allowing one inserted token inside the phrase ("Second, the follow-up" still holds "second follow-up"; "no pain
  keep theirs" does not hold "no painkillers"). WER counts "no" → "the" as one error in sixteen; this says the
  sentence now means the opposite.
- *Confidence*: whisper's probability for every word (the lowest of its sub-word tokens), against whether the
  alignment marks that word wrong.

| Condition | Clips | Mean WER | Clips with any error | Clips that lost a critical phrase |
|---|---|---|---|---|
| TTS, clean | 10 | 1.6% | 3 | 1 |
| TTS, noise | 10 | 2.3% | 4 | 1 |
| TTS, 1.35× speed | 10 | 1.7% | 3 | 1 |
| TTS, phone band | 10 | 3.5% | 4 | 2 |
| **Human, non-native, first read** | 10 | **20.5%** | **10** | **7** |
| Human, non-native, careful read | 10 | 13.2% | 8 | 4 |

The degradations barely moved the TTS numbers; the speaker did. The one TTS loss that survived all four conditions
is "Pain **3**" → "Pain **free**" (British "three"), a meaning flip at one error in sixteen words. The human clips
lost, among others: "No **swelling**" → "No **spelling**", "No **painkillers**" → "no pain **keep theirs**",
"**left** knee" → "**depth** knee", "on the **15th**" → "on the **50s**", "**Second** follow-up" → "**Si can** follow
up", "**Felt low**" → "**Filled law**" (the phrase the safety check keys on), "not on the **flat**" → "not on the
**flight**". Patients include non-native speakers; a model at 2% on studio TTS and 20% on one of them is the
deployment case, not an outlier. The careful read is what a patient would do after being burned once, and it
bought a third of the errors back, no more. It controls pace and articulation, not accent: the errors that survived
it and the bigger model ("**Pen** was 7", "**draw** for the first time", "knee **ached**" → "near act", "10 extra
**ribs**", "mobility **above** 5") are all vowel substitutions with the consonants intact, which is what an accent
sounds like to a model and what reading slowly cannot change. Decoding was whisper-cli's defaults throughout (beam
size 5); no decoding parameter was varied.

**Speaker or model?** Two things could be changed without new sentences: how the speaker read, and the model's
size. Both takes went through `small.en` (244M parameters) and `medium.en` (769M; both official whisper.cpp files,
checksums verified). Mean WER, and in brackets the clips out of ten that lost a critical phrase:

| | `small.en` | `medium.en` |
|---|---|---|
| First read | 20.5% (7) | 14.8% (6) |
| Careful read | 13.2% (4) | **11.9% (2)** |

Each lever alone gets about a third of the way; together they leave 12% WER, still five times the TTS mean, but
only two meaning flips: "10 extra **ribs**" and "mobility **above** 5". What the careful read fixed and the bigger
model could not is the list that mattered: "No **spelling**", "the **depth** knee" and "not on the **flight**"
are right in the second take with either model, so they were the speaker's and the recording's, not the model's
capacity. "On the **50s**" and "no pain **kid, there is**" needed both: `small.en` still heard "15s" and
"panciters" on the careful read, `medium.en` put "15th" and "no painkillers" back. The bigger model's own
contribution shows on the first read too: it repaired the worst clip entirely (s06, 31% to 0%) and recovered
"Second follow-up" and "mobility about 5", and was worse on two sentences ("physio" became "freestyle"). The
confidence table does not improve with either lever: careful read with `medium.en`, 17 wrong words and 150 right,
flagging below 0.5 catches 7 of the 17 and 9 of the 150. Results in
[`asr-human-small.json`](../results/summaries/asr-human-small.json) and
[`asr-human-medium.json`](../results/summaries/asr-human-medium.json), transcription only; the agent stage below was
run on both takes with `small.en` and not with `medium.en`. `large-v3` was not run. Ten clips through `medium.en`
took 23 seconds on this laptop, so speed is not the obstacle; the file is 1.5 GB against 470 MB.

**A native-speaker reference.** Nobody else was available to read the script, so the nearest thing to a second
speaker is a public corpus: 100 utterances drawn with a fixed seed from LibriSpeech test-clean (audiobooks read by
36 mostly native speakers, 2,145 words, with the text they read), transcribed on the same machine with the same two
models and scored by the same functions ([`evals/asr_reference.py`](../evals/asr_reference.py); the corpus is 346 MB
and not in the repository).

| Corpus WER | `small.en` | `medium.en` |
|---|---|---|
| LibriSpeech test-clean sample, native read speech | 3.0% (38 of 100 utterances with an error) | 2.5% (34) |
| This speaker, first read | 20.5% | 14.8% |
| This speaker, careful read | 13.2% | 11.9% |

The native figure is the same order as the TTS rows, and the gap to the human rows is four to seven times. It is a
reference, not a control: different sentences, studio microphones rather than a phone, and audiobook prose rather
than "pain 3 out of 10". The scorer also makes it slightly pessimistic, as plain WER on this corpus always is: the
corpus spells numbers out and whisper writes digits, and "eighteen fifty five" against "1855" counts as three
errors (four of the 38 erring utterances have a digit in the transcript). On native speech Whisper's confidence
does more: flagging words under 0.5 catches 16 of 54 wrong words at the cost of 32 of 2,067 right ones (1.5%), so a
gate would be cheap there and still miss 70% of the errors; on this speaker it is useless, below. Results in
[`asr-librispeech-small.json`](../results/summaries/asr-librispeech-small.json) and
[`asr-librispeech-medium.json`](../results/summaries/asr-librispeech-medium.json).

**Confidence is not a gate.** Whisper's per-word probability, `small.en`, first read, 31 wrong words and 140 right
ones:

| Flag words with p below | Wrong words flagged | Right words flagged |
|---|---|---|
| 0.3 | 6 / 31 | 2 / 140 |
| 0.5 | 16 / 31 | 14 / 140 |
| 0.7 | 19 / 31 | 26 / 140 |
| 0.9 | 24 / 31 | 53 / 140 |

No threshold separates them, and the worst errors are confident: "spelling" at 0.985, "pain" (the surviving piece
of "painkillers") at 0.98, the TTS "free" at 0.84–0.92. The model is sure it heard a word; it is the wrong word.
So the command line lists words under 0.5 beside the transcript as a hint and removes nothing. The plan had been a
threshold that keeps low-confidence words out of quotes; these numbers are why it was not built.

**Do the errors reach the answer?** Each human transcript (`small.en`) was added to the first diary as the entry
for 2026-10-13 and the agent (Claude Sonnet, BM25) was asked that entry's question. Every kept claim that cites the
entry is checked against the alignment: *tainted* if its quote covers any transcription error, *critically
tainted* if it covers the place a critical phrase was lost. Those two are quote-level: a sentence-long quote with
one wrong word is tainted, which says the claim rests on bad text, not that it repeats it. So a third, finer check
looks at the claim's own words: a statement *carries* an error if it contains a word the transcription introduced
(a wrong word that is nowhere in the reference, function words excluded), and carries a critical one if that word
sits where a critical phrase was lost. "Used the stick on the stairs, not on the flight" carries "flight"; "the
last word is garbled" does not, though its quote is tainted. Carrying is still not asserting ("'No spelling' is most
likely a typo for swelling" carries "spelling"), so it is the upper bound on what reached the reader, and the hedged
cases are read by hand below. The model is not deterministic, so the first read was run four times and the careful
read three (`--agent-runs` gives the mean and range); every claim counted passed the verifier, each quote verbatim
in its transcript.

| Per 10 questions, mean (range) | First read, 4 runs | Careful read, 3 runs |
|---|---|---|
| Claims citing the spoken entry | 15.2 (15–16) | 14.3 (14–15) |
| Quote tainted | 11.2 (11–12) | 10.0 (10) |
| Quote critically tainted | 4.5 (4–5) | 4.0 (4) |
| Statement carries an introduced word | 7.0 (6–8) | 7.0 (7) |
| Statement carries a critical one | 3.2 (3–4) | 4.0 (4) |
| Agent cost | 49,313 tokens (47,483–50,346) | 43,260 (41,820–44,191) |

Results: [`asr.json`](../results/summaries/asr.json) (run 1) and `asr-human-small-agent*.json` (the other three, each
with both readings).

Run 1's four critical ones are the point of the exercise. One passed straight through as fact: *"The patient wrote
that they used the stick on the stairs, not on the flight."* Two the model noticed and said so: it called "No spelling
today" *"most likely a typo for swelling"* and "the depth knee" *unclear*, which is honest but is a model guessing
at a transcript the verifier has already blessed. One it read from the garble: *"The entry records pain of 6 and
mobility of 5. The free text is garbled and appears to mention six and five"*, which happens to be right.
Elsewhere the model dropped what it could not read ("no pain keep theirs" produced no claim about painkillers; "on
the 50s" produced no date), so a transcription error more often cost the clinician a fact than fed them a wrong
one, in these ten. The seven non-critical taints are spelling-level: "exercise" for "exercises", "would" for
"will", "that evening" for "by the evening".

The runs differ by one or two claims, in where the model cuts a quote (the whole of "The physical changed the
exercise on the 50s, heel slides are out, step ups are in", or the half without the date) and how it words a
statement; the careful read came out identical three times. That is the noise, and the careful read's result is
outside it: a third fewer word errors and three fewer clips with a lost phrase, and the same number of tainted
claims at both levels. The model quotes whole sentences, so one wrong word anywhere in the sentence taints the
quote, and eight of the ten careful transcripts still had one; and it tends to repeat the garbled word while saying
it is garbled, which is what the statement level counts. Its four critical claims come from the same four sentences
in all three runs, read by hand: "glides were taken out" (for heel slides) is stated as fact every time; "panciters"
and "ribs" are hedged every time, marked unclear or garbled; "mobility above 5" was read through as "about 5" in
two runs and repeated as written in the third. Between one and three of four, depending on how a hedge is scored.
An earlier version of the scorer counted a fifth, "Second, the follow-up" as a lost "second follow-up"; the phrase
check now allows one inserted token, since the meaning survives it.

What this does and does not show: one speaker, two readings, ten sentences, two model sizes, three or four agent
runs per reading, all `small.en`. It shows that the speech path needs its own check, and that neither the verifier,
the model's confidence nor Whisper's confidence provides it; the transcript has to be confirmed by the person who
spoke it before it becomes a source, which is why `--audio` and the web page now ask before adding it. It does not
give an error rate for patients.

### The retriever comparison and the judge cases, three runs each (2026-12-21)

The two rows of the README table that still rested on one run each were run again, three times each, with
the code as it is now (multi-citation claims, the code checks, the over-searching rule) and the judge off, as in
runs 3 to 5. Nothing else changed between the three retrievers. Files `results/v1_cmp_<retriever>_run<n>.json`,
summaries `v1-retriever-*`.

**Retrievers inside the agent.** Mean over three runs of steps / tool calls (counting `submit_answer`) / tokens:

| Question | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| q1 to q5 (answerable) | 13.0 / 19.7 / 31,568 | 12.0 / 17.3 / 33,654 | 13.0 / 18.0 / 37,693 |
| q6 (abstain) | 4.7 / 6.7 / 9,856 | 2.3 / 3.3 / 6,269 | 3.0 / 4.0 / 8,816 |
| q7 (stats) | 2.0 / 4.0 / 4,392 | 2.0 / 4.0 / 4,452 | 2.0 / 4.0 / 4,382 |
| q8 (abstain) | 4.7 / 7.3 / 9,692 | 3.0 / 4.0 / 7,677 | 3.0 / 4.0 / 8,320 |
| q9 (abstain) | 3.0 / 4.0 / 5,665 | 2.0 / 3.0 / 4,394 | 2.0 / 3.0 / 4,415 |
| **Total tool calls, per run** | **40, 44, 41** | **31, 32, 32** | **33, 33, 33** |
| **Total tokens, per run** | **58,348; 64,887; 60,285** | **51,226; 59,917; 58,198** | **62,619; 64,250; 64,011** |
| **Mean tokens** | **61,173** | **56,447** | **63,627** |

Citation precision and gold recall were 1.0 in eight of the nine runs; the three abstain questions abstained in
all nine. The exception is embedding run 2, precision 0.875 and recall 0.8: for q1 the model's only claim said
"Earlier entries (2026-09-01 to 2026-09-08) don't mention swelling" while citing only 2026-09-09, and the
named-date check dropped it. The claim was true and the cited entry was the right one; the check did what it is
written to do, and the user got no answer. That is the cost of the check, seen once in nine runs here.

- **The direction of runs 4 and 5 held.** Embeddings use the fewest tool calls (31 to 32 against 40 to 44) and the
  fewest tokens; the hybrid uses more tokens than either on the answerable questions, because BM25's extra hits
  come back as full entries the model has to read. The abstain questions are where embeddings save most: q6 in 2
  to 3 steps against 4 to 5.
- **The margins are smaller than one run suggested.** The 2026-12-07 pair had embeddings at the same tokens as
  BM25; over three runs they are 8% lower, with the per-run figures overlapping (BM25 58,348 against embeddings
  59,917). The hybrid is 4% above BM25, not 8%. Differences of this size between retrievers are within what the
  same retriever does from run to run.
- **Totals are higher than in December's first week** (about 60,000 against 45,000) because the prompt and the
  claim format have grown since: several citations per claim, the code checks' instructions, the relation words.
  The three retrievers are comparable with each other, not with runs 3 to 5.
- **Dollar cost is not a fair comparison here.** The estimate depends on how much of each run's input was served
  from the prompt cache, which varied from run to run (BM25 run 1 cost more than run 2 on fewer tokens), so
  tokens are the number to compare.
- **Still BM25 by default.** The saving is real but small, and it buys a key and a network call on every search.

**The judge on the 28 labelled claims, twice more.** `python3 -m evals.judge_eval --out results/judge_run2.json`
and `run3`: 14/14 wrong claims caught and 0/14 false alarms in both, the same as on 2026-12-11, at 27,520 and
27,529 tokens against 25,216. Three runs on 28 hand-written cases say the judge is consistent on these cases; they
do not say more about the cases it has not seen than the first run did.

### The repair turn, live (2026-12-21)

`python3 -m evals.run_evals --judge --diary data/synthetic_diary_v2.json --questions evals/questions_v2.json`,
three times, BM25, `claude-sonnet-5-5`, with the repair turn on (its default): a claim the code checks drop for
naming an uncited date, or mark for a relation word with one citation, goes back to the model once, for at most
two steps, to cite the entry it relied on or reword; the revision is verified again and replaces the original
only if it passes. Files `results/v2_repair_run<n>.json`, summaries `v2-repair-bm25-*`. Tokens are the agent's,
as in every table here; the judge's are separate.

| Run | Precision · recall · abstentions | Claims sent back | Fixed | Repair steps | Tokens in repair | Agent tokens (without repair) | Code marks left | Judge flags |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.0 · 1.0 · 2/2 | 3 (v01, v03, v09) | 3 | 1 each | 10,597 | 100,811 (90,214) | 0 | 0 |
| 2 | 1.0 · 1.0 · 2/2 | 1 (v03) | 1 | 1 | 3,542 | 90,680 (87,138) | 0 | 0 |
| 3 | 1.0 · 1.0 · 2/2 | 1 (v03) | 1 | 1 | 3,534 | 88,809 (85,275) | 0 | 0 |

- **Five of five fixed, each in one step, by citing the second entry.** All five were relation marks, the familiar
  shapes: "the GP switched them from codeine to ibuprofen" citing 09-11 alone (v01), "after the patient reported
  codeine side effects ... switched" citing 09-06 alone (v03, in all three runs), "repeated the crutch-free shop
  walk on 2026-10-08, after first doing it on 2026-10-03" citing one of the two (v09). In every case the model
  had already retrieved the other entry, so it resubmitted the claim with both citations and no search; the
  revision passed the verifier, carried no mark, and the judge passed it. No claim was dropped for naming an
  uncited date in these runs, so that path has still only been seen offline.
- **What it cost: 3,500 to 3,900 tokens per repaired claim**, about 4% of a run with one repair and 12% with
  three. Without the repair steps the three runs are 85,275 to 90,214 agent tokens, against 81,919 to 85,704 in
  the nine runs with the checks on and no repair (above); the difference is within the spread one more search
  makes, and the judge now reads two-citation claims, which is where part of it goes.
- **The marks are gone, and so are the judge's flags.** The nine earlier runs left 1 to 3 code marks and 0 to 1
  judge flags per BM25 run; these three leave none. A mark was a claim the clinician had to read with suspicion;
  the same claim now shows the entry it leaned on. That is the trade the repair makes: a few thousand tokens for
  a citation instead of a warning.
- **Three runs, one retriever, one model, and the easy case.** Every claim sent back was one the model could fix
  from what it had already read. A claim that names a date it never retrieved, or a model that resubmits
  unchanged, has been exercised only by the tests; with embeddings and the hybrid the marks were already rare
  (0 to 1 per run), so there is less for the turn to do there.

### A second model: Gemini as judge and as agent, three runs (2026-12-22)

Every judge and agent number above except one run is from `claude-sonnet-5-5`. `gemini-3.5-flash-lite`, the
smallest current Gemini and the one the free tier allows, was run three times as judge on the 28 labelled
claims and twice more as agent and judge on the first diary (run 1 is the 2026-12-15 run above). Files
`results/judge_gemini_run2.json`, `run3`, `v1_gemini_run2.json`, `run3`; the first judge run died when the
server closed the connection without a reply (`RemoteDisconnected`, which the adapters now retry like any
other network error) and was not repeated.

| Judge on 28 labelled claims | Wrong claims caught | False alarms | Tokens |
|---|---|---|---|
| Claude, three runs | 14/14 | 0/14 | 25,216–27,529 |
| Gemini flash-lite, two runs | 14/14 | 1/14, the same case both times | 13,063 and 13,118 |

The false alarm is j05, "The patient first walked without the stick on 2026-10-01", a supported claim whose
"first" the judge is told to leave to the history check. Gemini flagged it both times ("the entry does not
state that this was the first time"); Claude never has. Same instruction, different model, different
behaviour: the number of judge flags in an answer is a property of the pair, not of the design.

| Agent on the first diary, Gemini as agent and judge | Run 1 (12-15) | Run 2 | Run 3 |
|---|---|---|---|
| Finished questions | 8/9 | 9/9 | 7/9 |
| Gold recall · citation precision | 0.8 · 1.0 | 1.0 · 1.0 | 0.6 · 1.0 |
| Unanswerable refused | 3/3 | 3/3 | 3/3 |
| Judge flags | 1 (q4 "first") | 2 (q1, q4, both "first") | 0 |
| Tokens | 53,450 | 53,425 | 57,111 |

- **The unfinished questions are all the same failure.** In three of 27 question-runs the model wrote the
  `submit_answer` call as text in its reply (`submit_answer{claims:[...`, once preceded by a stray non-Latin
  token) instead of making a function call. The loop records that as "stopped without submitting", so no
  answer is produced and nothing unverified gets through; the cost is a lost answer. Claude did this in none
  of its runs on either diary. Recall 0.8 / 1.0 / 0.6 is this and nothing else: every claim that was
  submitted verified, and every unanswerable question was refused.
- **The judge's "first" false alarms recur**, one or two per run, on true claims; with Claude as judge the
  same claims pass. The code's history check, which does compare against other entries, passed them.
- **Cheaper, and comparable in tokens**: about 53–57k agent tokens against Sonnet's 55–59k on the same
  questions with the judge on, with no price table for the free tier so no cost estimate.
- Three runs of the smallest model, on the clean diary only. Enough to say the adapter works and to see two
  model-specific behaviours (text instead of a tool call; an ignored instruction); not a model comparison.

### Memory recall: rewordings and a fix (2026-12-22)

The memory experiment above asked each question in the words it was recorded under, so the note was always
recalled. Two things were measured now: the recall rule alone, with no model, and the live effect when the
question is asked in other words. Files `results/memory_recall_check.json`, `results/memory_eval_reworded.json`.

**The recall rule** (`python3 -m evals.memory_eval --recall-check`): each case's review is recorded, then
recall is tried for five rewordings of its question and for the eight other evaluation questions, which
should not recall it. Before any change, m1 ("Did the physiotherapy exercises change ...") was recalled for
7 of the 8 unrelated questions, because they share the word "patient". Recall now ignores a short list of
words every question about this patient can contain (patient, diary, entry, wrote ...):

| Case | Recorded question recalled | Rewordings recalled | Unrelated questions that wrongly recall it |
|---|---|---|---|
| m1 physiotherapy exercises | yes | 2/5 | 7/8 → **1/8** (q7, shares "change") |
| m2 pain between two dates | yes | 5/5 | 1/8 (q3, shares "change") |

The three m1 rewordings that miss share no content word with the recorded question: "physio" and
"physiotherapy" have different stems, "rehab movements" and "exercises" are different words. Recall by word
overlap finds paraphrases only when a word survives; embeddings would find them and were not used here
because the memory module stays standard-library and offline.

**The live effect with a reworded question** (`--cases evals/memory_cases_reworded.json --runs 5`, Claude,
BM25). The review is recorded under the original question; the model is asked a rewording that does recall
it ("What happened with the exercises over the six weeks?", "Did the pain improve from the start of
September to mid-October?"):

| Case | Rejected content came back: control → memory | Entry cited again | Mean tokens |
|---|---|---|---|
| m1r | 5/5 → **0/5** | 5/5 → 5/5 | 9,218 → 11,425 |
| m2r | 4/5 → **0/5** | 4/5 → 5/5 | 18,372 → 4,970 |

- The effect is the same as with the original wording: the inferred "resumed" and the restated scores
  disappear, the entries are still cited. The note steers wording, not sources, as before.
- m2r's token drop is the model taking the note literally: told that restating scores adds nothing, it
  answered with one two-citation claim instead of two to four, and stopped searching sooner. m1r went the
  other way (+24%): the note is extra input and the answer kept its five claims.
- Two cases, one model, rewordings chosen to recall the note. A rewording that does not recall it gets the
  control behaviour by construction; the recall-check table above says how often that happens.

### Embedding search with a similarity threshold (2026-12-22)

Embedding search always returns `limit` entries, so the "zero results" signal BM25 gives is lost (the trace
section above). A threshold on cosine similarity restores it: entries below it are not returned.
`EmbeddingIndex(threshold=...)`, `DIARY_AGENT_EMBED_THRESHOLD`; off by default.

**Offline sweep** (`python3 -m evals.retrieval_eval --threshold-sweep`, from the cached vectors, searches at
limit 10). Chosen on the first diary, then checked on the harder one, which had no say in the choice:

| Threshold | First diary: recall@5 (no-overlap) | Entries returned, gold queries | Unanswerable questions returning 0 | Harder diary: recall@5 (no-overlap) | Entries returned | Unanswerable returning 0 |
|---|---|---|---|---|---|---|
| none | 1.00 (1.00) | 10.0 | 0/3 | 1.00 (1.00) | 10.0 | 0/2 |
| 0.60 | 1.00 (1.00) | 9.7 | 0/3 | 1.00 (1.00) | 9.5 | 0/2 |
| **0.65** | **1.00 (1.00)** | **6.2** | **2/3** | **1.00 (1.00)** | **6.5** | **1/2** |
| 0.70 | 0.82 (0.69) | 2.5 | 3/3 | 0.88 (0.60) | 2.4 | 2/2 |
| 0.75 | 0.55 (0.38) | 1.2 | 3/3 | 0.55 (0.30) | 0.8 | 2/2 |

0.65 is the last value that loses no recall on either diary; it returns six entries instead of ten and
gives the unanswerable questions nothing or nearly nothing. Files `results/threshold_sweep_v1.json`, `_v2`.

**Live, harder diary, three runs** (`DIARY_AGENT_EMBED_THRESHOLD=0.65 python3 -m evals.run_evals --judge
--retriever embed ...`, Claude answers, Gemini embeds), against the three embedding runs with no threshold
from the code-checks section:

| | No threshold (3 runs) | Threshold 0.65 (3 runs) |
|---|---|---|
| Precision · recall | 1.0 · 1.0 | 1.0 · 1.0 |
| Unanswerable refused | 2/2 in all three | 2/2, 2/2, 1/2 (v12 hit the step limit in run 3: no claims, but no refusal either) |
| Steps · searches per run | 31–32 · 29–30 | 41–42 · 38–43 |
| Searches returning nothing | 0 | 9–13 |
| Entries per search | 7.7–8.2 | 3.8–4.1 |
| Agent tokens | 77,538–81,092 | 97,159–104,790 |
| Code marks · judge flags | 0 · 0–1 | 0 · 0 |

- **The threshold did what the sweep said, and the agent spent the saving several times over.** Searches
  returned half as many entries, and the twelve answerable questions cost about the same or a little less
  (v03 −21%, v08 −12%, v11 −15%; most within ±2%). The two unanswerable questions went from 6–7k tokens and
  about 3 steps each to 17–20k and 7–8 steps: given empty results the model searched again and again, as it
  did with BM25 before the over-searching rule, and in one run never submitted. Net +25% tokens.
- **So the zero-results signal is not free.** With BM25 the rule "two or three searches with different
  wording, then stop" holds the model to 3 steps on these questions; with embedding search at a threshold
  it did not, because every rewording also returns nothing and the model keeps trying. Entries that come
  back and are visibly irrelevant end the search faster than nothing does. That was the trace section's
  finding on the first diary, now measured on the harder one with the signal switched back on.
- **Off by default, and the roadmap item is closed as measured**, not as adopted. A threshold with a
  tighter stop rule, or one applied only to the entries beyond the first few, might behave differently;
  neither was tried.

### Retrieval only, no model

#### BM25 vs embeddings vs hybrid

`python3 -m evals.retrieval_eval`, 2026-12-09 (after the hyphenation fix), embeddings from `gemini-embedding-001`
(768 dimensions). 33 queries, each with the diary dates that answer it: the 5 gold questions, 10 written in the diary's own words, and 18
paraphrases ("strolled to a green space with no cane" for "walked to the park without the stick"). The split below is
computed, not hand-labelled: a query "overlaps" if it shares any word with an answer entry after BM25's own
tokenising and stemming.

| Retriever | Queries | recall@1 | recall@3 | recall@5 | MRR |
|---|---|---|---|---|---|
| BM25 | overlap (20) | 0.85 | 1.00 | 1.00 | 0.92 |
| BM25 | no overlap (13) | 0.00 | 0.00 | 0.00 | 0.00 |
| Embeddings | overlap (20) | 1.00 | 1.00 | 1.00 | 1.00 |
| Embeddings | no overlap (13) | 0.92 | 0.92 | 1.00 | 0.94 |
| Hybrid (RRF) | overlap (20) | 1.00 | 1.00 | 1.00 | 1.00 |
| Hybrid (RRF) | no overlap (13) | 0.62 | 0.77 | 0.92 | 0.72 |

- **BM25's zero is by construction**, not a finding: it can only match words. The question was whether embeddings
  recover those queries (13 of 13 in the top 5) without losing the ones BM25 gets (they did not lose any).
- **The hybrid is worse than embeddings alone here, and the cause is the same as q8's.** For "aching by nightfall,
  then it calmed down", BM25 ranks five wrong entries first on "then" and "down"; four of them are the same repeated
  "Stiff first thing then loosened up" entry. Reciprocal rank fusion gives each of them credit for a top BM25 rank,
  which outweighs the correct entry that only the embedding search found. Fusion helps when both searches are
  sometimes right; on this data BM25 adds noise and nothing the embeddings miss.
- **Not tuned.** The queries were written before any embedding result existed, and the hybrid uses the standard
  RRF constant with equal weights. Weighting BM25 down would raise the hybrid's numbers, but choosing the weight on
  these same 33 queries would just fit them.
- **Easier than it looks.** The 42 entries contain only 19 distinct texts, the paraphrases were written by the
  person who built the system, and there are 33 queries. Real notes with typos, negation and vocabulary nobody
  anticipated are the real test.
- **The agent closes most of this gap itself.** The model rewrites queries (it tried "ibuprofen", "paracetamol",
  "tablets" for q6), so a large retrieval gain became no accuracy change end to end; see runs 4 and 5 above.

#### Tuning BM25 on the gold questions

Top-k BM25 results against the gold dates of the 5 questions that have one.

| Change | recall@1 | recall@5 | MRR | missed |
|---|---|---|---|---|
| Plain BM25 | 0.60 | 0.60 | 0.60 | q1, q3 |
| + light stemming | 0.80 | 0.80 | 0.80 | q3 |
| + question words as stopwords | 1.00 | 1.00 | 1.00 | none |

Both changes were made while looking at these same 5 questions, so the last row is a tuned score, not an estimate on
new questions. What it shows is the failure each change fixed: q1 missed on "walking" against "walk", and q3 ranked
"Did the full set of exercises" above the real answer because "did" matched.

