<h1 align="center">diary-agent</h1>

<p align="center">
  <b>What did the patient actually write? Answered with a quote for every claim.</b><br>
  A tool-use LLM agent that answers a clinician's questions about a recovery diary, where code, not the model, decides
  which claims survive.
</p>

<p align="center">
  <a href="https://vlucaschen.github.io/diary-agent/"><b>Live demo</b></a> ·
  <a href="#run-it"><b>Run it</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#engineering-decisions"><b>Decisions</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="#roadmap"><b>Roadmap</b></a>
</p>

<p align="center">
  <a href="https://github.com/VLucasChen/diary-agent/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/VLucasChen/diary-agent/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Claude API" src="https://img.shields.io/badge/LLM-Claude%20%7C%20Gemini-D97757">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-brightgreen">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-blue"></a>
</p>

A clinician has a few minutes before an appointment and a patient's diary of several weeks. A language model can
summarise it fluently, and that is the problem: it will also state things the diary never says, and nobody has time
to check. diary-agent lets the model search the diary with tools, but every statement it returns must carry
verbatim quotes from entries it actually retrieved (one entry usually, up to three when the statement connects
entries), and the code drops any statement that cannot show every one of them. The hard
part is not getting an answer but knowing which parts of it to trust, and measuring that.

*Personal project, 2026. Built without an agent framework, so every model call, tool call and token can be traced,
tested and measured.*

> **Synthetic data only. Not a medical device.** It reports what a patient wrote. It does not diagnose, treat or
> give advice, and its safety keyword list would need clinical review before any real use.

## Highlights

- **Unsupported claims are removed by code.** A claim is kept only if every quote it cites appears word for word in an entry the
  agent retrieved before answering; the model cannot talk its way past a string match.
- **All answerable questions correct, all unanswerable ones refused** on a 9-question benchmark with Claude Sonnet,
  with every citation verified.
- **Token use on an unanswerable question down 44%**, from the step limit (8 steps) to 6, after the evaluation showed
  the agent searching repeatedly for something that is not there; checked on two held-out questions.
- **Every run is traced step by step**: each tool call with its arguments and what came back, saved per question, which
  is how the evaluation's weak spots were diagnosed rather than guessed.
- **BM25, embeddings and hybrid retrieval measured side by side** on 33 queries. On the 13 that share no word with
  the answer, BM25 finds none and embeddings find all 13 in the top 5; the hybrid comes second, and the evaluation
  shows why. Inside the agent, all three answered identically; embeddings cut tool calls by a quarter at the same
  token cost, and the hybrid used the most tokens.
- **Three layers of trust, each doing what it can do reliably.** Code drops claims that cannot show a source; an
  optional second model call (`--judge`) flags claims whose real quote does not support what they say, and caught 14
  of 14 such cases with no false alarms, after its first live run inside the agent exposed a gap the hand-written
  cases had missed; a clinician approves each claim before anything is saved (`--review`), and the report records
  who decided.
- **The tools are also an MCP server,** so Claude Desktop, Claude Code or any MCP client can search the diary, with a
  `check_claims` tool that applies the same verifier.
- **Prompt caching cut cost by 45%** on the questions that ran the same steps with and without it, at the same
  token count; cache reads and an estimated dollar cost are reported per question.
- **A review page for clinicians** (React + TypeScript over a small FastAPI layer): claims with their quotes, a
  timeline of the diary showing which days an answer rests on, and sign-off. It calls the same agent and review code
  as the command line; the agent itself stays standard-library Python.
- **A second, harder diary** with drug names and doses, typos, negation, repeated events and keyword-list misses,
  built to break what the first one could not. Embeddings still beat BM25 and the hybrid on it.
- **Spoken entries, and what transcription does to them.** `--audio` transcribes a recording with whisper.cpp on the
  machine (nothing uploaded) and adds it as an entry. Measured on 60 clips of 10 scripted entries: word error rate
  2 to 4% on synthetic speech in four conditions, 20% on one non-native human speaker reading once, where 7 of 10
  clips lost a negation, number or side; a careful second reading and a model three times the size together got
  that to 12% and 2 of 10. Fed to the agent (four runs), 11 of 15 verified claims quoted a transcription error and
  4 to 5 quoted the lost phrase itself ("not on the flight" for "not on the flat"); the careful reading cut the
  word errors by a third and the tainted claims from 11 to 10: the verifier proves a quote is in the transcript,
  not that the transcript is what was said. Whisper's own confidence does not separate the wrong words, so it is
  shown, not used as a gate, and the speaker confirms the transcript before it becomes an entry.
- **Follow-up questions.** A conversation keeps a recap of the earlier turns (claims and citations, not tool
  results) under a size budget, and an entry retrieved earlier in the session may be cited later. On three
  conversations of three turns, every pronoun ("that", "them", "afterwards", "that day") resolved to the right
  entry in every run.
- **Memory that advises and never testifies.** Reviewers' decisions are recorded on release and recalled for
  similar questions as notes the model is told are not evidence; a claim still needs a quote from an entry
  retrieved in this session.
- **Monitoring, not just traces.** The web API logs every request (sizes and outcomes, not the question), saves
  its trace, and serves drop rate, abstention rate, flags, errors, latency and cost over a window, with alerts when
  a rate crosses a threshold; the page shows them.
- **213 offline Python tests** (the core ones mutation-checked), with a scripted stand-in model and mocked HTTP, so the loop,
  verification, judge, review, MCP server, web API, tracing and both API adapters are tested without a key; the web
  page adds 43 component tests and 4 end-to-end tests in a browser.

## What it looks like

A real run with `claude-sonnet-5-5`:

```text
$ python3 -m agent.cli "When did the patient first walk without the stick?"
python3 -m agent.chat                           # several questions in one session; Ctrl-D ends it
NEEDS CLINICIAN ATTENTION (found by code, shown verbatim):
  2026-09-25: Skipped the exercises. Feels hopeless, I keep thinking there is no point and I am giving up on this.

- The earliest diary entry mentioning walking without the stick is 2026-10-01, when the patient walked to the park and back without it.
    [2026-10-01] "Walked to the park and back without the stick."

note: Searches for "stick" up to 2026-10-01 found only this entry. The diary doesn't explicitly say it was the first time, so earlier unrecorded attempts are possible.

3 steps, 3 tool calls, 5058 in / 491 out tokens
```

The attention block comes from code over the whole diary, not from the model, so it appears whatever was asked.

## How it works

```mermaid
flowchart LR
    Q[Question] --> L[Agent loop]
    L -->|tool call| T["Tools<br/>search_entries · get_entry · pain_trend · compare_periods"]
    T -->|results, recorded as seen| L
    L -->|submit_answer| V{"Verify every citation<br/>date retrieved? quote verbatim?"}
    V -->|yes| K[Kept claims with quotes]
    V -->|no| D[Dropped, with the reason]
    S[Safety keywords over whole diary] --> O[Draft answer]
    K --> O
    M[pain_trend / compare_periods numbers, from code] --> O
    K -.->|"--judge"| J{"Second model: does the quote<br/>support the statement?"}
    J -.->|flag, never delete| O
    O -.->|"--review"| R{"Clinician approves<br/>each claim, then releases"}
    R -.-> F[Signed-off report]
```

0. If the entry was spoken (`--audio`), whisper.cpp transcribes it on this machine first and the transcript is
   shown, with any word it was unsure of, and the speaker is asked to confirm it before it becomes the entry for
   that day (`--accept-transcript` skips the question, for scripts). From here on it is text like any other, which
   is the risk: a mis-heard word is now a quotable source
   ([measured below](#speech-input-what-transcription-does-to-a-diary-entry-2026-12-21)); the confirmation is there
   because nothing automatic in that measurement separated the wrong words.
1. The model gets the question and five tools. It searches the diary (BM25 by default, or embeddings or a hybrid with
   `--retriever`; all with date filters), opens single entries
   and asks for pain statistics for one period or a comparison of two; each entry it sees is recorded.
2. It finishes by calling `submit_answer` with claims of the form *statement* plus one to three *citations* (date,
   quote), or no claims if the diary does not answer the question. More than one citation is for statements that
   connect entries: a change, a "first", something resumed or stopped.
3. Code checks every citation: the date must have been retrieved before the submit call, and the quote must appear in
   that entry (ignoring case and whitespace, at least 8 characters). A claim is kept only if all of its citations
   pass; one failure drops the whole claim, with the reason.
4. Safety flags and pain statistics are added from code and shown as returned.
5. Optionally (`--judge`), a second model call reads each kept claim's cited entries, quotes and statement and marks claims
   the quote does not support. A claim that says "first", "earliest" or "the only time" gets a second call that
   shows the judge the other entries that matter (earlier ones, or all of them) and asks whether any describes the
   same event. Marked claims stay in the answer with the judge's reason.
6. Optionally (`--review report.json`), a clinician approves or rejects each claim and then releases the report.
   Approved claims are released as the answer; rejected ones are kept apart, with the reviewer's reason, as a
   record. The report carries the reviewer's name and time. Stopping, or not releasing, saves nothing.
7. A follow-up question (`agent.chat`, or the page's "Ask a follow-up") runs the same loop with a recap of the
   earlier turns in front of it: each question, its verified claims with their citations, its note. Tool results
   are not carried over; they are most of a turn's tokens and the surviving quotes are already in the claims. The
   recap has a character budget and sheds the oldest turns' detail first. Entries retrieved earlier in the session
   count as retrieved, and dates that earlier verified claims cited may be named without a citation.
8. On release, the decisions are recorded ([`agent/memory.py`](agent/memory.py)); a later question on the same
   patient recalls the nearest earlier reviews as notes, shown to the clinician and given to the model as "not
   evidence". The web API also logs each request and review ([`server/monitor.py`](server/monitor.py)) and
   serves the aggregates at `/api/metrics`.

| Piece | File | Job |
|---|---|---|
| Loop | [`agent/agent.py`](agent/agent.py) | Calls the model, runs tools, enforces a step limit |
| Tools | [`agent/tools.py`](agent/tools.py) | Tool schemas and their implementations; errors go back to the model as data |
| Retrieval | [`agent/retrieval.py`](agent/retrieval.py) | BM25 with light stemming, written from scratch; embedding and hybrid (RRF) indexes |
| Verification | [`agent/verify.py`](agent/verify.py) | Keeps a claim only if every citation (up to three) names a retrieved entry and quotes it verbatim |
| Judge | [`agent/judge.py`](agent/judge.py) | Second model call: do the cited entries, read together, support the statement? Flags, never deletes |
| Review | [`agent/review.py`](agent/review.py) | Clinician approves or rejects each claim, then releases; only approved claims are released as the answer |
| Session | [`agent/session.py`](agent/session.py) | Follow-up turns: bounded recap of earlier turns, sources carried over, dates established earlier exempt |
| Memory | [`agent/memory.py`](agent/memory.py) | Records released reports; recalls earlier reviewers' decisions for similar questions, as hints |
| Monitoring | [`server/monitor.py`](server/monitor.py) | Request log, trace per request, `/api/metrics` with alerts |
| MCP server | [`agent/mcp_server.py`](agent/mcp_server.py) | The same tools over MCP (JSON-RPC on stdio), plus `check_claims` |
| Safety flags | [`agent/safety.py`](agent/safety.py) | Finds worrying entries by keyword, shown verbatim |
| Model client | [`agent/llm.py`](agent/llm.py) | Claude and Gemini over plain HTTPS behind one interface; prompt caching, cost estimate |
| Embeddings | [`agent/embeddings.py`](agent/embeddings.py) | Gemini embeddings behind a cache file, so evaluation runs offline |
| Evaluation | [`evals/`](evals) | Retrieval-only recall/MRR; end-to-end precision, recall, abstention, cost; judge accuracy |

## Engineering decisions

- **Code removes, the judge only flags, a person decides.** An exact string match is crude but cannot be argued
  with, so only code deletes claims; the tests prove it: removing the quote check, the retrieved-first check or the
  same-turn rule each makes tests fail. Whether a real quote supports its statement needs reading, so a second model
  call checks that, but a model can be wrong too, so its verdict is shown to the clinician rather than acted on, and
  its own error rate is measured on labelled cases ([`evals/judge_eval.py`](evals/judge_eval.py)). Two more checks
  sit between the two because they are about form, not meaning: a claim that names a diary date it does not cite is
  dropped, and a single-citation claim that says "before", "later", "again" or "switched" when its entry does not is
  marked for the clinician, with no model involved.
- **Nothing is released without sign-off.** The agent's answer is a draft. The report on disk contains only claims a
  named reviewer approved; end of input, stopping part way or declining the final release all save nothing. Safety
  entries and computed numbers are released as they are, because the model did not write them.
- **Sources must be retrieved first.** A quote that happens to match an entry the model never looked up is still
  dropped, because the model could only have known it from somewhere else.
- **Numbers come from code.** Pain trends are computed by the `pain_trend` tool, and the change between two periods
  by `compare_periods` (second minus first), and reported as returned; the model never does the arithmetic.
  `compare_periods` was added after runs 1 to 5 below.
- **Safety is not left to the model.** Worrying entries are found over the whole diary, whatever was asked, so a
  summary cannot soften or omit them.
- **Abstaining is a valid answer,** and three evaluation questions exist only to check that the agent refuses.
- **Cache the prefix that every step resends.** The loop resends the tools, the system prompt and the whole
  conversation on every step. One cache breakpoint on the system prompt (tools render before it) and one that moves
  to the end of the conversation let step N read what step N-1 sent at a tenth of the price or less. Token totals
  still count cached input, so they stay comparable with the uncached runs below; `DIARY_AGENT_CACHE=0` turns it off.
- **MCP serves tools, not guarantees.** Over MCP the client runs its own model and loop, so this server cannot force
  verification; it offers `check_claims`, scoped to everything it has returned since it started (the whole
  session, not one question: the server cannot see where a question ends), and says in its instructions to use it. Inside `agent.agent`, code enforces the same rule.
- **A follow-up carries claims, not the transcript.** Replaying every tool result would make each turn cost what
  all the earlier ones did; the recap keeps what survived verification, with its citations, and a budget that
  degrades the oldest turns first. The price is that the model must look an entry up again to quote more of it,
  and the evaluation records whether it did.
- **Memory steers, it does not testify.** What reviewers decided last time is worth knowing and worth showing, but
  it was never retrieved in this session, so nothing in it can be cited. The verifier does not know memory exists.
- **Monitor what needs no ground truth.** In production there is no answer key, so recall cannot be computed; the
  verifier's drop rate can, and so can abstentions, flags, errors, latency and cost. Those are what `/api/metrics`
  reports and what the alerts watch, with thresholds taken from the evaluation runs, not tuned on traffic.
- **Measure retrieval apart from the model.** A retrieval-only evaluation separates "the search never found it" from
  "the model ignored it", and costs nothing to run.
- **No framework, no dependencies.** The tool-use protocol, the two API formats and the translation between them are
  visible in about 2,000 lines of standard-library Python, MCP server, sessions and memory included. The optional web layer (`server/`,
  `web/`) has its own dependencies; the agent package does not.

## Evaluation

| What | Result |
|---|---|
| Answerable questions (5) | All correct in every run, citation precision 1.0 |
| Unanswerable questions (3) | Refused in every run that asked them, with every retriever |
| Prompt rule against over-searching | q6 tokens 19,363 → 10,892 (−44%), held-out q8 and q9 stop in 3 steps |
| Retrieval, paraphrased queries (13) | recall@5: BM25 0.00, embeddings 1.00, hybrid 0.92 |
| BM25 / embeddings / hybrid inside the agent | Same answers; tool calls 41 / 31 / 33 (with submit), tokens 44,720 / 44,644 / 48,147 |
| Judge on labelled claims (28) | 14/14 wrong claims caught, 0/14 false alarms |
| Judge inside the agent | First run: 2 false alarms, a design bug, fixed; second run: 1 flag, defensible |
| Prompt caching | Cost −45% at the same token count (6 questions with equal steps) |
| Harder diary (v2), retrieval | recall@1 on 10 paraphrased or misspelt queries: BM25 0.00, embeddings 0.90, hybrid 0.40 |
| Harder diary (v2), agent | 14 questions: citation precision 1.0 with every retriever; gold recall BM25 0.955, others 1.0 |
| Speech input (whisper.cpp) | WER 1.6–3.5% on 40 synthetic clips; one non-native speaker, 10 sentences: 20.5% first read with `small.en`, 11.9% careful read with `medium.en`; 7 and 2 of the 10 lost a meaning-bearing phrase. Native-speaker reference, 100 LibriSpeech utterances on the same machine: 3.0% and 2.5% |
| Transcription errors reaching the answer | 11 of 15 verified claims quoted an error; 4 quoted a lost negation, number or side |

Details, method and caveats for each follow.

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
[`data/make_synthetic_v2.py`](data/make_synthetic_v2.py) writes a second synthetic patient over the same six weeks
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
table above. Every other run has a compact copy in [`results/summaries/`](results/summaries/) (summary block, one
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
related to another entry. Two checks in [`agent/verify.py`](agent/verify.py) now run before any judge:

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

One run, one model, the smallest Gemini: enough to say the adapter works, not to compare the models.

### Conversations: follow-up questions (2026-12-15)

`python3 -m evals.run_conversations --judge`, three conversations of three turns on the first diary
([`evals/conversations.json`](evals/conversations.json)), BM25, `claude-sonnet-5-5`, three runs. The follow-ups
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
- **Fourteen turns** ([`evals/conversations_longer.json`](evals/conversations_longer.json)): twelve answered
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
times with the recalled notes and five times without ([`evals/memory_cases.json`](evals/memory_cases.json)).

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

**Data.** Ten diary entries written to be spoken ([`evals/asr_script.json`](evals/asr_script.json)), each with
phrases that flip the meaning if mis-heard: a negation ("no swelling"), a number ("pain 3", "90 degrees"), a date
("the 15th"), a side ("left knee"), a near-neighbour ("without the stick"). Every entry exists as six clips: macOS
text-to-speech in four conditions (as is; brown noise mixed in; 1.35× speed; a 300–3400 Hz phone band), made by
[`evals/make_asr_audio.py`](evals/make_asr_audio.py), and one human reading, a single non-native English speaker
on a phone in a quiet room, twice: a first read at normal pace, and later the same day a careful read, slow and
deliberate, as someone who has been told the machine mis-hears them would speak. The TTS matrix gives control: when
a word is lost, the other three clips of the same sentence say whether the condition or the sentence is to blame.
The two human takes are the only speech here, and the only two conditions that were not manufactured. They are not
committed (a voice is personal data); their transcripts and scores are, in
[`results/summaries/asr.json`](results/summaries/asr.json) and the `asr-human-*.json` files beside it, so the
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
[`asr-human-small.json`](results/summaries/asr-human-small.json) and
[`asr-human-medium.json`](results/summaries/asr-human-medium.json), transcription only; the agent stage below was
run on both takes with `small.en` and not with `medium.en`. `large-v3` was not run. Ten clips through `medium.en`
took 23 seconds on this laptop, so speed is not the obstacle; the file is 1.5 GB against 470 MB.

**A native-speaker reference.** Nobody else was available to read the script, so the nearest thing to a second
speaker is a public corpus: 100 utterances drawn with a fixed seed from LibriSpeech test-clean (audiobooks read by
36 mostly native speakers, 2,145 words, with the text they read), transcribed on the same machine with the same two
models and scored by the same functions ([`evals/asr_reference.py`](evals/asr_reference.py); the corpus is 346 MB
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
[`asr-librispeech-small.json`](results/summaries/asr-librispeech-small.json) and
[`asr-librispeech-medium.json`](results/summaries/asr-librispeech-medium.json).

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

Results: [`asr.json`](results/summaries/asr.json) (run 1) and `asr-human-small-agent*.json` (the other three, each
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

## Run it

Python 3.10 or later, nothing to install. No key is needed for the tests or the retrieval evaluation:

```bash
python3 -m unittest discover -s tests -t .      # 269 tests, no network (37 web API tests skip without FastAPI)
python3 -m evals.run_evals --dry-run            # check the question file against the diary
python3 -m evals.judge_eval --dry-run           # check the judge's labelled cases
python3 -m evals.retrieval_eval                 # BM25 vs embeddings vs hybrid, from the committed cache
```

`run_evals` and `retrieval_eval` take `--diary` and `--questions` (and `retrieval_eval` also `--queries`) to run on
the harder diary: `data/synthetic_diary_v2.json`, `evals/questions_v2.json`, `evals/retrieval_queries_v2.json`.

With a live model, set the key in your own shell and never commit it:

```bash
export ANTHROPIC_API_KEY=...                    # or GEMINI_API_KEY=...
python3 -m agent.cli "When did the patient first walk without the stick?"
python3 -m evals.run_evals                      # writes results/latest.json, with a trace per question
python3 -m evals.summarise_runs                 # compact, committed copies: results/summaries/
python3 -m evals.show_trace q6                  # every step and tool call for one question
python3 -m evals.judge_eval                     # how often the judge is right, on 28 labelled claims
python3 -m evals.run_evals --judge              # the agent evaluation with the judge on
```

Ask with a second-model check, then sign the answer off:

```bash
python3 -m agent.cli "Did the physio change the exercises?" --judge \
    --review reports/physio.json --reviewer "Dr Lee"
```

A spoken entry, transcribed on this machine and added to the diary for this run, then the question:

```bash
brew install whisper.cpp                        # or build it; the model is a separate download
export DIARY_AGENT_WHISPER_MODEL=~/whisper-models/ggml-small.en.bin
python3 -m agent.cli "Was there any swelling on 2026-10-13?" \
    --audio entry.wav --audio-date 2026-10-13 --pain 3 --mobility 7   # shows the transcript, asks y/N, then answers
python3 -m evals.asr_eval --dry-run             # the script and the clips (CI runs this; whisper itself does not run in CI)
python3 -m evals.asr_eval                       # transcribe the 60 clips and score them
python3 -m evals.asr_eval --agent human         # then ask the agent about each human transcript (needs a model key)
python3 -m evals.asr_eval --groups human --model ~/whisper-models/ggml-medium.en.bin \
    --out results/summaries/asr-human-medium.json   # the human takes through another model size, kept apart
python3 -m evals.asr_reference --root ~/datasets/librispeech/LibriSpeech/test-clean \
    --model ~/whisper-models/ggml-small.en.bin      # the native-speaker reference (download in the docstring)
```

The transcript is printed first, with any word whisper gave less than 0.5, and the speaker is asked to confirm it;
a "no" adds nothing and exits 3 (`--accept-transcript` skips the question). The scores are typed, not transcribed.
The diary file is not changed. The web page has the same path: record or upload, read the transcript with the
unsure words marked, correct it, confirm, and the entry exists for that conversation
([`web/README.md`](web/README.md)). whisper-cli reads wav, flac, mp3 and ogg; convert anything else first
(`ffmpeg -i in.m4a -ac 1 -ar 16000 out.wav`).

`agent.cli` takes `--trace` to print the same for a single question. Both take `--retriever bm25|embed|hybrid`
(default `bm25`). Anything but `bm25` embeds each search query live, so it needs `GEMINI_API_KEY` even when Claude
answers. After changing the diary or the queries, refresh the cache with `python3 -m evals.build_embeddings`.

Prompt caching is on for Claude; `DIARY_AGENT_CACHE=0` turns it off, to compare cost with and without it.
Claude is used unless only `GEMINI_API_KEY` is set; force one with `DIARY_AGENT_PROVIDER=anthropic|gemini`. Models:
`DIARY_AGENT_MODEL` (default `claude-sonnet-5-5`) and `GEMINI_MODEL` (default `gemini-3.5-flash-lite`). For the
Gemini free tier, `--pause 10` spaces out questions, and 429 responses are retried after the delay the server
suggests.

### As a web page

The demo build, with recorded answers and no server, is published at
[vlucaschen.github.io/diary-agent](https://vlucaschen.github.io/diary-agent/). To run it locally:

```bash
cd web && npm install && npm run dev:demo       # recorded answers, no server and no key
```

The live version runs the FastAPI layer (`pip install -r server/requirements.txt`, then `uvicorn server.app:app`)
beside the dev server; with `DIARY_AGENT_WHISPER_MODEL` set it also takes spoken entries, transcribed on the server
and confirmed by the speaker in the page. See [`web/README.md`](web/README.md) for both, the API and the tests.

### As an MCP server

```bash
python3 -m agent.mcp_server                     # stdio; logs on stderr
```

Tools: `search_entries`, `get_entry`, `pain_trend`, `compare_periods`, `attention_entries`, `check_claims`. To use it
from Claude Code, run `claude mcp add diary -e PYTHONPATH="$PWD" -- python3 -m agent.mcp_server` in this folder;
for Claude Desktop, add
`"command": "python3", "args": ["-m", "agent.mcp_server"], "env": {"PYTHONPATH": "<path to this folder>"}` under
`mcpServers` in its config file. No key is needed with the default BM25 search. The Claude Code setup above has been
tested: Claude Code connected, called `search_entries` and `check_claims`, and got the 2026-09-25 entry and
"kept: 1, dropped: 0" back. The Claude Desktop setup has not been tried.

> On the Gemini free tier, Google may use prompts and responses to improve its products. This repository only ever
> sends the synthetic diary. Do not point it at real patient data.

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+, standard library only (the agent); TypeScript for the web page |
| Speech | whisper.cpp (`small.en`, and `medium.en` for the size comparison) as a local process, per-word probabilities read from its JSON; WER, critical-phrase and confidence scoring written here; macOS TTS plus ffmpeg for the synthetic clips; in the web page a WAV recorder written in the page (Web Audio, no library) |
| Models | Anthropic Messages API and Google Gemini `generateContent` / `batchEmbedContents`, called over raw HTTPS with `urllib` |
| Agent | Hand-written tool-use loop with a step limit; tool errors returned to the model as data |
| Checking | String verification in code; optional second-model judge; clinician sign-off before anything is saved |
| Interop | MCP server over stdio (JSON-RPC 2.0), written from the spec with no SDK |
| Web | React + TypeScript + Vite page over a FastAPI layer that calls the same agent, session, memory and review code; follow-up turns, recalled reviewer decisions, an Ops panel |
| Retrieval | BM25 written from scratch (light stemming, date filters); Gemini embeddings with cosine similarity; hybrid by reciprocal rank fusion. No vector database: the vectors are a Python list |
| Evaluation | Gold-date questions, abstention and computed-metric checks; recall@k and MRR for retrieval; judge catch and false-alarm rates on labelled claims |
| Observability | Per-step trace (latency, tokens and cache reads, tool arguments and outcomes, step-limit and early-stop markers) saved with each evaluation; the web API keeps a request log and a trace per request and serves rates, latency, cost and alerts at `/api/metrics` |
| Cost | Prompt caching (system prompt plus moving conversation breakpoint); per-question cost estimate at list prices |
| Quality | `unittest` with a scripted model and mocked HTTP, mutation-checked; Vitest and Playwright for the page; GitHub Actions on Python 3.10 and 3.13 and Node 22 |

## Status and limitations

- **Small, synthetic data.** Two diaries of 42 templated entries (19 and 32 distinct texts), 9 and 14 agent
  questions, 33 retrieval queries each. The second adds typos, negation and repeated events, but they were planted
  by the person who built the system, who also wrote the queries; real notes will fail in ways nobody planned.
- **A verbatim quote is not proof of support.** The verifier checks that a quote exists, not that it supports its
  statement; a real quote attached to a wrong claim passes it. The judge exists for this, but it is off by default,
  only flags, and is itself a model.
- **The judge's labelled cases were written by the person who built it,** and the first live run inside the agent
  showed what that misses. 28 cases and one model, run once; a perfect score means no failure was seen on them, not
  that the judge has none.
- **The "first" and "only" check has run live only on claims that were right.** On the harder diary it checked the
  v09 claims in three runs and flagged none, correctly, and in 36 later runs it flagged none of 72 such claims,
  all of which were right; it has not yet been seen catching a wrong "first". Its word
  list is matched loosely, so some claims get an extra call they do not need. The labelled-case numbers and the
  first diary's agent numbers are from before it.
- **The agent still searches with BM25 by default.** With embeddings and with the hybrid it gave the same answers
  (runs 4 and 5, one run each of 9 questions); embeddings used fewer tool calls at the same cost, the hybrid used more
  tokens. BM25 needs no key and no network, and nothing here shows either alternative is worth that dependency yet.
- **The Gemini chat adapter has been run live once** (2026-12-15, `gemini-3.5-flash-lite`, see above); every
  other agent number here is from Claude. That one run found an adapter bug, a model that wrote a tool call as
  text, and a judge that ignored an instruction, so treat the adapter as working, not as measured.
- **Monitoring of a service nobody runs yet.** The request log, metrics and alerts work on the local server and
  are tested, but there is no deployment and so no traffic; the thresholds come from the evaluation runs.
- **Memory measured on two cases.** Five runs per arm showed the rejected inference and the rejected style
  disappearing (4/5 and 5/5 → 0/5); two cases, one model, the same question wording as the recorded review. A
  wrong rejection steering the model wrong has not been tested.
- **Follow-ups measured on four conversations**, three short and one of eight turns, three runs each, on the
  clean diary. The eight-turn one was run at three budgets and showed one failure mode, fixed by announcing
  omitted turns; longer histories with several turns gone have not been tried.
- **Speech was measured on one speaker.** Ten sentences read twice by one non-native speaker, plus TTS and a
  LibriSpeech sample as the native reference; whisper.cpp `small.en` and `medium.en`. `large-v3`, a second speaker
  on the same script, real patient speech, and the dedicated speech APIs were not tried, so the figures from 20%
  down to 12% are "these models on this speaker", not a rate. The speech
  path is offline and English only; it needs whisper.cpp installed, so CI checks the script and the clips but
  does not transcribe.
- **The review is a terminal prompt with a typed name,** not authentication. A real deployment would tie sign-off to
  a logged-in user and keep the record somewhere tamper-evident.
- Persistence is files under `reports/` (reports, memory, request log, traces); one patient per diary, English
  only. The web page keeps unreviewed answers and open conversations in memory and has no login.

## Roadmap

In order of what they would change:

1. **Judge cases from someone else.** Claims labelled by a person who did not build the judge, including claims
   drawn from real agent output, which is where its one design bug was found.
2. **Repair instead of mark.** Code now marks a single-citation claim that relates to another entry (12 of 168
   stored claims, 4 of them also judge flags). The next step is one extra model turn for exactly those claims:
   cite the entry the statement relies on, or reword it to what the cited entry says. Measured on flags removed
   against tokens added.
3. **Repeat what was run once.** The multi-citation runs on both diaries were done three times each; the earlier
   runs (the first diary's runs 1 to 5, the judge and caching comparisons, the single-citation runs on the harder
   diary) were done once. Every run from now on gets a committed summary; the older ones that still have files do.
4. **A similarity threshold for embedding search,** so irrelevant entries are not returned. Measured on both cost
   (tokens) and the retrieval evaluation (recall).
5. **A wrong memory.** The memory experiment recorded correct rejections. Record a wrong one (a rejection of a
   claim the diary supports) and measure whether the model drops a true claim to please the note; the design says
   memory steers but does not testify, and that is the case that would show whether the model treats it that way.
6. **Budgets by what a turn is worth.** Fourteen turns showed the one-line form of a turn is enough to answer
   from, and that dropped turns are refused honestly. The next question is which turns to keep: a turn the
   clinician cited a claim from is worth more than one that abstained, so the recap could degrade by value rather
   than by age.
7. **Speech: a second speaker.** Reading carefully and a bigger model each bought a third of the errors back and
   together left 12% WER and two meaning flips, so the remaining variables are the speaker (a native speaker on
   the same phone, and real patient speech, which is neither read nor careful) and the microphone; the LibriSpeech
   reference stands in for the first until someone can be recorded. `large-v3` is a smaller question after that
   result. Real-time (streaming) transcription and text-to-speech are out of scope: both are product features of a voice
   assistant, not checks on what reaches the clinician.

## Contact

**Lucas Huang** · [github.com/VLucasChen](https://github.com/VLucasChen) · [linkedin.com/in/lucasvchen](https://www.linkedin.com/in/lucasvchen)

MIT licence, see [LICENSE](LICENSE).
