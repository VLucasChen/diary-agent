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
  shows why. Inside the agent, over three runs each, embeddings used a quarter fewer tool calls and 8% fewer
  tokens than BM25, every answer correct in eight of nine runs; the hybrid used the most tokens.
- **Three layers of trust, each doing what it can do reliably.** Code drops claims that cannot show a source; a
  second model call (the judge, on by default) flags claims whose real quote does not support what they say, and caught 14
  of 14 such cases with no false alarms in each of three runs, after its first live run inside the agent exposed a
  gap the hand-written cases had missed; a clinician approves each claim before anything is saved (`--review`), and the report records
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
- **289 offline Python tests** (the core ones mutation-checked), with a scripted stand-in model and mocked HTTP, so the loop,
  verification, judge, review, MCP server, web API, speech path, tracing and both API adapters are tested without a
  key; the web page adds 53 component tests and 6 end-to-end tests in a browser.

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
    K -.->|"judge (default on)"| J{"Second model: does the quote<br/>support the statement?"}
    J -.->|flag, never delete| O
    O -.->|"--review"| R{"Clinician approves<br/>each claim, then releases"}
    R -.-> F[Signed-off report]
```

0. If the entry was spoken (`--audio`), whisper.cpp transcribes it on this machine first and the transcript is
   shown, with any word it was unsure of, and the speaker is asked to confirm it before it becomes the entry for
   that day (`--accept-transcript` skips the question, for scripts). From here on it is text like any other, which
   is the risk: a mis-heard word is now a quotable source
   ([measured in docs/evaluation.md](docs/evaluation.md#speech-input-what-transcription-does-to-a-diary-entry-2026-12-21)); the confirmation is there
   because nothing automatic in that measurement separated the wrong words.
1. The model gets the question and five tools. It searches the diary (BM25 by default, or embeddings or a hybrid with
   `--retriever`; all with date filters), opens single entries
   and asks for pain statistics for one period or a comparison of two; each entry it sees is recorded.
2. It finishes by calling `submit_answer` with claims of the form *statement* plus one to three *citations* (date,
   quote), or no claims if the diary does not answer the question. More than one citation is for statements that
   connect entries: a change, a "first", something resumed or stopped.
3. Code checks every citation: the date must have been retrieved before the submit call, and the quote must appear in
   that entry (ignoring case and whitespace, at least 8 characters). A claim is kept only if all of its citations
   pass; one failure drops the whole claim, with the reason. Two form checks follow: a claim that names a diary
   date it does not cite is dropped, and a single-citation claim with a relation word ("before", "later", "again")
   its entry lacks is marked. Claims those two catch go back to the model once, for at most two steps: cite the
   entry relied on (retrieving it first) or reword. Revisions are verified like any claim and replace the original
   only if they pass; a fabricated quote gets no second chance (`--no-repair` turns the turn off).
4. Safety flags and pain statistics are added from code and shown as returned.
5. A second model call (the judge; `--no-judge` skips it) reads each kept claim's cited entries, quotes and statement and marks claims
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
  marked for the clinician, with no model involved. Because both are about a missing citation rather than a wrong
  one, the model gets one repair turn for exactly those claims; the revision has to pass the same checks, so the
  repair can move a claim from dropped or marked to kept and never the other way.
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
  visible in about 2,300 lines of standard-library Python, MCP server, sessions and memory included. The optional web layer (`server/`,
  `web/`) has its own dependencies; the agent package does not.

## Evaluation

| What | Result |
|---|---|
| Answerable questions (5) | All correct in every run, citation precision 1.0 |
| Unanswerable questions (3) | Refused in every run that asked them, with every retriever |
| Prompt rule against over-searching | q6 tokens 19,363 → 10,892 (−44%), held-out q8 and q9 stop in 3 steps |
| Retrieval, paraphrased queries (13) | recall@5: BM25 0.00, embeddings 1.00, hybrid 0.92 |
| BM25 / embeddings / hybrid inside the agent | Three runs each: tool calls 40–44 / 31–32 / 33, mean tokens 61,173 / 56,447 / 63,627; every answer correct in 8 of 9 runs, in the ninth the named-date check dropped a true claim |
| Judge on labelled claims (28) | 14/14 wrong claims caught, 0/14 false alarms, in each of three runs |
| Judge inside the agent | First run: 2 false alarms, a design bug, fixed; second run: 1 flag, defensible |
| Prompt caching | Cost −45% at the same token count (6 questions with equal steps) |
| Harder diary (v2), retrieval | recall@1 on 10 paraphrased or misspelt queries: BM25 0.00, embeddings 0.90, hybrid 0.40 |
| Harder diary (v2), agent | 14 questions: citation precision 1.0 with every retriever; gold recall BM25 0.955, others 1.0 |
| Speech input (whisper.cpp) | WER 1.6–3.5% on 40 synthetic clips; one non-native speaker, 10 sentences: 20.5% first read with `small.en`, 11.9% careful read with `medium.en`; 7 and 2 of the 10 lost a meaning-bearing phrase. Native-speaker reference, 100 LibriSpeech utterances on the same machine: 3.0% and 2.5% |
| Transcription errors reaching the answer | 11 of 15 verified claims quoted an error; 4 quoted a lost negation, number or side |
| Repair turn for code-checked claims | Harder diary, 3 runs: 5 claims sent back, 5 fixed in one step each by citing the second entry, about 3,500 tokens apiece; 0 code marks and 0 judge flags left |
| A second model (Gemini flash-lite) | Judge: 14/14 caught, 1/14 false alarm (a "first" claim, both runs); agent: 3 runs, every submitted claim verified, 3 of 27 question-runs lost to a tool call written as text |
| Memory recall, reworded questions | Note recalled for 2/5 and 5/5 rewordings; wrong recalls for unrelated questions 7/8 → 1/8 after ignoring generic words; effect unchanged when the question is reworded (5/5 → 0/5, 4/5 → 0/5) |
| Embedding similarity threshold (0.65) | Recall unchanged, half the entries per search, but the agent re-searched on empty results: unanswerable questions 3 → 7 steps, tokens +25%; left off |

Method, runs and caveats for each row, one section per run, are in
[`docs/evaluation.md`](docs/evaluation.md):

- [End to end, live model](docs/evaluation.md#end-to-end-live-model)
- [Embedding and hybrid search inside the agent (runs 4 and 5)](docs/evaluation.md#embedding-and-hybrid-search-inside-the-agent-runs-4-and-5)
- [What the trace showed](docs/evaluation.md#what-the-trace-showed)
- [Judge, prompt caching and sign-off (2026-12-11)](docs/evaluation.md#judge-prompt-caching-and-sign-off-2026-12-11)
- [A harder diary (v2, 2026-12-14)](docs/evaluation.md#a-harder-diary-v2-2026-12-14)
- [The first diary again, three runs with multi-citation claims (2026-12-15)](docs/evaluation.md#the-first-diary-again-three-runs-with-multi-citation-claims-2026-12-15)
- [Code checks before the judge (2026-12-15)](docs/evaluation.md#code-checks-before-the-judge-2026-12-15)
- [The Gemini chat adapter, live for the first time (2026-12-15)](docs/evaluation.md#the-gemini-chat-adapter-live-for-the-first-time-2026-12-15)
- [Conversations: follow-up questions (2026-12-15)](docs/evaluation.md#conversations-follow-up-questions-2026-12-15)
- [When the recap runs out of room (2026-12-15)](docs/evaluation.md#when-the-recap-runs-out-of-room-2026-12-15)
- [Does memory change the answer? (2026-12-15)](docs/evaluation.md#does-memory-change-the-answer-2026-12-15)
- [Speech input: what transcription does to a diary entry (2026-12-21)](docs/evaluation.md#speech-input-what-transcription-does-to-a-diary-entry-2026-12-21)
- [The retriever comparison and the judge cases, three runs each (2026-12-21)](docs/evaluation.md#the-retriever-comparison-and-the-judge-cases-three-runs-each-2026-12-21)
- [The repair turn, live (2026-12-21)](docs/evaluation.md#the-repair-turn-live-2026-12-21)
- [A second model: Gemini as judge and as agent, three runs (2026-12-22)](docs/evaluation.md#a-second-model-gemini-as-judge-and-as-agent-three-runs-2026-12-22)
- [Memory recall: rewordings and a fix (2026-12-22)](docs/evaluation.md#memory-recall-rewordings-and-a-fix-2026-12-22)
- [Embedding search with a similarity threshold (2026-12-22)](docs/evaluation.md#embedding-search-with-a-similarity-threshold-2026-12-22)
- [Retrieval only, no model](docs/evaluation.md#retrieval-only-no-model)


## Run it

Python 3.10 or later, nothing to install. No key is needed for the tests or the retrieval evaluation:

```bash
python3 -m unittest discover -s tests -t .      # 289 tests, no network (37 web API tests skip without FastAPI)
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

Ask, then sign the answer off (the second-model check and the repair turn run unless `--no-judge` / `--no-repair`):

```bash
python3 -m agent.cli "Did the physio change the exercises?" \
    --review reports/physio.json --reviewer "Dr Lee"   # the judge is on by default; --no-judge skips it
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
`DIARY_AGENT_EMBED_THRESHOLD=0.65` makes embedding search return only entries at least that similar (off by
default; measured in the evaluation, where it cost more than it saved).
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
| Checking | String verification in code, with one repair turn for claims that lack a citation; second-model judge, on by default; clinician sign-off before anything is saved |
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
  statement; a real quote attached to a wrong claim passes it. The judge exists for this and is on by default, but
  it only flags, costs about 18% more tokens, and is itself a model.
- **The judge's labelled cases were written by the person who built it,** and the first live run inside the agent
  showed what that misses. 28 cases and one model, three runs; a perfect score means no failure was seen on them,
  not that the judge has none.
- **The repair turn has fixed only the easy case.** In three live runs every claim sent back was one the model
  could fix from entries it had already read, and it did, five of five. A claim that names a date it never
  retrieved, a model that resubmits unchanged, and the turn under embeddings or the hybrid have been exercised
  only by the tests.
- **The "first" and "only" check has run live only on claims that were right.** Across the 40 judge-on runs
  since 2026-12-14 it looked at 108 claims that say "first", "earliest" or "only" and flagged one, the positional
  "first to last" false alarm that its trigger now skips; all 108 were right, so it has not yet been seen catching a
  wrong "first". Its word list is matched loosely, so some claims get an extra call they do not need. The
  labelled-case numbers and the first diary's runs 1 to 5 are from before it.
- **The agent still searches with BM25 by default.** Over three runs each of 9 questions, embeddings used a quarter
  fewer tool calls and 8% fewer tokens, the hybrid 4% more tokens, every answer correct in eight of nine runs. BM25
  needs no key and no network, and a saving that small does not show either alternative is worth that dependency yet.
- **One model behind nearly every number.** `gemini-3.5-flash-lite` has three agent runs and two judge runs
  ([`docs/evaluation.md`](docs/evaluation.md#a-second-model-gemini-as-judge-and-as-agent-three-runs-2026-12-22)):
  every claim it submitted verified, but it wrote the tool call as text in 3 of 27 question-runs and flagged a
  true "first" claim as judge in both runs, which Claude never did. Those are differences between two models on
  one diary, not a comparison; the design's numbers are Sonnet's.
- **Monitoring of a service nobody runs yet.** The request log, metrics and alerts work on the local server and
  are tested, but there is no deployment and so no traffic; the thresholds come from the evaluation runs.
- **Memory measured on four cases, and its recall is word overlap.** Five runs per arm showed the rejected
  inference and the rejected style disappearing (4/5 and 5/5 → 0/5), two wrong rejections left the true claim in
  place (5/5 → 5/5), and the effect held when the question was reworded (5/5 → 0/5, 4/5 → 0/5). But recall finds
  a rewording only if a content word survives: 2 of 5 for one case, and until generic words were excluded one
  review was recalled for 7 of 8 unrelated questions. One model, two cases.
- **Follow-ups measured on five conversations**, three short, one of eight turns and one of fourteen, three runs
  each, on the clean diary. The eight-turn one was run at three budgets: right in 3/3 runs at 2,500 and 600
  characters, and at 350, where the first turn was dropped, confidently wrong in 3/3; one line in the recap
  announcing the omitted turns made that an honest refusal in 3/3. The fourteen-turn one, with three turns
  dropped at the smaller budget, was refused honestly. Conversations on the harder diary, and real clinicians' follow-ups, have not been tried.
- **Speech was measured on one speaker.** Ten sentences read twice by one non-native speaker, plus TTS and a
  LibriSpeech sample as the native reference; whisper.cpp `small.en` and `medium.en`. `large-v3`, a second speaker
  on the same script, real patient speech, and the dedicated speech APIs were not tried, so the figures from 20%
  down to 12% are "these models on this speaker", not a rate. The speech
  path is offline and English only; it needs whisper.cpp installed, so CI checks the script and the clips but
  does not transcribe.
- **Embedding search returns something for every query,** and the one thing tried against that made it worse:
  a similarity threshold that loses no recall on either diary made the agent re-search on empty results, 25%
  more tokens and one question at the step limit, so it stays off. The zero-results signal needs a stop rule
  to go with it; that pairing has not been tried.
- **The review is a terminal prompt with a typed name,** not authentication. A real deployment would tie sign-off to
  a logged-in user and keep the record somewhere tamper-evident.
- Persistence is files under `reports/` (reports, memory, request log, traces); one patient per diary, English
  only. The web page keeps unreviewed answers and open conversations in memory and has no login; `/api/transcribe`
  is open to anyone who can reach the server, has no rate limit, and runs whisper in a worker thread per request,
  so it is for one machine, not a public deployment.

## Roadmap

In order of what they would change:

1. **Judge cases from someone else.** Claims labelled by a person who did not build the judge, including claims
   drawn from real agent output, which is where its one design bug was found.
2. **The repair turn on the hard cases.** Three live runs fixed five of five code-marked claims by adding the
   citation the model already had. Not yet seen live: a claim dropped for naming a date the model never retrieved
   (the turn allows a search first), and a revision that fails again. Plant such cases, as the harder diary planted
   its traps, and measure them.
3. **Repeat what was run once.** The multi-citation runs on both diaries, the retriever comparison and the judge's
   labelled cases have been run three times each; the caching comparison, the over-searching rule (before and
   after) and the single-citation runs on the harder diary were done once. Every run gets a committed summary.
4. **A stop rule for empty embedding searches.** The 0.65 threshold restored the zero-results signal and cost 25%
   more tokens because the model kept searching; BM25's over-searching rule held it to three steps. Try the
   threshold with the rule made explicit for empty results, or applied only beyond the first few hits, and
   measure the unanswerable questions' steps.
5. **Memory recall beyond word overlap.** Three of five rewordings of one question miss the note because no word
   survives ("physio" / "physiotherapy", "rehab movements" / "exercises"). Embedding the recorded questions
   would catch them; measure recall of the rewordings and wrong recalls of the unrelated questions, as the
   recall check does now.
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
