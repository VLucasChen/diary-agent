<h1 align="center">diary-agent</h1>

<p align="center">
  <b>What did the patient actually write? Answered with a quote for every claim.</b><br>
  A tool-use LLM agent that answers a clinician's questions about a recovery diary, where code, not the model, decides
  which claims survive.
</p>

<p align="center">
  <a href="#run-it"><b>Run it</b></a> ·
  <a href="#how-it-works"><b>How it works</b></a> ·
  <a href="#engineering-decisions"><b>Decisions</b></a> ·
  <a href="#evaluation"><b>Evaluation</b></a> ·
  <a href="LEARN.md"><b>Learning notes</b></a>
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
to check. diary-agent lets the model search the diary with tools, but every statement it returns must carry a
verbatim quote from an entry it actually retrieved, and the code drops any statement that cannot show one. The hard
part is not getting an answer but knowing which parts of it to trust, and measuring that.

*A personal project (2026) to learn agents, retrieval and LLM evaluation by building them without a framework.*

> **Synthetic data only. Not a medical device.** It reports what a patient wrote. It does not diagnose, treat or
> give advice, and its safety keyword list would need clinical review before any real use.

## Highlights

- **Unsupported claims are removed by code.** A claim is kept only if its quote appears verbatim in an entry the
  agent retrieved before answering; the model cannot talk its way past a string match.
- **All answerable questions correct, all unanswerable ones refused** on a 9-question benchmark with Claude Sonnet,
  with every citation verified.
- **Token use on an unanswerable question down 44%**, from the step limit (8 steps) to 6, after the evaluation showed
  the agent searching repeatedly for something that is not there; checked on two held-out questions.
- **Every run is traced step by step**: each tool call with its arguments and what came back, saved per question, which
  is how the evaluation's weak spots were diagnosed rather than guessed.
- **48 offline tests, mutation-checked**, with a scripted stand-in model and mocked HTTP, so the loop, verification,
  tracing and both API adapters are tested without a key.

## What it looks like

A real run with `claude-sonnet-5-5`:

```text
$ python3 -m agent.cli "When did the patient first walk without the stick?"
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
    L -->|tool call| T["Tools<br/>search_entries · get_entry · pain_trend"]
    T -->|results, recorded as seen| L
    L -->|submit_answer| V{"Verify each claim<br/>date retrieved? quote verbatim?"}
    V -->|yes| K[Kept claims with quotes]
    V -->|no| D[Dropped, with the reason]
    S[Safety keywords over whole diary] --> O[Answer]
    K --> O
    M[pain_trend numbers, from code] --> O
```

1. The model gets the question and four tools. It searches the diary (BM25 with date filters), opens single entries
   and asks for pain statistics; each entry it sees is recorded.
2. It finishes by calling `submit_answer` with claims of the form *statement, date, quote*, or no claims if the diary
   does not answer the question.
3. Code checks each claim: the date must have been retrieved before the submit call, and the quote must appear in that
   entry (ignoring case and whitespace, at least 8 characters). Failures are dropped with a reason.
4. Safety flags and pain statistics are added from code and shown as returned.

| Piece | File | Job |
|---|---|---|
| Loop | [`agent/agent.py`](agent/agent.py) | Calls the model, runs tools, enforces a step limit |
| Tools | [`agent/tools.py`](agent/tools.py) | Tool schemas and their implementations; errors go back to the model as data |
| Retrieval | [`agent/retrieval.py`](agent/retrieval.py) | BM25 with light stemming, written from scratch |
| Verification | [`agent/verify.py`](agent/verify.py) | Keeps a claim only if its date was retrieved and its quote is verbatim |
| Safety flags | [`agent/safety.py`](agent/safety.py) | Finds worrying entries by keyword, shown verbatim |
| Model client | [`agent/llm.py`](agent/llm.py) | Claude and Gemini over plain HTTPS behind one interface |
| Evaluation | [`evals/`](evals) | Retrieval-only recall/MRR, and end-to-end precision, recall, abstention, cost |

## Engineering decisions

- **Verification by string matching, not by another model.** A second model judging the first would be another
  thing to trust. An exact match is crude but cannot be argued with, and the tests prove it: removing the quote check,
  the retrieved-first check or the same-turn rule each makes tests fail.
- **Sources must be retrieved first.** A quote that happens to match an entry the model never looked up is still
  dropped, because the model could only have known it from somewhere else.
- **Numbers come from code.** Pain trends are computed by the `pain_trend` tool and reported as returned; the model
  never writes a number.
- **Safety is not left to the model.** Worrying entries are found over the whole diary, whatever was asked, so a
  summary cannot soften or omit them.
- **Abstaining is a valid answer,** and three evaluation questions exist only to check that the agent refuses.
- **Measure retrieval apart from the model.** A retrieval-only evaluation separates "the search never found it" from
  "the model ignored it", and costs nothing to run.
- **No framework, no dependencies.** The tool-use protocol, the two API formats and the translation between them are
  visible in about 600 lines of standard-library Python.

## Evaluation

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
  5 steps in run 3 held 8 searches.
- **One run each.** Output varies between runs (q3 and q5 cited a different number of entries), so small differences
  in steps or tokens are noise.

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

- **Steps undercount the work.** The prompt rule cut steps, but the model packs several searches into one step: 8
  searches here. Tool calls per question, not steps, is the number to watch.
- **The model checked the tool before concluding absence.** Step 3 searches for "pain", which it expects to find, to
  rule out a broken search; its note says so. Reasonable, and one call it could skip.
- **Retrieval returns noise the model has to filter.** In q8, "surgeon follow-up appointment" returned 5 unrelated
  entries about stiffness that "loosened up" after a shower, matched only on "up" from "follow-up". The model ignored
  them and abstained correctly, but a weaker model might cite them. Splitting hyphenated words before stopwording,
  or a minimum score, would remove this.

### Retrieval only, no model

`python3 -m evals.retrieval_eval`: top-k BM25 results against the gold dates of the 5 questions that have one.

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
python3 -m unittest discover -s tests -t .      # 48 tests, no network
python3 -m evals.run_evals --dry-run            # check the question file against the diary
python3 -m evals.retrieval_eval                 # retrieval quality, no model
```

With a live model, set the key in your own shell and never commit it:

```bash
export ANTHROPIC_API_KEY=...                    # or GEMINI_API_KEY=...
python3 -m agent.cli "When did the patient first walk without the stick?"
python3 -m evals.run_evals                      # writes results/latest.json, with a trace per question
python3 -m evals.show_trace q6                  # every step and tool call for one question
```

`agent.cli` takes `--trace` to print the same for a single question.

Claude is used unless only `GEMINI_API_KEY` is set; force one with `DIARY_AGENT_PROVIDER=anthropic|gemini`. Models:
`DIARY_AGENT_MODEL` (default `claude-sonnet-5-5`) and `GEMINI_MODEL` (default `gemini-2.5-flash`). For the Gemini free
tier, `--pause 10` spaces out questions, and 429 responses are retried after the delay the server suggests.

> On the Gemini free tier, Google may use prompts and responses to improve its products. This repository only ever
> sends the synthetic diary. Do not point it at real patient data.

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.10+, standard library only |
| Models | Anthropic Messages API and Google Gemini `generateContent`, called over raw HTTPS with `urllib` |
| Agent | Hand-written tool-use loop with a step limit; tool errors returned to the model as data |
| Retrieval | BM25 written from scratch, light stemming, date filters |
| Evaluation | Gold-date questions, abstention and computed-metric checks; recall@k and MRR for retrieval |
| Observability | Per-step trace (latency, tokens, tool arguments and outcomes, step-limit and early-stop markers) saved with each evaluation |
| Quality | `unittest` with a scripted model and mocked HTTP, mutation-checked; GitHub Actions on Python 3.10 and 3.13 |

## Status and limitations

- **Small, clean, synthetic data.** 42 templated entries and 9 questions. Real notes have typos, negation ("no
  swelling today") and near-duplicate events, so expect lower scores on them.
- **A verbatim quote is not proof of support.** The verifier checks that a quote exists, not that it supports its
  statement; a real quote attached to a wrong claim would pass.
- **Keyword retrieval only.** Stemming links "walked" and "walking" but not "swelling" and "swollen", and nothing links
  "physio" to "physiotherapy". An embedding retriever compared against BM25 is the first exercise in
  [LEARN.md](LEARN.md).
- **The Gemini adapter has not been run against the live API.** It is tested against the published format with HTTP
  mocked; the evaluation numbers above are from Claude.
- **Tracing, not monitoring.** Traces are saved per run on the local machine; there is no deployment, so no
  dashboards, alerts or production logs.
- No authentication, no persistence, one patient per run, English only, command line only.

## Contact

**Lucas Huang** · [github.com/VLucasChen](https://github.com/VLucasChen) · [linkedin.com/in/lucasvchen](https://www.linkedin.com/in/lucasvchen)

MIT licence, see [LICENSE](LICENSE).
