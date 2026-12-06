# diary-agent

A small agent that answers a clinician's questions about one patient's recovery diary,
where **every statement must carry a verbatim quote from an entry the agent actually
retrieved, and the code drops any statement that cannot show it.**

> Synthetic data only. Not a medical device. It reports what a patient wrote; it does not
> diagnose, treat or advise.

## Why it exists

Language models make plausible claims that nothing supports. In a clinical setting a
shorter answer you can check beats a fluent one you cannot. This project is a small,
readable implementation of that idea, with an evaluation harness to measure it.

## How it works

```
question -> agent loop -> model asks for tools -> code runs them -> ... -> submit_answer
                                                                            |
                         claims (statement, date, quote) -> verify -> kept / dropped
```

| Piece | File | Job |
|---|---|---|
| Retrieval | `agent/retrieval.py` | BM25 keyword search with light stemming and date filters |
| Tools | `agent/tools.py` | `search_entries`, `get_entry`, `pain_trend`, `submit_answer` |
| Loop | `agent/agent.py` | Calls the model, runs tools, enforces a step limit |
| Verification | `agent/verify.py` | Keeps a claim only if its date was retrieved and its quote is verbatim |
| Safety flags | `agent/safety.py` | Finds worrying entries by code over the whole diary, shown verbatim |
| Model client | `agent/llm.py` | Plain HTTPS to Gemini or Claude behind one interface; a scripted fake for tests |
| Evaluation | `evals/` | Retrieval-only recall/MRR (no model), and end-to-end precision, recall, abstention, cost |

Design decisions worth knowing:

- **Numbers come from code.** Pain statistics are computed by the `pain_trend` tool and
  reported as returned; the model never writes a number.
- **Sources must be retrieved first.** A quote from an entry the model never looked up is
  dropped even if the text happens to match. Tools run in order, and only entries seen
  *before* the `submit_answer` block count as sources.
- **Safety is not left to the model.** Worrying entries are found by keyword over the whole
  diary and shown verbatim, so a summary cannot soften or omit them. The keyword list is
  crude and would need clinical review before real use.
- **Abstaining is a valid answer.** If the diary does not contain the answer the model
  submits no claims. One evaluation question tests exactly that.
- **No framework, no dependencies.** Standard library only, so the tool-use protocol is
  visible in about 100 lines.

## Run it

```bash
python3 -m unittest discover -s tests -t .      # 44 tests, no network
python3 -m evals.run_evals --dry-run            # validate the question file
python3 -m evals.retrieval_eval                 # retrieval quality, no model needed
```

With a live model (set the key in your own shell; never commit it):

```bash
export GEMINI_API_KEY=...                       # or ANTHROPIC_API_KEY=...
python3 -m agent.cli "When did the patient first walk without the stick?"
python3 -m evals.run_evals --pause 10           # writes results/latest.json
```

The provider is Gemini if only `GEMINI_API_KEY` is set, otherwise Claude; force one with
`DIARY_AGENT_PROVIDER=gemini|anthropic`. Models: `GEMINI_MODEL` (default `gemini-2.5-flash`)
and `DIARY_AGENT_MODEL` (default `claude-sonnet-5-5`). `--pause` spaces out questions for
free-tier rate limits; 429 responses are retried using the server's suggested delay.

> On the Gemini free tier, Google may use prompts and responses to improve its products.
> This repository only ever sends the synthetic diary. Do not point it at real patient data.

## What has and has not been checked

Checked:

- 44 unit tests pass. The agent loop is tested with a scripted stand-in model, so they cover
  the loop, tools, retrieval, verification and the evaluation scoring, **not model quality**.
- The Gemini translation (tool calls out, function results back, ids, roles) is tested both
  unit by unit and through a full agent run with HTTP faked out. Mutation-checked: breaking
  the role mapping, the call ids or the result-to-call matching each makes tests fail.
- The verification tests were mutation-checked: removing the quote check, the
  retrieved-first check or the same-turn rule each makes tests fail.

Not checked:

- **No run against a live model yet.** Both clients follow the published request formats but
  neither has been exercised against the real API. Run the evaluation and record numbers below.
- The synthetic diary is small and clean (42 entries, templated filler). Real notes have
  typos, negation and near-duplicate events, so expect lower scores there.
- BM25 only matches shared words. Stemming links "walked" and "walking" but not "swelling"
  and "swollen", and nothing links "physio" to "physiotherapy". Different vocabulary will
  miss; that is the first exercise in `LEARN.md`.

## Results

### Retrieval only (no model), `python3 -m evals.retrieval_eval`

Top-k BM25 results checked against the gold dates of the 5 questions that have one.

| Change | recall@1 | recall@5 | MRR | missed |
|---|---|---|---|---|
| Plain BM25 | 0.60 | 0.60 | 0.60 | q1, q3 |
| + light stemming | 0.80 | 0.80 | 0.80 | q3 |
| + question words as stopwords | 1.00 | 1.00 | 1.00 | none |

Read this with care: 5 questions, and both changes were made while looking at these same
questions, so the last row is a tuned score, not an estimate of quality on new questions.
What it does show is the failure each change fixed: q1 missed on "walking" vs "walk", and
q3 ranked "Did the full set of exercises" above the real answer because "did" matched.

### End to end (live model)

`claude-sonnet-5-5`, one run on 2026-12-06, `python3 -m evals.run_evals`.

| Question | Kind | Claims kept / made | Gold recall | Steps | Tokens |
|---|---|---|---|---|---|
| q1 | dated event | 1 / 1 | 1.0 | 3 | 5,734 |
| q2 | dated event | 1 / 1 | 1.0 | 2 | 2,871 |
| q3 | dated event | 5 / 5 | 1.0 | 2 | 4,196 |
| q4 | dated event | 1 / 1 | 1.0 | 3 | 5,518 |
| q5 | dated event | 2 / 2 | 1.0 | 3 | 6,051 |
| q6 | not in diary, must abstain | 0 / 0, abstained | n/a | **8** | **19,363** |
| q7 | needs computed pain stats | 2 / 2, stats returned | n/a | 2 | 3,174 |

Citation precision 1.0, mean gold recall 1.0, 46,907 tokens in total.

What this does and does not show:

- Every quote the model gave was verbatim and from an entry it had retrieved, so the verifier
  dropped nothing. That says the model cites carefully here; it does not prove each quote
  supports its statement (the gap in `LEARN.md` exercise 5).
- One run of 7 questions on a clean synthetic diary. Model output varies between runs, and
  real notes would be harder.
- **Weak spot:** q6 abstained correctly but only on its 8th and last allowed step, after
  repeated searches for something that is not there. It used 41% of all tokens. One step
  fewer and it would have been scored as unfinished.

## Limits

No authentication, no persistence, one patient per run, English only.
