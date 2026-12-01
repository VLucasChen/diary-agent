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
| Retrieval | `agent/retrieval.py` | BM25 keyword search over entries, with date filters |
| Tools | `agent/tools.py` | `search_entries`, `get_entry`, `pain_trend`, `submit_answer` |
| Loop | `agent/agent.py` | Calls the model, runs tools, enforces a step limit |
| Verification | `agent/verify.py` | Keeps a claim only if its date was retrieved and its quote is verbatim |
| Safety flags | `agent/safety.py` | Finds worrying entries by code over the whole diary, shown verbatim |
| Model client | `agent/llm.py` | Plain HTTPS to the Messages API; a scripted fake for tests |
| Evaluation | `evals/` | Questions with known answers; precision, recall, abstention, cost |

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
python3 -m unittest discover -s tests -t .      # 31 tests, no network
python3 -m evals.run_evals --dry-run            # validate the question file
export ANTHROPIC_API_KEY=...                    # then, with a real model:
python3 -m agent.cli "When did the patient first walk without the stick?"
python3 -m evals.run_evals                      # writes results/latest.json
```

The model defaults to `claude-sonnet-5-5`; override with `DIARY_AGENT_MODEL`.

## What has and has not been checked

Checked:

- 31 unit tests pass. The agent loop is tested with a scripted stand-in model, so they cover
  the loop, tools, retrieval, verification and the evaluation scoring, **not model quality**.
- The verification tests were mutation-checked: removing the quote check, the
  retrieved-first check or the same-turn rule each makes tests fail.

Not checked:

- **No run against a live model yet.** The request format follows the Messages API but has
  not been exercised end to end. Run the evaluation and record real numbers below.
- The synthetic diary is small and clean (42 entries, templated filler). Real notes have
  typos, negation and near-duplicate events, so expect lower scores there.
- BM25 only matches shared words. A question phrased with different vocabulary than the
  diary will miss; that is the first exercise in `LEARN.md`.

## Results

_None yet. Run `python3 -m evals.run_evals` and paste the summary here, with the model name
and date. Do not publish numbers you have not produced._

## Limits

No authentication, no persistence, one patient per run, English only.
