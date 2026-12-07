# Learning path

The rule for this repo: **if you cannot explain a line, do not claim it.** Work through the
steps in order. Each ends with a question to answer out loud, as if in an interview.

## 1. The tool-use loop (`agent/agent.py`, `agent/llm.py`)

Read `run_agent` slowly. The model never runs anything. It returns a request ("call
`search_entries` with this query"); your code runs it and sends the result back; the model
reads it and decides what to do next. That loop is what "agent" means here.

- Add a `print` of each message list and run one test to watch the conversation grow.
- *Why is there a step limit? What happens if the model never calls `submit_answer`?*
- *Why do tool errors come back to the model as data instead of raising?*

## 2. Retrieval (`agent/retrieval.py`)

BM25 scores an entry higher when it contains rare query words, and discounts long entries.
Work the formula by hand for two entries.

- *Why does a rare word count for more than a common one?*
- *When does keyword search fail where meaning-based search would not?*
- *The retrieval score went from 0.60 to 1.00 by changes chosen while looking at the same 5
  questions. Why is 1.00 not a trustworthy number, and how would you get one?*

## 3. Verification (`agent/verify.py`)

Why this exists: the model can write a confident quote that is not in the diary. The check
is plain string matching, which is why it can be trusted.

- Break it on purpose (see how the mutation check in the README was done) and watch tests fail.
- *Why must the cited date have been retrieved in this run, not merely exist in the diary?*
- *What can this check not catch?* (A real quote used to support a claim it does not support.)

## 4. Evaluation (`evals/run_evals.py`)

Without a measurement you have an opinion. Run the evaluation with a real model and record
precision, recall, abstention, steps and tokens.

- *Which metric would you watch first in production, and why?*
- *Why are the results on this diary an optimistic estimate?*

## Exercises (the part that makes it yours)

1. **Embeddings (done 2026-12-07; now explain it).** `agent/embeddings.py`, the two new
   indexes in `agent/retrieval.py` and `evals/retrieval_queries.json`; results in the README.
   Make sure you can say why the hybrid lost to embeddings alone, why RRF uses ranks and not
   scores, and why the search tool's description changes with the retriever. Run 4 in the README
   is the agent with embeddings. Open part: add a similarity threshold to `EmbeddingIndex`
   and measure whether tokens fall without losing recall on the retrieval queries.
2. **Harder data.** Add entries with typos, a negated statement ("no swelling today") and two
   similar events. Add questions that need them. Watch what breaks.
3. **A new tool.** Add `compare_periods(start1, end1, start2, end2)` computed by code.
4. **Cost and latency.** Cache repeated searches in a run; measure tokens before and after.
5. **Verification gap.** Write a test showing a claim that passes verification but is unsupported,
   then describe in the README how you would catch it.
6. **Deploy.** Wrap `run_agent` in a small HTTP endpoint and deploy it (you already know Cloud Run).

## Interview checklist

You should be able to answer, without notes:

- What is the difference between a prompt, a tool call and an agent loop?
- Why is the retrieval step needed here, and why BM25 first?
- What does verification guarantee, and what does it not?
- What did your evaluation measure, and what are its limits?
- What would you change before this touched real patient data?
