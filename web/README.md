# diary-agent web client

A review page for clinicians: ask a question about the diary, check each claim against
the entry it quotes, and sign the answer off. React + TypeScript + Vite, talking to a small
FastAPI layer (`server/app.py`) that calls the same `run_agent` and `review` as the command
line. The agent itself stays standard-library Python; only the web layer has dependencies.

## What the page shows

- **Needs attention** first: entries found by keyword over the whole diary, by code, shown
  verbatim, whatever was asked.
- **Numbered claims**, each with its quote and date. `✓ Quote` means code found the quote
  verbatim in an entry the agent retrieved; `⚑ Check` means the judge thinks the quote may
  not support the claim, with its reason. Flagged claims are marked, not removed.
- **The diary timeline**: one column per day (bar = pain, dot = mobility). Cited days carry
  the claim's number, so it is visible which part of the recovery an answer rests on and
  which it never looked at. Selecting a day or a claim opens the entry with the quote
  highlighted.
- **Computed by code**: `pain_trend` and `compare_periods` results, as returned.
- **Search method**: BM25, embedding or hybrid. Embedding and hybrid embed each query the
  model writes with Gemini, so they need `GEMINI_API_KEY` on the server and are greyed out
  without it. With the key the default is embedding search, the best of the three in the
  retrieval evaluation (recall@5 on paraphrased queries: BM25 0.00, embedding 1.00, hybrid
  0.92); `DIARY_AGENT_RETRIEVER` overrides it. The demo offers BM25 only, as recorded.
- **Run log**: the search method, steps, tool calls with arguments and outcomes, tokens, cache share and an
  estimated cost.
- **Sign-off**: approve or reject every claim, name the reviewer, release. The server releases
  only approved claims as the answer, keeps rejected ones apart with the reviewer's reason, records the reviewer
  and time, and signs each answer off once.

## Run it

```bash
# demo: recorded answers bundled into the page, no server, no key
cd web && npm install && npm run dev:demo           # http://localhost:5173

# live: the API server plus the dev server. Set keys in your own shell, never in a file
# you commit: ANTHROPIC_API_KEY or GEMINI_API_KEY for the model, GEMINI_API_KEY as well
# for embedding and hybrid search (the answering model can still be Claude).
read -s "GEMINI_API_KEY?Gemini key: " && export GEMINI_API_KEY
pip install -r server/requirements.txt
uvicorn server.app:app --port 8000                  # from the repository root
cd web && npm run dev                               # proxies /api to port 8000
```

| Endpoint | |
|---|---|
| `GET /api/health` | Whether a model key is set, which search methods can run, the default one |
| `GET /api/entries`, `GET /api/entries/{date}` | The diary |
| `POST /api/ask` | `{question, judge, retriever?}` → claims, dropped claims, attention entries, numbers, trace, cost |
| `POST /api/answers/{id}/review` | `{reviewer, decisions, release}` → the signed-off report, saved under `reports/` |

The server keeps each answer in memory until it is reviewed, so the reviewer signs off the
claims the server produced, not what a browser sends back. A restart forgets unreviewed
answers.

## Demo data

`web/src/demo/answers.json` is written by `python -m server.make_demo`, which runs the real
agent loop, verifier and judge code and saves exactly what `POST /api/ask` returns. By
default the model's side is scripted: tool calls and per-step token counts and timings are
copied from the recorded evaluation run with the judge (claude-sonnet-5-5, 2026-12-11);
that run saved only some wording, so the agent's two notes, the flagged q3 statement with
its judge reason, and the first q7 statement are real; the other claims and judge reasons
were written for the demo. The page says it is a demo. CI regenerates the scripted file and
fails if it differs, so the demo cannot drift from the API. `python -m server.make_demo
--live` records a real run instead (a few cents); commit that only together with turning
the CI check off, since a live run cannot be regenerated.

## Tests

```bash
python -m unittest tests.test_server   # API: 22 tests (skipped if FastAPI is not installed)
cd web && npm test                     # components and page flow: Vitest + Testing Library
npm run test:e2e                       # Playwright on the demo build, in Chromium
```

## Limits

- No authentication: the reviewer is a typed name, as in the command-line review.
- One question at a time, answers kept in memory, one synthetic patient.
- The demo answers only its three suggested questions, with BM25.
- Each method was run once on 9 questions; the defaults follow that one evaluation, on
  clean synthetic data. On real notes with drug names or doses, exact matching may matter
  more and the hybrid could do better; that has not been measured.
- On Gemini's free tier, Google may use requests to improve its products. Only the
  synthetic diary is ever sent; do not point this at real patient data.
