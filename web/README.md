# diary-agent web client

A review page for clinicians: ask a question about the diary, check each claim against
the entry it quotes, and sign the answer off. React + TypeScript + Vite, talking to a small
FastAPI layer (`server/app.py`) that calls the same `run_agent` and `review` as the command
line. The agent itself stays standard-library Python; only the web layer has dependencies.

## What the page shows

- **Needs attention** first: entries found by keyword over the whole diary, by code, shown
  verbatim, whatever was asked.
- **Numbered claims**, each with one to three quotes and their dates. `✓ Quote` (or `✓ 2 quotes`)
  means code found every quote word for word (ignoring case and spacing) in an entry the agent
  retrieved; a claim with one bad quote is dropped whole, and so is one that names a diary date
  it does not cite. `⚑ Check (code)` means code saw a relation word ("before", "later", "again")
  on a single-citation claim whose entry does not contain it, so it probably leans on an uncited
  entry; this needs no model. `⚑ Check` means
  the judge thinks the quote may not support the claim, or, for a "first" or "only" claim,
  that another entry contradicts it, with its reason. Flagged claims are marked, not removed.
- **The diary timeline**: one column per day (bar = pain, dot = mobility). Cited days carry
  the claim's number, so it is visible which part of the recovery an answer rests on and
  which it never looked at. Selecting a day or a claim opens the entry with the quote
  highlighted.
- **Computed by code**: `pain_trend` and `compare_periods` results, as returned.
- **Search method**: BM25, embedding or hybrid. Embedding and hybrid embed each query the
  model writes with Gemini, so they need `GEMINI_API_KEY` on the server and are greyed out
  without it. With the key the default is embedding search, the best of the three in the
  retrieval evaluation (recall@5 on the 13 queries that share no word with the answer:
  BM25 0.00, embedding 1.00, hybrid 0.92); `DIARY_AGENT_RETRIEVER` overrides it. The demo offers BM25 only, as recorded.
- **Follow-ups**: after an answer the box asks for a follow-up; "that", "them", "afterwards" refer to the
  earlier answers, which fold above the current one with how many of them the model saw in full. "New
  conversation" starts over. Entries retrieved earlier in the conversation may be cited again.
- **From earlier sessions**: decisions reviewers made on similar questions before (rejections first), shown to
  you and given to the model as notes that are not evidence.
- **Spoken entry** (live mode, when the server has whisper.cpp): record in the browser (16 kHz WAV, written by
  the page, no ffmpeg) or upload a wav/flac/mp3/ogg, and the server transcribes it. The transcript comes back
  word by word with whisper's probability; words under 0.5 are marked, and the page says whisper is often sure of
  the wrong word too, because the evaluation in the main README found that it is. You correct the text, type the
  pain and mobility scores, pick a date the diary does not have, and confirm "this is what I said"; only then does
  the entry exist, and only for the conversation you start next, never in the diary file. The agent can then quote
  it like any entry, which is the point: a mis-heard word that you let through becomes a verified source.
- **Ops** (live mode): the request log aggregated over 1 h, 24 h or 7 d with alerts; see `/api/metrics` below.
- **Run log**: the search method, steps, tool calls with arguments and outcomes, tokens, cache share and an
  estimated cost.
- **Sign-off**: approve or reject every claim, name the reviewer, release. The server releases
  only approved claims as the answer, keeps rejected ones apart with the reviewer's reason, records the reviewer
  and time, and signs each answer off once.

## Run it

```bash
# demo: recorded answers bundled into the page; no server, no key
cd web && npm install && npm run dev:demo           # http://localhost:5173

# live: the API server plus the dev server. Set keys in your own shell, never in a file
# you commit: ANTHROPIC_API_KEY or GEMINI_API_KEY for the model, GEMINI_API_KEY as well
# for embedding and hybrid search (the answering model can still be Claude).
read -s "GEMINI_API_KEY?Gemini key: " && export GEMINI_API_KEY   # zsh; in bash: read -sp "Gemini key: " GEMINI_API_KEY
pip install -r server/requirements.txt
export DIARY_AGENT_WHISPER_MODEL=~/whisper-models/ggml-small.en.bin   # optional: spoken entries (brew install whisper.cpp)
uvicorn server.app:app --port 8000                  # from the repository root
cd web && npm run dev                               # proxies /api to port 8000
```

| Endpoint | |
|---|---|
| `GET /api/health` | Whether a model key is set, which search methods can run, the default one, and whether speech is set up (`speech`, `speech_problem`) |
| `GET /api/entries`, `GET /api/entries/{date}` | The diary |
| `POST /api/ask` | `{question, judge, retriever?, session_id?, spoken_entry?}` → claims, dropped claims, attention entries, numbers, trace, cost, and `repair` when a code check sent claims back to the model (`asked`, `fixed`, `steps`, `outcome`; null otherwise). `spoken_entry` `{date, pain, mobility, text}` starts a conversation whose diary also has that entry (422 with `session_id`, 409 if the date exists) |
| `POST /api/transcribe` | multipart `file` (wav/flac/mp3/ogg, 10 MB) → `{text, model, words: [{word, p}], low_confidence, threshold}`; adds nothing. 503 without whisper.cpp on the server |
| `GET /api/metrics?window_hours=24` | Asks, errors, drop and abstention rates, flags, latency p50/p95, cost, per-retriever means, alerts |
| `POST /api/answers/{id}/review` | `{reviewer, decisions, release}` → the signed-off report, saved under `reports/` |

The server keeps each answer in memory until it is reviewed, so the reviewer signs off the
claims the server produced, not what a browser sends back. A restart forgets unreviewed
answers.

## Demo data

`web/src/demo/answers.json` is a live recording: `python -m server.make_demo --live` on
2026-12-14 with `claude-sonnet-5-5`, BM25 search and the judge on, saving exactly what
`POST /api/ask` returned (about 4 cents for the three questions). Nothing in it was edited.
What it recorded: the physio question got four claims, all passed by the judge (the earlier
scripted demo had one flagged for saying "resumed" on one entry; this run worded that claim
"by early October" instead); the pain question got one claim citing both the first and the
last entry, which is what multi-citation claims are for; the medication question was
refused after five searches in four steps. The page labels the data as a demo.

`python -m server.make_demo` without `--live` writes a scripted version instead: no key,
the model's turns replayed from an earlier run, most claim wording written for the demo,
and the file says so. CI regenerates a scripted file and fails if it differs; a recorded
file it only checks for shape, since it cannot be regenerated.

## Tests

```bash
python -m unittest tests.test_server   # API: 37 tests (skipped if FastAPI is not installed)
cd web && npm test                     # components and page flow: Vitest + Testing Library
npm run test:e2e                       # Playwright, Chromium: the demo build, and the live page with /api played by the test (the speech path)
```

## Limits

- No authentication: the reviewer is a typed name, as in the command-line review.
- One question at a time per conversation; answers and open conversations kept in memory; one synthetic patient.
- Memory, the request log and traces are files under `reports/`; nothing is authenticated.
- The demo answers only its three suggested questions, with BM25.
- Every method has three runs on each synthetic diary (9 and 14 questions), all with one model. The harder
  one has drug names, doses and typos, and embedding search still did best; real notes have not been measured.
- On Gemini's free tier, Google may use requests to improve its products. Only the
  synthetic diary is ever sent; do not point this at real patient data.
