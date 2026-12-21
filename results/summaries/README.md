# Evaluation run summaries

Written by `python3 -m evals.summarise_runs` from the full result files, which are not committed.
Each file holds the run's summary block, a compact row per question and the SHA-256 of its source.

| Label | Note | Model | Retriever | Questions | Precision | Recall | Flags | Tokens | Cost |
|---|---|---|---|---|---|---|---|---|---|
| `v1-run3-bm25` | First diary, run 3 (2026-12-07): BM25, tracing on, no judge | claude-sonnet-5-5 |  | 9 | 1.0 | 1.0 |  | 44,720 |  |
| `v1-run4-embed` | First diary, run 4 (2026-12-07): embedding search | claude-sonnet-5-5 | embed | 9 | 1.0 | 1.0 |  | 44,644 |  |
| `v1-run5-hybrid` | First diary, run 5 (2026-12-08): hybrid search | claude-sonnet-5-5 | hybrid | 9 | 1.0 | 1.0 |  | 48,147 |  |
| `v1-judge-cases-24` | Judge on 24 labelled claims, before the scores fix (2026-12-11) | claude-sonnet-5-5 |  | 24 |  |  |  |  |  |
| `v1-judge-cases-28` | Judge on 28 labelled claims, after the scores fix (2026-12-11) | claude-sonnet-5-5 |  | 28 |  |  |  |  |  |
| `v1-judge-in-agent-first` | First diary with --judge, first run: 2 false alarms (2026-12-11) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 | 2 | 52,096 | 0.0532 |
| `v1-judge-in-agent-second` | First diary with --judge, second run: 1 flag (2026-12-11) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 | 1 | 52,023 | 0.0506 |
| `v1-cache-on` | Prompt caching comparison, cache on (2026-12-11) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 |  | 61,297 | 0.0759 |
| `v1-cache-off` | Prompt caching comparison, DIARY_AGENT_CACHE=0 (2026-12-11) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 |  | 50,295 | 0.1356 |
| `v2-retrieval` | Harder diary, retrieval only (2026-12-14) |  |  |  |  |  |  |  |  |
| `v2-single-citation-embed` | Harder diary, single-citation claims, embedding (2026-12-14) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 2 | 75,723 | 0.1143 |
| `v2-single-citation-hybrid` | Harder diary, single-citation claims, hybrid (2026-12-14) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 2 | 65,815 | 0.1073 |
| `v2-multi-citation-bm25-first` | Harder diary, first multi-citation run, BM25 (2026-12-14 22:27) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 77,196 | 0.1021 |
| `v2-multi-citation-bm25-single` | Harder diary, multi-citation, one run per retriever: BM25 (2026-12-14 22:39) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 2 | 78,162 | 0.0915 |
| `v2-multi-citation-embed-single` | Harder diary, multi-citation, one run per retriever: embedding | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 77,896 | 0.1078 |
| `v2-multi-citation-hybrid-single` | Harder diary, multi-citation, one run per retriever: hybrid | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 1 | 77,746 | 0.1126 |
| `v2-multi-citation-bm25-run1` | Harder diary, multi-citation, three runs per retriever: bm25 run 1 (2026-12-14) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 2 | 83,143 | 0.1081 |
| `v2-multi-citation-bm25-run2` | Harder diary, multi-citation, three runs per retriever: bm25 run 2 (2026-12-14) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 79,842 | 0.0864 |
| `v2-multi-citation-bm25-run3` | Harder diary, multi-citation, three runs per retriever: bm25 run 3 (2026-12-14) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 1 | 80,982 | 0.0826 |
| `v2-multi-citation-embed-run1` | Harder diary, multi-citation, three runs per retriever: embed run 1 (2026-12-14) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 81,659 | 0.1106 |
| `v2-multi-citation-embed-run2` | Harder diary, multi-citation, three runs per retriever: embed run 2 (2026-12-14) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 81,774 | 0.08 |
| `v2-multi-citation-embed-run3` | Harder diary, multi-citation, three runs per retriever: embed run 3 (2026-12-14) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 79,022 | 0.087 |
| `v2-multi-citation-hybrid-run1` | Harder diary, multi-citation, three runs per retriever: hybrid run 1 (2026-12-14) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 0 | 80,110 | 0.113 |
| `v2-multi-citation-hybrid-run2` | Harder diary, multi-citation, three runs per retriever: hybrid run 2 (2026-12-14) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 0 | 80,949 | 0.0902 |
| `v2-multi-citation-hybrid-run3` | Harder diary, multi-citation, three runs per retriever: hybrid run 3 (2026-12-14) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 1 | 77,706 | 0.0872 |
| `v1-multi-citation-bm25-run1` | First diary, multi-citation claims, judge on, BM25 run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 | 0 | 58,975 | 0.0736 |
| `v1-multi-citation-bm25-run2` | First diary, multi-citation claims, judge on, BM25 run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 | 1 | 55,854 | 0.059 |
| `v1-multi-citation-bm25-run3` | First diary, multi-citation claims, judge on, BM25 run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 | 0 | 58,968 | 0.0543 |
| `v1-gemini-chat-run1` | First diary with the Gemini chat adapter as agent and judge (2026-12-15) | gemini-3.5-flash-lite | bm25 | 9 | 1.0 | 0.8 | 1 | 53,450 |  |
| `conversations-run1` | Three conversations of three turns, judge on, BM25, run 1 (2026-12-15), before dates from earlier turns were exempt | claude-sonnet-5-5 | bm25 |  | 0.9 | 0.875 | 1 | 53,810 | 0.0654 |
| `conversations-exempt-run1` | Three conversations of three turns, judge on, BM25, run 1 (2026-12-15), dates established by earlier turns exempt | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 | 2 | 53,920 | 0.0538 |
| `conversations-run2` | Three conversations of three turns, judge on, BM25, run 2 (2026-12-15), before dates from earlier turns were exempt | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 | 1 | 58,493 | 0.0649 |
| `conversations-exempt-run2` | Three conversations of three turns, judge on, BM25, run 2 (2026-12-15), dates established by earlier turns exempt | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 | 2 | 55,204 | 0.0604 |
| `conversations-run3` | Three conversations of three turns, judge on, BM25, run 3 (2026-12-15), before dates from earlier turns were exempt | claude-sonnet-5-5 | bm25 |  | 0.9 | 0.875 | 2 | 51,146 | 0.0543 |
| `conversations-exempt-run3` | Three conversations of three turns, judge on, BM25, run 3 (2026-12-15), dates established by earlier turns exempt | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 | 2 | 54,035 | 0.0545 |
| `long-conversation-budget350-run1` | Eight-turn conversation, recap budget 350 chars, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 43,515 | 0.0552 |
| `long-conversation-budget350-run2` | Eight-turn conversation, recap budget 350 chars, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 43,310 | 0.0466 |
| `long-conversation-budget350-run3` | Eight-turn conversation, recap budget 350 chars, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 45,898 | 0.045 |
| `long-conversation-budget600-run1` | Eight-turn conversation, recap budget 600 chars, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 41,485 | 0.0507 |
| `long-conversation-budget600-run2` | Eight-turn conversation, recap budget 600 chars, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 41,440 | 0.0503 |
| `long-conversation-budget600-run3` | Eight-turn conversation, recap budget 600 chars, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 41,609 | 0.0509 |
| `long-conversation-budget2500-run1` | Eight-turn conversation, recap budget 2500 chars, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 43,437 | 0.0525 |
| `long-conversation-budget2500-run2` | Eight-turn conversation, recap budget 2500 chars, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 43,934 | 0.0541 |
| `long-conversation-budget2500-run3` | Eight-turn conversation, recap budget 2500 chars, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 43,500 | 0.0529 |
| `long-conversation-budget350-notice-run1` | Eight-turn conversation, budget 350, recap announces omitted turns, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 41,487 | 0.0522 |
| `long-conversation-budget350-notice-run2` | Eight-turn conversation, budget 350, recap announces omitted turns, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 41,387 | 0.0442 |
| `long-conversation-budget350-notice-run3` | Eight-turn conversation, budget 350, recap announces omitted turns, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.875 |  | 44,228 | 0.0427 |
| `memory-eval` | Memory experiment: five runs per arm per case, BM25 (2026-12-15); rescored on the rejected wording |  |  |  |  |  |  |  |  |
| `memory-eval-wrong` | Memory experiment with WRONG rejections: does the model drop a true claim to please the note? (2026-12-15) |  |  |  |  |  |  |  |  |
| `longer-conversation-budget600-run1` | Fourteen-turn conversation, recap budget 600 chars, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.857 |  | 69,958 | 0.0905 |
| `longer-conversation-budget600-run2` | Fourteen-turn conversation, recap budget 600 chars, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.857 |  | 72,269 | 0.0821 |
| `longer-conversation-budget600-run3` | Fourteen-turn conversation, recap budget 600 chars, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 0.857 |  | 68,160 | 0.0782 |
| `longer-conversation-budget2500-run1` | Fourteen-turn conversation, recap budget 2500 chars, run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 86,358 | 0.1001 |
| `longer-conversation-budget2500-run2` | Fourteen-turn conversation, recap budget 2500 chars, run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 87,691 | 0.1 |
| `longer-conversation-budget2500-run3` | Fourteen-turn conversation, recap budget 2500 chars, run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 |  | 1.0 | 1.0 |  | 81,548 | 0.097 |
| `v2-code-checks-live-bm25-run1` | Harder diary with the code checks live (named-date drop, relation mark): bm25 run 1 (2026-12-15) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 1 | 82,286 | 0.1032 |
| `v2-code-checks-live-bm25-run2` | Harder diary with the code checks live (named-date drop, relation mark): bm25 run 2 (2026-12-15) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 81,919 | 0.0848 |
| `v2-code-checks-live-bm25-run3` | Harder diary with the code checks live (named-date drop, relation mark): bm25 run 3 (2026-12-15) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 85,704 | 0.0849 |
| `v2-code-checks-live-embed-run1` | Harder diary with the code checks live (named-date drop, relation mark): embed run 1 (2026-12-15) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 77,538 | 0.1066 |
| `v2-code-checks-live-embed-run2` | Harder diary with the code checks live (named-date drop, relation mark): embed run 2 (2026-12-15) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 1 | 80,102 | 0.0855 |
| `v2-code-checks-live-embed-run3` | Harder diary with the code checks live (named-date drop, relation mark): embed run 3 (2026-12-15) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 81,092 | 0.0826 |
| `v2-code-checks-live-hybrid-run1` | Harder diary with the code checks live (named-date drop, relation mark): hybrid run 1 (2026-12-15) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 0 | 83,719 | 0.1154 |
| `v2-code-checks-live-hybrid-run2` | Harder diary with the code checks live (named-date drop, relation mark): hybrid run 2 (2026-12-15) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 0 | 77,363 | 0.0896 |
| `v2-code-checks-live-hybrid-run3` | Harder diary with the code checks live (named-date drop, relation mark): hybrid run 3 (2026-12-15) | claude-sonnet-5-5 | hybrid | 14 | 1.0 | 1.0 | 0 | 83,705 | 0.0901 |
| `v1-retriever-bm25-run1` | First diary, retriever comparison with the current code, judge off: bm25 run 1 (2026-12-21) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 |  | 58,348 | 0.0709 |
| `v1-retriever-bm25-run2` | First diary, retriever comparison with the current code, judge off: bm25 run 2 (2026-12-21) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 |  | 64,887 | 0.0596 |
| `v1-retriever-bm25-run3` | First diary, retriever comparison with the current code, judge off: bm25 run 3 (2026-12-21) | claude-sonnet-5-5 | bm25 | 9 | 1.0 | 1.0 |  | 60,285 | 0.0569 |
| `v1-retriever-embed-run1` | First diary, retriever comparison with the current code, judge off: embed run 1 (2026-12-21) | claude-sonnet-5-5 | embed | 9 | 1.0 | 1.0 |  | 51,226 | 0.0763 |
| `v1-retriever-embed-run2` | First diary, retriever comparison with the current code, judge off: embed run 2 (2026-12-21) | claude-sonnet-5-5 | embed | 9 | 0.875 | 0.8 |  | 59,917 | 0.072 |
| `v1-retriever-embed-run3` | First diary, retriever comparison with the current code, judge off: embed run 3 (2026-12-21) | claude-sonnet-5-5 | embed | 9 | 1.0 | 1.0 |  | 58,198 | 0.0573 |
| `v1-retriever-hybrid-run1` | First diary, retriever comparison with the current code, judge off: hybrid run 1 (2026-12-21) | claude-sonnet-5-5 | hybrid | 9 | 1.0 | 1.0 |  | 62,619 | 0.083 |
| `v1-retriever-hybrid-run2` | First diary, retriever comparison with the current code, judge off: hybrid run 2 (2026-12-21) | claude-sonnet-5-5 | hybrid | 9 | 1.0 | 1.0 |  | 64,250 | 0.0727 |
| `v1-retriever-hybrid-run3` | First diary, retriever comparison with the current code, judge off: hybrid run 3 (2026-12-21) | claude-sonnet-5-5 | hybrid | 9 | 1.0 | 1.0 |  | 64,011 | 0.0619 |
| `v2-repair-bm25-run1` | Harder diary, judge on, BM25, with the repair turn for code-checked claims: run 1 (2026-12-21) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 100,811 | 0.1196 |
| `v2-repair-bm25-run2` | Harder diary, judge on, BM25, with the repair turn for code-checked claims: run 2 (2026-12-21) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 90,680 | 0.0921 |
| `v2-repair-bm25-run3` | Harder diary, judge on, BM25, with the repair turn for code-checked claims: run 3 (2026-12-21) | claude-sonnet-5-5 | bm25 | 14 | 1.0 | 1.0 | 0 | 88,809 | 0.0878 |
| `v1-judge-cases-28-gemini-run2` | Judge on 28 labelled claims with gemini-3.5-flash-lite as judge, run 2 (2026-12-22; run 1 died on a network timeout) | gemini-3.5-flash-lite |  | 28 |  |  |  |  |  |
| `v1-gemini-chat-run2` | First diary with the Gemini chat adapter as agent and judge, run 2 (2026-12-22) | gemini-3.5-flash-lite | bm25 | 9 | 1.0 | 1.0 | 2 | 53,425 |  |
| `v1-judge-cases-28-gemini-run3` | Judge on 28 labelled claims with gemini-3.5-flash-lite as judge, run 3 (2026-12-22; run 1 died on a network timeout) | gemini-3.5-flash-lite |  | 28 |  |  |  |  |  |
| `v1-gemini-chat-run3` | First diary with the Gemini chat adapter as agent and judge, run 3 (2026-12-22) | gemini-3.5-flash-lite | bm25 | 9 | 1.0 | 0.6 | 0 | 57,111 |  |
| `v2-embed-threshold-0.65-run1` | Harder diary, embedding search with similarity threshold 0.65, judge on: run 1 (2026-12-22) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 97,159 | 0.1112 |
| `v2-embed-threshold-0.65-run2` | Harder diary, embedding search with similarity threshold 0.65, judge on: run 2 (2026-12-22) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 104,790 | 0.106 |
| `v2-embed-threshold-0.65-run3` | Harder diary, embedding search with similarity threshold 0.65, judge on: run 3 (2026-12-22) | claude-sonnet-5-5 | embed | 14 | 1.0 | 1.0 | 0 | 101,722 | 0.0943 |
| `memory-eval-reworded` | Memory experiment with the question asked in other words (ask), five runs per arm, BM25 (2026-12-22) |  |  |  |  |  |  |  |  |
| `memory-recall-check` | Memory recall rule alone: rewordings and distractor questions, no model (2026-12-22, after the generic-word fix) |  |  |  |  |  |  |  |  |
| `threshold-sweep-v1` | Embedding similarity threshold sweep from the cache, first diary (2026-12-22) |  |  |  |  |  |  |  |  |
| `threshold-sweep-v2` | Embedding similarity threshold sweep from the cache, harder diary (2026-12-22) |  |  |  |  |  |  |  |  |
| `v1-judge-cases-28-run2` | Judge on 28 labelled claims, repeat run 2 (2026-12-21) | claude-sonnet-5-5 |  | 28 |  |  |  |  |  |
| `v1-judge-cases-28-run3` | Judge on 28 labelled claims, repeat run 3 (2026-12-21) | claude-sonnet-5-5 |  | 28 |  |  |  |  |  |
