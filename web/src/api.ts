// Two implementations of one interface: the live FastAPI server, or recorded answers
// bundled into the page (the demo, which needs no server and no API key). Components
// only see Api, so they do not know which one they are talking to.

import type { Answer, Decision, Entry, Health, Metrics, Report, Retriever, ReviewResponse, SpokenEntry, Transcript } from "./types";

export interface Api {
  mode: "live" | "demo";
  health(): Promise<Health>;
  // retriever undefined: the server picks its default. sessionId: continue that conversation.
  // spokenEntry: start a conversation whose diary also has this confirmed spoken entry.
  ask(question: string, judge: boolean, retriever?: Retriever, sessionId?: string, spokenEntry?: SpokenEntry): Promise<Answer>;
  entries(): Promise<Entry[]>;
  // Live only: whisper.cpp on the server. The speaker confirms the result before it is used.
  transcribe?(file: Blob, filename: string): Promise<Transcript>;
  review(answerId: string, reviewer: string, decisions: Decision[], release: boolean): Promise<ReviewResponse>;
  // Live only: the request log aggregated over the last windowHours.
  metrics?(windowHours: number): Promise<Metrics>;
  // Demo only: the questions it has answers for, and where those answers came from.
  suggestions?: string[];
  sourceNote?: string;
}

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Cannot reach the API server. Is uvicorn running on port 8000?");
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* not JSON; keep the status line */
    }
    throw new ApiError(detail);
  }
  return (await res.json()) as T;
}

const post = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const liveApi: Api = {
  mode: "live",
  health: () => call<Health>("/api/health"),
  ask: (question, judge, retriever, sessionId, spokenEntry) =>
    call<Answer>("/api/ask", post({ question, judge, retriever, session_id: sessionId, spoken_entry: spokenEntry })),
  entries: () => call<Entry[]>("/api/entries"),
  transcribe: (file, filename) => {
    const form = new FormData();
    form.append("file", file, filename);
    return call<Transcript>("/api/transcribe", { method: "POST", body: form });
  },
  review: (answerId, reviewer, decisions, release) =>
    call<ReviewResponse>(`/api/answers/${encodeURIComponent(answerId)}/review`, post({ reviewer, decisions, release })),
  metrics: (windowHours) => call<Metrics>(`/api/metrics?window_hours=${windowHours}`),
};

interface DemoData {
  source: { kind: string; model: string; date: string; description: string };
  answers: Answer[];
}

export function makeDemoApi(data: DemoData, diary: { patient_id: string; entries: Entry[] }): Api {
  const byQuestion = new Map(data.answers.map((a) => [a.question.trim().toLowerCase(), a]));
  const reviewed = new Set<string>();
  return {
    mode: "demo",
    suggestions: data.answers.map((a) => a.question),
    sourceNote: data.source.description,
    // The recorded run used BM25, so that is the only search the demo can show.
    health: async () => ({
      live: false,
      problem: null,
      patient_id: diary.patient_id,
      entries: diary.entries.length,
      retrievers: { bm25: true, embed: false, hybrid: false },
      retriever_problem: "The demo was recorded with BM25 search. Run the server with GEMINI_API_KEY for the others.",
      default_retriever: "bm25",
      speech: false,
      speech_problem: "Spoken entries need the server (whisper.cpp runs there).",
    }),
    ask: async (question, judge) => {
      const found = byQuestion.get(question.trim().toLowerCase());
      if (!found) throw new ApiError("The demo only has answers for the suggested questions. Run the server for any question.");
      // Return a copy so the page cannot change the bundled data. The demo answers were
      // recorded with the judge on; with it off, hide its verdicts as the server would.
      const copy: Answer = { ...structuredClone(found), session: null, memory: [] }; // the demo has no follow-ups or memory
      if (!judge) {
        copy.claims = copy.claims.map(({ judge: _omit, ...c }) => ({ ...c, flagged: false }));
        copy.judge_input_tokens = 0;
        copy.judge_output_tokens = 0;
        copy.cost_usd = { ...copy.cost_usd, judge: 0 };
      }
      return copy;
    },
    entries: async () => diary.entries,
    review: async (answerId, reviewer, decisions, release) => {
      if (!release) return { released: false, report: null, path: null };
      if (reviewed.has(answerId)) throw new ApiError("this answer has already been signed off");
      const answer = data.answers.find((a) => a.id === answerId);
      if (!answer) throw new ApiError("unknown answer id");
      reviewed.add(answerId);
      const withNotes = answer.claims.map((c, i) => ({ ...c, review_note: decisions[i].reason }));
      const report: Report = {
        question: answer.question,
        reviewed_by: reviewer.trim(),
        reviewed_at: new Date().toISOString(),
        approved_claims: withNotes.filter((_, i) => decisions[i].decision === "approve"),
        rejected_claims: withNotes.filter((_, i) => decisions[i].decision === "reject"),
      };
      return { released: true, report, path: null }; // the demo saves nothing
    },
  };
}
