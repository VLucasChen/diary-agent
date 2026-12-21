// The shapes POST /api/ask and the review endpoint return (see server/app.py).

export interface JudgeVerdict {
  verdict: "supported" | "not_supported" | "error";
  reason: string;
  // Only for claims that say "first" or "only": do other entries contradict that?
  history?: { verdict: "consistent" | "contradicted" | "error"; reason: string };
}

export interface Citation {
  date: string;
  quote: string;
}

// One to three citations; code kept the claim only if every one checked out.
export interface Claim {
  statement: string;
  citations: Citation[];
  // Code noticed a relation word ("before", "later", "again") with a single citation.
  code_check?: { kind: string; reason: string };
  judge?: JudgeVerdict;
  flagged: boolean;
}

// Returned as the model submitted it, in either the old or the new form.
export interface DroppedClaim {
  statement?: string;
  citations?: Partial<Citation>[];
  date?: string;
  quote?: string;
  reason: string;
}

export interface PainTrend {
  start_date: string;
  end_date: string;
  entries: number;
  first_pain: number;
  last_pain: number;
  mean_pain: number;
  min_pain: number;
  max_pain: number;
  first_mobility: number;
  last_mobility: number;
  mean_mobility: number;
}

// compare_periods returns a full pain_trend result for each period.
export type Period = PainTrend;

export interface Comparison {
  first_period: Period;
  second_period: Period;
  pain_diff: number;
  mobility_diff: number;
}

export interface TraceCall {
  tool: string;
  args: Record<string, unknown>;
  outcome: string;
  ms?: number;
}

export interface TraceStep {
  step: number;
  model_ms: number;
  input_tokens: number;
  cache_read_tokens: number;
  output_tokens: number;
  calls: TraceCall[];
  stopped_without_submit?: string;
  hit_step_limit?: boolean;
}

export type Retriever = "bm25" | "embed" | "hybrid";

// Set when the server keeps the conversation; null in the demo.
export interface SessionInfo {
  id: string;
  turn: number;
  recap_turns: number;
  recap_full: number;
  context_chars: number;
}

export interface Answer {
  id: string;
  question: string;
  model: string | null;
  retriever: Retriever;
  session: SessionInfo | null;
  // Earlier reviewers' decisions on similar questions, given to the model as hints, not evidence.
  memory: string[];
  claims: Claim[];
  dropped: DroppedClaim[];
  metrics: PainTrend[];
  comparisons: Comparison[];
  attention: { date: string; text: string }[];
  note: string;
  finished: boolean;
  steps: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  judge_input_tokens: number;
  judge_output_tokens: number;
  trace: TraceStep[];
  cost_usd: { agent: number | null; judge: number | null };
}

export interface Entry {
  date: string;
  pain: number;
  mobility: number;
  text: string;
}

export type DecisionKind = "approve" | "reject";

export interface Decision {
  decision: DecisionKind;
  reason: string;
}

export interface Report {
  question: string;
  reviewed_by: string;
  reviewed_at: string;
  approved_claims: (Claim & { review_note: string })[];
  rejected_claims: (Claim & { review_note: string })[];
}

export interface ReviewResponse {
  released: boolean;
  report: Report | null;
  path: string | null;
}

// GET /api/metrics: the request log aggregated over a window (server/monitor.py).
export interface Metrics {
  window_hours: number;
  asks: number;
  errors: number;
  error_rate: number | null;
  claims_kept: number;
  claims_dropped: number;
  drop_rate: number | null;
  abstain_rate: number | null;
  unfinished: number;
  code_flagged: number;
  judge_flagged: number;
  follow_ups: number;
  tokens: number;
  cache_read_share: number | null;
  cost_usd: number;
  latency_p50_s: number | null;
  latency_p95_s: number | null;
  reviews: { released: number; not_released: number; approved: number; rejected: number };
  by_retriever: Record<string, { asks: number; mean_tokens: number; mean_steps: number }>;
  alerts: { metric: string; value: number; threshold: number; meaning: string }[];
  thresholds: Record<string, number>;
}

export interface Health {
  live: boolean;
  problem: string | null;
  patient_id: string;
  entries: number;
  retrievers: Record<Retriever, boolean>; // embedding and hybrid need GEMINI_API_KEY
  retriever_problem: string | null;
  default_retriever: Retriever;
  speech: boolean; // whisper.cpp and a model on the server
  speech_problem: string | null;
}

// POST /api/transcribe: what whisper heard, with its probability per word. Nothing is added
// until the speaker confirms it as a SpokenEntry.
export interface Transcript {
  text: string;
  model: string;
  words: { word: string; p: number }[];
  low_confidence: string[]; // words with p below threshold, pointed out, never removed
  threshold: number;
}

// A confirmed spoken entry, sent with a new question; the conversation's diary has it.
export interface SpokenEntry {
  date: string;
  pain: number;
  mobility: number;
  text: string;
}
