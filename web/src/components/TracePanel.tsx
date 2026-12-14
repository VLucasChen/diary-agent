import type { Answer } from "../types";

const SEARCH = { bm25: "BM25 search", embed: "embedding search", hybrid: "hybrid search" } as const;
const usd = (n: number | null) => (n === null ? "n/a" : `$${n.toFixed(4)}`);
const fmt = (n: number) => n.toLocaleString("en-AU");

// What the agent did: one entry per model call, with its tool calls and token use.
export default function TracePanel({ answer }: { answer: Answer }) {
  const total = answer.input_tokens + answer.output_tokens;
  const judge = answer.judge_input_tokens + answer.judge_output_tokens;
  const cachePct = answer.input_tokens ? Math.round((100 * answer.cache_read_tokens) / answer.input_tokens) : 0;
  const cost = answer.cost_usd.agent === null ? null : answer.cost_usd.agent + (answer.cost_usd.judge ?? 0);
  const ms = answer.trace.reduce((s, t) => s + t.model_ms, 0);

  return (
    <section className="runlog" aria-label="Run log">
      <dl className="kpis">
        <div>
          <dt>Steps</dt>
          <dd>{answer.steps}</dd>
        </div>
        <div>
          <dt>Tool calls</dt>
          <dd>{answer.tool_calls}</dd>
        </div>
        <div>
          <dt>Tokens</dt>
          <dd>{fmt(total + judge)}</dd>
        </div>
        <div>
          <dt>Est. cost</dt>
          <dd>{usd(cost)}</dd>
        </div>
      </dl>
      <div className="cachebar" title="Share of input tokens read from the prompt cache">
        <span style={{ width: `${cachePct}%` }} />
      </div>
      <p className="muted small">
        {SEARCH[answer.retriever]} · {cachePct}% cached · {(ms / 1000).toFixed(1)} s
        {answer.model && ` · ${answer.model}`}
      </p>
      <ol className="steps">
        {answer.trace.map((s) => (
          <li key={s.step}>
            <div className="step-head">
              <b>Step {s.step}</b>
              <span className="muted small mono">
                {fmt(s.model_ms)} ms · {fmt(s.input_tokens)} in · {fmt(s.output_tokens)} out
              </span>
            </div>
            {s.calls.map((c, i) => (
              <div className="call" key={i}>
                <code>
                  <span className="fn">{c.tool}</span>(
                  {Object.entries(c.args)
                    .filter(([k]) => k !== "note")
                    .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
                    .join(", ")}
                  )
                </code>
                <div className="outcome">→ {c.outcome}</div>
              </div>
            ))}
            {s.stopped_without_submit !== undefined && <p className="error-line small">Stopped without submitting.</p>}
            {s.hit_step_limit && <p className="error-line small">Hit the step limit.</p>}
          </li>
        ))}
      </ol>
    </section>
  );
}
