import { useEffect, useState } from "react";
import type { Api } from "../api";
import type { Metrics } from "../types";

const pct = (x: number | null) => (x === null ? "–" : `${Math.round(x * 100)}%`);
const num = (x: number | null, unit = "") => (x === null ? "–" : `${x.toLocaleString("en-AU")}${unit}`);

// What the server has seen: counts, rates and alerts from its request log.
export default function OpsPanel({ api, onClose }: { api: Api; onClose: () => void }) {
  const [hours, setHours] = useState(24);
  const [m, setM] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!api.metrics) return;
    let current = true;
    api.metrics(hours).then(
      (x) => current && setM(x),
      (e: Error) => current && setError(e.message),
    );
    return () => {
      current = false;
    };
  }, [api, hours]);

  return (
    <section className="ops" aria-labelledby="ops-h">
      <div className="panel-head">
        <div>
          <p className="eyebrow">Operations · from the request log</p>
          <h2 id="ops-h">Last {hours} hours</h2>
        </div>
        <div className="ops-controls">
          {[1, 24, 24 * 7].map((h) => (
            <button key={h} type="button" className={`chip ${h === hours ? "on" : ""}`} aria-pressed={h === hours} onClick={() => setHours(h)}>
              {h === 1 ? "1 h" : h === 24 ? "24 h" : "7 d"}
            </button>
          ))}
          <button type="button" className="link" onClick={onClose} aria-label="Close operations">
            ✕
          </button>
        </div>
      </div>
      {error && <p className="error-line">{error}</p>}
      {m && (
        <>
          {m.alerts.length > 0 ? (
            <ul className="alerts" aria-label="Alerts">
              {m.alerts.map((a) => (
                <li key={a.metric}>
                  <b>{a.metric}</b> {a.value} over {a.threshold}: {a.meaning}
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted small">No alerts{m.asks < m.thresholds.min_requests && ` (fewer than ${m.thresholds.min_requests} requests, so none can fire)`}.</p>
          )}
          <dl className="kpis ops-kpis">
            {[
              ["Asks", num(m.asks)],
              ["Errors", num(m.errors)],
              ["Drop rate", pct(m.drop_rate)],
              ["Abstained", pct(m.abstain_rate)],
              ["Code marks", num(m.code_flagged)],
              ["Judge flags", num(m.judge_flagged)],
              ["p50 / p95", m.latency_p50_s === null ? "–" : `${m.latency_p50_s}s / ${m.latency_p95_s}s`],
              ["Cost", `$${m.cost_usd.toFixed(3)}`],
            ].map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <p className="muted small">
            {num(m.tokens)} tokens · {pct(m.cache_read_share)} read from cache · {m.follow_ups} follow-up turns ·{" "}
            {m.reviews.released} released ({m.reviews.approved} approved, {m.reviews.rejected} rejected),{" "}
            {m.reviews.not_released} not released
          </p>
          {Object.keys(m.by_retriever).length > 0 && (
            <table className="ops-table">
              <thead>
                <tr>
                  <th>Search</th>
                  <th>Asks</th>
                  <th>Mean tokens</th>
                  <th>Mean steps</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(m.by_retriever).map(([r, v]) => (
                  <tr key={r}>
                    <td>{r}</td>
                    <td>{v.asks}</td>
                    <td>{v.mean_tokens.toLocaleString("en-AU")}</td>
                    <td>{v.mean_steps}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </section>
  );
}
