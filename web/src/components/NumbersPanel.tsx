import type { Comparison, PainTrend } from "../types";

const signed = (n: number) => (n > 0 ? `+${n}` : `${n}`);

// Numbers computed by the pain_trend and compare_periods tools, shown as returned.
export default function NumbersPanel({ metrics, comparisons }: { metrics: PainTrend[]; comparisons: Comparison[] }) {
  if (metrics.length === 0 && comparisons.length === 0) return null;
  return (
    <section className="numbers" aria-labelledby="numbers-h">
      <p className="eyebrow" id="numbers-h">
        Computed by code
      </p>
      {metrics.map((m, i) => (
        <div key={`m${i}`} className="figures">
          <Figure label="Pain" from={m.first_pain} to={m.last_pain} sub={`mean ${m.mean_pain} · range ${m.min_pain}–${m.max_pain}`} />
          <Figure label="Mobility" from={m.first_mobility} to={m.last_mobility} sub={`mean ${m.mean_mobility}`} />
          <p className="muted small span">
            {m.entries} entries, {m.start_date} to {m.end_date}
          </p>
        </div>
      ))}
      {comparisons.map((c, i) => (
        <div key={`c${i}`} className="figures">
          <Figure label="Mean pain" from={c.first_period.mean_pain} to={c.second_period.mean_pain} sub={`change ${signed(c.pain_diff)}`} />
          <Figure label="Mean mobility" from={c.first_period.mean_mobility} to={c.second_period.mean_mobility} sub={`change ${signed(c.mobility_diff)}`} />
          <p className="muted small span">
            {c.first_period.start_date}–{c.first_period.end_date} vs {c.second_period.start_date}–{c.second_period.end_date}
          </p>
        </div>
      ))}
    </section>
  );
}

// Neutral on purpose: the page reports what was logged and does not judge it.
function Figure({ label, from, to, sub }: { label: string; from: number; to: number; sub: string }) {
  return (
    <div className="figure">
      <span className="figure-label">{label}</span>
      <span className="figure-val">
        {from} <span className="arrow">→</span> {to}
      </span>
      <span className="muted small">{sub}</span>
    </div>
  );
}
