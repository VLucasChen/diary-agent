import type { Entry } from "../types";

// The original diary entry, with the quoted words highlighted, so the clinician can
// check the quote in context rather than trust it.
export default function EntryPanel({ entry, quote, claimNumbers }: { entry: Entry; quote?: string; claimNumbers?: number[] }) {
  const day = new Date(`${entry.date}T00:00:00`).toLocaleDateString("en-AU", {
    weekday: "long",
    day: "numeric",
    month: "long",
  });
  return (
    <article className="entry" aria-label={`Diary entry ${entry.date}`}>
      <header className="entry-head">
        <p className="eyebrow">Entry{claimNumbers ? ` · cited by ${claimNumbers.map((n) => `[${n}]`).join(" ")}` : ""}</p>
        <h3>{day}</h3>
      </header>
      <p className="entry-text">{highlight(entry.text, quote)}</p>
      <div className="gauges">
        <Gauge label="Pain" value={entry.pain} tone="pain" />
        <Gauge label="Mobility" value={entry.mobility} tone="mob" />
      </div>
    </article>
  );
}

function Gauge({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className="gauge">
      <span className="gauge-label">{label}</span>
      <span className="gauge-track">
        <span className={`gauge-fill ${tone}`} style={{ width: `${value * 10}%` }} />
      </span>
      <span className="gauge-val">{value}/10</span>
    </div>
  );
}

// Matches the way the verifier compares (case and runs of spaces ignored). Diary text
// uses single spaces, so offsets in the lower-cased text are offsets in the original.
export function highlight(text: string, quote?: string) {
  const needle = quote?.toLowerCase().replace(/\s+/g, " ").trim();
  if (!needle) return text;
  const at = text.toLowerCase().indexOf(needle);
  if (at < 0) return text;
  const end = at + needle.length;
  return (
    <>
      {text.slice(0, at)}
      <mark>{text.slice(at, end)}</mark>
      {text.slice(end)}
    </>
  );
}
