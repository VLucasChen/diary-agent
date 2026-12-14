import type { Entry } from "../types";

interface Props {
  entries: Entry[];
  cited: Map<string, number[]>; // date -> the claim numbers that cite it
  attention: Set<string>;
  ranges: { start: string; end: string }[]; // periods a computed statistic covered
  activeDate: string | null;
  onSelect: (date: string) => void;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

// The whole diary at a glance: one column per day, bar height = pain the patient logged,
// dot = mobility. Days an answer cites carry the claim's number, so the clinician can see
// which part of the recovery the answer actually rests on, and what it did not look at.
export default function DiaryTimeline({ entries, cited, attention, ranges, activeDate, onSelect }: Props) {
  const inRange = (d: string) => ranges.some((r) => d >= r.start && d <= r.end);
  return (
    <figure className="timeline" aria-label="Diary timeline: pain and mobility per day">
      <div className="tl-days">
        {entries.map((e, i) => {
          const nums = cited.get(e.date);
          const month = e.date.slice(5, 7);
          const newMonth = i === 0 || entries[i - 1].date.slice(5, 7) !== month;
          const cls = [
            "tl-day",
            nums ? "cited" : "",
            attention.has(e.date) ? "alert" : "",
            inRange(e.date) ? "range" : "",
            activeDate === e.date ? "active" : "",
          ].join(" ");
          return (
            <button
              key={e.date}
              type="button"
              className={cls}
              onClick={() => onSelect(e.date)}
              title={`${e.date} · pain ${e.pain} · mobility ${e.mobility}\n${e.text}`}
              aria-label={`${e.date}, pain ${e.pain}, mobility ${e.mobility}${nums ? `, cited by claim ${nums.join(", ")}` : ""}`}
            >
              <span className="tl-tag">{nums ? nums.join("·") : attention.has(e.date) ? "!" : ""}</span>
              <span className="tl-plot">
                <span className="tl-bar" style={{ height: `${e.pain * 10}%` }} />
                <span className="tl-dot" style={{ bottom: `${e.mobility * 10}%` }} />
              </span>
              <span className="tl-month">{newMonth ? `${MONTHS[Number(month) - 1]} ${Number(e.date.slice(8))}` : ""}</span>
            </button>
          );
        })}
      </div>
      <figcaption className="tl-legend">
        <span><i className="k bar" /> pain</span>
        <span><i className="k dot" /> mobility</span>
        {cited.size > 0 && <span><i className="k cited" /> cited</span>}
        {attention.size > 0 && <span><i className="k alert" /> needs attention</span>}
        {ranges.length > 0 && <span><i className="k range" /> computed period</span>}
      </figcaption>
    </figure>
  );
}
