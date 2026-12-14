// Entries found by keyword over the whole diary, by code, whatever was asked.
// Shown verbatim and first, so a summary can never soften or omit them.
export default function AttentionPanel({
  entries,
  onOpen,
}: {
  entries: { date: string; text: string }[];
  onOpen: (date: string) => void;
}) {
  if (entries.length === 0) return null;
  return (
    <section className="attention" aria-labelledby="attention-h">
      <p className="eyebrow" id="attention-h">
        Needs attention
      </p>
      {entries.map((e) => (
        <button key={e.date} type="button" className="attention-item" onClick={() => onOpen(e.date)}>
          <span className="quote-date">{e.date}</span> {e.text}
        </button>
      ))}
    </section>
  );
}
