import { useEffect, useMemo, useState } from "react";
import type { Api } from "./api";
import type { Answer, Decision, DecisionKind, Entry, Health, Retriever, ReviewResponse, SpokenEntry } from "./types";
import AskForm from "./components/AskForm";
import AttentionPanel from "./components/AttentionPanel";
import ClaimCard from "./components/ClaimCard";
import DiaryTimeline from "./components/DiaryTimeline";
import DroppedList from "./components/DroppedList";
import EntryPanel from "./components/EntryPanel";
import NumbersPanel from "./components/NumbersPanel";
import SignOff from "./components/SignOff";
import TracePanel from "./components/TracePanel";
import OpsPanel from "./components/OpsPanel";
import SpeechEntry from "./components/SpeechEntry";

const fmtDay = (d: string) =>
  new Date(`${d}T00:00:00`).toLocaleDateString("en-AU", { day: "numeric", month: "short", year: "numeric" });

// App owns the state that more than one component needs: the answer, the reviewer's
// decision per claim, the sign-off result and which diary day is in focus. Components get
// data and callbacks as props and keep only their own UI state (an input's text).
export default function App({ api }: { api: Api }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [earlier, setEarlier] = useState<Answer[]>([]); // earlier turns of the open conversation
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [decisions, setDecisions] = useState<(Decision | null)[]>([]);
  const [signedOff, setSignedOff] = useState<ReviewResponse | null>(null);
  const [focus, setFocus] = useState<{ date: string; quote?: string } | null>(null);
  const [tab, setTab] = useState<"evidence" | "run">("evidence");
  const [glance, setGlance] = useState<string | null>(null);
  const [ops, setOps] = useState(false);
  // A confirmed spoken entry belongs to the next conversation; the diary file never has it.
  const [spoken, setSpoken] = useState<SpokenEntry | null>(null);
  const shownEntries = useMemo<Entry[]>(
    () => (spoken ? [...entries, spoken].sort((a, b) => a.date.localeCompare(b.date)) : entries),
    [entries, spoken],
  );
  const glanceEntry = shownEntries.find((e) => e.date === glance);
  const focusEntry = shownEntries.find((e) => e.date === focus?.date);

  useEffect(() => {
    api.health().then(setHealth, (e: Error) => setError(e.message));
    api.entries().then(setEntries, (e: Error) => setError(e.message));
  }, [api]);

  // Derived, not stored: which claim numbers cite each day.
  const cited = useMemo(() => {
    const m = new Map<string, number[]>();
    answer?.claims.forEach((c, i) => {
      // A claim citing a day twice still marks it once.
      for (const date of new Set(c.citations.map((x) => x.date))) m.set(date, [...(m.get(date) ?? []), i + 1]);
    });
    return m;
  }, [answer]);
  const ranges = useMemo(
    () => [
      ...(answer?.metrics ?? []).map((m) => ({ start: m.start_date, end: m.end_date })),
      ...(answer?.comparisons ?? []).flatMap((c) => [
        { start: c.first_period.start_date, end: c.first_period.end_date },
        { start: c.second_period.start_date, end: c.second_period.end_date },
      ]),
    ],
    [answer],
  );

  const sessionId = answer?.session?.id;

  function newConversation() {
    setAnswer(null);
    setEarlier([]);
    setSignedOff(null);
    setFocus(null);
    setError(null);
    setSpoken(null);
  }

  async function ask(question: string, judge: boolean, retriever?: Retriever) {
    setLoading(true);
    setError(null);
    setSignedOff(null);
    setFocus(null);
    const previous = answer;
    setAnswer(null);
    try {
      const a = await api.ask(question, judge, retriever, sessionId, sessionId ? undefined : (spoken ?? undefined));
      // A follow-up keeps the earlier turns above it; a fresh question starts over.
      setEarlier(a.session && previous?.session?.id === a.session.id ? [...earlier, previous] : []);
      setAnswer(a);
      setDecisions(a.claims.map(() => null));
      const first = a.claims[0]?.citations[0];
      if (first) setFocus({ date: first.date, quote: first.quote });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  function decide(index: number, decision: DecisionKind, reason = "") {
    setDecisions((prev) => prev.map((d, i) => (i === index ? { decision, reason } : d)));
  }

  async function release(reviewer: string, doRelease: boolean) {
    if (!answer) return;
    setError(null);
    if (!doRelease) {
      // Declining saves nothing, so there is nothing to tell the server.
      setSignedOff({ released: false, report: null, path: null });
      return;
    }
    try {
      setSignedOff(await api.review(answer.id, reviewer, decisions as Decision[], true));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const first = shownEntries[0]?.date;
  const last = shownEntries[shownEntries.length - 1]?.date;
  const locked = signedOff?.released === true;

  return (
    <div className="page">
      <header className="masthead">
        <div className="brand">
          <span className="mark" aria-hidden>
            ❦
          </span>
          <h1>
            diary<span>·</span>agent
          </h1>
        </div>
        <p className="meta">
          {health ? health.patient_id : "…"} · {shownEntries.length} entries
          {first && last && ` · ${fmtDay(first)} – ${fmtDay(last)}`}
        </p>
        {api.metrics && (
          <button type="button" className="chip" onClick={() => setOps((o) => !o)} aria-pressed={ops}>
            Ops
          </button>
        )}
        <span className={`mode ${api.mode}`}>
          <i />
          {api.mode === "demo" ? "Demo data" : health?.live ? "Live model" : "No model key"}
        </span>
      </header>

      {ops && api.metrics && <OpsPanel api={api} onClose={() => setOps(false)} />}
      <div className="hero-grid">
      <section className="hero">
        <p className="eyebrow">Clinician review</p>
        <h2 className="display">
          What did the patient <em>actually</em> write?
        </h2>
        <p className="lede">Every claim quotes the diary, checked by code. Nothing is saved until you sign off and release.</p>
        <AskForm
          suggestions={api.suggestions}
          loading={loading}
          retrievers={health?.retrievers}
          defaultRetriever={health?.default_retriever}
          retrieverProblem={health?.retriever_problem}
          followUp={!!sessionId}
          onAsk={ask}
          onNewConversation={newConversation}
        />
        {api.transcribe && health && (
          <SpeechEntry
            transcribe={api.transcribe}
            available={health.speech}
            problem={health.speech_problem}
            takenDates={entries.map((e) => e.date)}
            confirmed={spoken}
            disabled={loading || !!sessionId}
            onConfirm={setSpoken}
            onClear={() => setSpoken(null)}
          />
        )}
        {api.mode === "demo" && (
          <p className="fineprint" role="note" title={api.sourceNote}>
            Demo · scripted answers · nothing is saved
          </p>
        )}
        {api.mode === "live" && health && !health.live && (
          <p className="fineprint warn" role="note">
            The server has no model key: {health.problem}
          </p>
        )}
      </section>
      {!answer && entries.length > 0 && (
        <aside className="preview-card" aria-label="The diary at a glance">
          <p className="eyebrow">The diary at a glance</p>
          <DiaryTimeline
            entries={shownEntries}
            cited={new Map()}
            attention={new Set()}
            ranges={[]}
            activeDate={glance}
            onSelect={setGlance}
          />
          {glanceEntry ? (
            <p className="glance">
              <span className="quote-date">{glanceEntry.date}</span> {glanceEntry.text}
            </p>
          ) : (
            <p className="muted small">Pick a day to read it.</p>
          )}
        </aside>
      )}
      </div>

      {error && (
        <p className="error-line" role="alert">
          {error}
        </p>
      )}
      {loading && (
        <p className="working">
          <span className="pulse" /> The agent is searching the diary…
        </p>
      )}

      {answer && (
        <div className="workspace">
          <main className="doc">
            {earlier.length > 0 && (
              <details className="earlier" open={false}>
                <summary>
                  Earlier in this conversation · {earlier.length} turn{earlier.length > 1 ? "s" : ""}
                  {answer.session && ` · the model saw ${answer.session.recap_full} of ${answer.session.recap_turns} in full`}
                </summary>
                <ol>
                  {earlier.map((e) => (
                    <li key={e.id}>
                      <p className="earlier-q">{e.question}</p>
                      <ul>
                        {e.claims.map((c, i) => (
                          <li key={i}>
                            {c.statement} <span className="muted small">[{c.citations.map((x) => x.date).join(", ")}]</span>
                          </li>
                        ))}
                        {e.claims.length === 0 && <li className="muted">Not in the diary.</li>}
                      </ul>
                    </li>
                  ))}
                </ol>
              </details>
            )}
            <p className="eyebrow">{answer.session && answer.session.turn > 1 ? `Follow-up · turn ${answer.session.turn}` : "Question"}</p>
            <h2 className="question">{answer.question}</h2>

            {answer.memory.length > 0 && (
              <section className="memory" aria-labelledby="memory-h">
                <p className="eyebrow" id="memory-h">
                  From earlier sessions · reviewer decisions, not evidence
                </p>
                <ul>
                  {answer.memory.map((m, i) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              </section>
            )}
            <AttentionPanel
              entries={answer.attention}
              onOpen={(date) => {
                setFocus({ date });
                setTab("evidence");
              }}
            />

            <div className="doc-head">
              <p className="eyebrow">Answer</p>
              <p className="tally">
                {answer.claims.length} verified · {answer.claims.filter((c) => c.flagged).length} flagged ·{" "}
                {answer.dropped.length} dropped by code
              </p>
            </div>

            {!answer.finished && <p className="error-line">The model did not submit an answer.</p>}
            {answer.finished && answer.claims.length === 0 && (
              <div className="abstain">
                <p className="abstain-title">Not in the diary.</p>
              </div>
            )}

            <ol className="claims">
              {answer.claims.map((c, i) => (
                <ClaimCard
                  key={`${answer.id}-${i}`}
                  claim={c}
                  index={i}
                  decision={decisions[i] ?? null}
                  locked={locked}
                  active={c.citations.some((x) => x.date === focus?.date && x.quote === focus?.quote)}
                  onDecide={decide}
                  onHover={(date, quote) => setFocus({ date, quote })}
                  onOpen={(date, quote) => {
                    setFocus({ date, quote });
                    setTab("evidence");
                  }}
                />
              ))}
            </ol>

            {answer.note && (
              <aside className="note">
                <p className="eyebrow">Agent's note · unverified</p>
                <p>{answer.note}</p>
              </aside>
            )}

            <NumbersPanel metrics={answer.metrics} comparisons={answer.comparisons} />
            <DroppedList dropped={answer.dropped} />

            {answer.claims.length > 0 && (
              <SignOff decisions={decisions} result={signedOff} saves={api.mode === "live"} onSubmit={release} />
            )}
          </main>

          <aside className="rail">
            <div className="tabs" role="tablist">
              <button role="tab" aria-selected={tab === "evidence"} onClick={() => setTab("evidence")}>
                Evidence
              </button>
              <button role="tab" aria-selected={tab === "run"} onClick={() => setTab("run")}>
                Run log <span className="tab-num">{answer.steps}</span>
              </button>
            </div>
            {tab === "evidence" ? (
              <div role="tabpanel" aria-label="Evidence">
                <DiaryTimeline
                  entries={shownEntries}
                  cited={cited}
                  attention={new Set(answer.attention.map((a) => a.date))}
                  ranges={ranges}
                  activeDate={focus?.date ?? null}
                  onSelect={(date) => {
                    // Highlight the quote the first citing claim took from this day, if any.
                    const n = cited.get(date)?.[0];
                    const quote = n ? answer.claims[n - 1].citations.find((x) => x.date === date)?.quote : undefined;
                    setFocus({ date, quote });
                  }}
                />
                {focusEntry ? (
                  <EntryPanel entry={focusEntry} quote={focus?.quote} claimNumbers={cited.get(focusEntry.date)} />
                ) : (
                  <p className="muted small pad">Pick a day.</p>
                )}
              </div>
            ) : (
              <div role="tabpanel" aria-label="Run log">
                <TracePanel answer={answer} />
              </div>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
