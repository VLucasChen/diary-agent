import { useRef, useState } from "react";
import type { SpokenEntry, Transcript } from "../types";
import { WavRecorder, canRecord } from "../wav";

interface Props {
  // The server's transcription; undefined when this build has no server (the demo).
  transcribe?: (file: Blob, filename: string) => Promise<Transcript>;
  // Whether the server can transcribe, and why not.
  available: boolean;
  problem?: string | null;
  // Dates the diary already has: a spoken entry cannot replace one.
  takenDates: string[];
  confirmed: SpokenEntry | null;
  disabled?: boolean;
  onConfirm: (entry: SpokenEntry) => void;
  onClear: () => void;
}

const ACCEPT = ".wav,.flac,.mp3,.ogg";

/**
 * A spoken diary entry: record or upload, read the transcript, correct it, confirm it.
 * The confirmation is the point. The evaluation in the README found no automatic signal that
 * separates the words whisper got wrong, so the transcript is shown with the words it was
 * unsure of and becomes an entry only when the speaker says it is what they said.
 */
export default function SpeechEntry({ transcribe, available, problem, takenDates, confirmed, disabled, onConfirm, onClear }: Props) {
  const [open, setOpen] = useState(false);
  const [date, setDate] = useState("");
  const [pain, setPain] = useState(5);
  const [mobility, setMobility] = useState(5);
  const [recording, setRecording] = useState(false);
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState<number | null>(null);
  const [transcript, setTranscript] = useState<Transcript | null>(null);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const recorder = useRef<WavRecorder | null>(null);

  if (!transcribe) return null;

  if (confirmed) {
    return (
      <div className="speech-confirmed" role="status">
        <p>
          <span className="stamp ok">Spoken entry</span> {confirmed.date} · pain {confirmed.pain} · mobility {confirmed.mobility} ·
          confirmed by the speaker, for this conversation only
          <button type="button" className="chip" onClick={onClear} disabled={disabled}>
            Remove
          </button>
        </p>
        <q>{confirmed.text}</q>
      </div>
    );
  }

  async function run(file: Blob, filename: string) {
    setBusy(true);
    setError(null);
    try {
      const t = await transcribe!(file, filename);
      setTranscript(t);
      setText(t.text);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function toggleRecording() {
    setError(null);
    if (!recording) {
      try {
        recorder.current = new WavRecorder();
        await recorder.current.start();
        setRecording(true);
        setTranscript(null);
      } catch (e) {
        setError(`Microphone: ${(e as Error).message}`);
      }
      return;
    }
    setRecording(false);
    const { blob, seconds: s } = await recorder.current!.stop();
    setSeconds(Math.round(s));
    await run(blob, "recording.wav");
  }

  const dateTaken = takenDates.includes(date);
  const dateOk = /^\d{4}-\d{2}-\d{2}$/.test(date) && !dateTaken;
  const edited = transcript !== null && text.trim() !== transcript.text.trim();
  const lowWords = new Set(transcript?.low_confidence ?? []);

  if (!open) {
    return (
      <div className="speech-toggle">
        <button type="button" className="chip" onClick={() => setOpen(true)} disabled={disabled || !available}
                title={available ? "Record or upload a diary entry; you confirm the transcript before it is used" : (problem ?? "Not available")}>
          + Spoken entry
        </button>
        {!available && problem && <span className="muted small"> {problem}</span>}
      </div>
    );
  }

  return (
    <section className="speech" aria-label="Spoken entry">
      <div className="speech-row">
        <label>
          Date
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} aria-invalid={dateTaken || undefined} />
        </label>
        <label>
          Pain
          <input type="number" min={0} max={10} value={pain} onChange={(e) => setPain(Number(e.target.value))} />
        </label>
        <label>
          Mobility
          <input type="number" min={0} max={10} value={mobility} onChange={(e) => setMobility(Number(e.target.value))} />
        </label>
        <span className="muted small">Scores are typed, not transcribed.</span>
        <button type="button" className="chip" onClick={() => setOpen(false)} disabled={busy || recording}>
          Cancel
        </button>
      </div>
      {dateTaken && (
        <p className="error-line" role="alert">
          The diary already has an entry for {date}.
        </p>
      )}
      <div className="speech-row">
        {canRecord() && (
          <button type="button" className={`chip ${recording ? "recording" : ""}`} onClick={toggleRecording} disabled={busy}
                  aria-pressed={recording}>
            {recording ? "■ Stop" : "● Record"}
          </button>
        )}
        <label className="chip file">
          Upload audio
          <input
            type="file"
            accept={ACCEPT}
            className="sr-only"
            disabled={busy || recording}
            aria-label="Upload audio"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void run(f, f.name);
              e.target.value = "";
            }}
          />
        </label>
        {busy && (
          <span className="working">
            <span className="pulse" /> Transcribing on the server…
          </span>
        )}
        {seconds !== null && !busy && !recording && <span className="muted small">{seconds}s recorded</span>}
      </div>
      {error && (
        <p className="error-line" role="alert">
          {error}
        </p>
      )}
      {transcript && (
        <div className="transcript">
          <p className="eyebrow">
            Transcript · {transcript.model}
            {edited && " · edited"}
          </p>
          <p className="transcript-words" aria-label="Transcript as heard, uncertain words marked">
            {transcript.words.map((w, i) => (
              <span key={i} className={lowWords.has(w.word) ? "lowconf" : undefined} title={`p = ${w.p.toFixed(2)}`}>
                {w.word}{" "}
              </span>
            ))}
          </p>
          {transcript.low_confidence.length > 0 ? (
            <p className="muted small">
              Whisper was unsure of: {transcript.low_confidence.join(", ")} (below {transcript.threshold}). It is often sure of
              the wrong word too, so read the whole thing.
            </p>
          ) : (
            <p className="muted small">No word below {transcript.threshold}. Whisper is often sure of the wrong word, so read it anyway.</p>
          )}
          <label htmlFor="spoken-text" className="sr-only">
            Transcript, correct it if needed
          </label>
          <textarea id="spoken-text" rows={3} value={text} onChange={(e) => setText(e.target.value)} maxLength={2000} />
          <div className="speech-row">
            <button
              type="button"
              className="primary"
              disabled={!dateOk || !text.trim() || disabled}
              onClick={() => onConfirm({ date, pain, mobility, text: text.trim() })}
              title={dateOk ? "This is what was said; use it as the entry" : "Pick a date the diary does not have"}
            >
              This is what I said · use it
            </button>
            <span className="muted small">Nothing is saved to the diary file; the entry exists for this conversation.</span>
          </div>
        </div>
      )}
    </section>
  );
}
