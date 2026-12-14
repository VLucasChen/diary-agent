import { useState } from "react";
import type { Decision, ReviewResponse } from "../types";

interface Props {
  decisions: (Decision | null)[];
  result: ReviewResponse | null;
  saves: boolean;
  onSubmit: (reviewer: string, release: boolean) => void;
}

export default function SignOff({ decisions, result, saves, onSubmit }: Props) {
  const [reviewer, setReviewer] = useState("");
  const decided = decisions.filter(Boolean).length;
  const approved = decisions.filter((d) => d?.decision === "approve").length;
  const ready = decided === decisions.length && reviewer.trim().length > 0;

  if (result?.released && result.report) {
    const r = result.report;
    return (
      <section className="signoff signed" aria-labelledby="signoff-h">
        <p className="eyebrow" id="signoff-h">
          Released
        </p>
        <p className="signature">{r.reviewed_by}</p>
        <p className="small">
          {r.approved_claims.length} approved, {r.rejected_claims.length} rejected ·{" "}
          {new Date(r.reviewed_at).toLocaleString("en-AU")}
        </p>
        <p className="muted small">
          {saves && result.path ? `Saved to ${result.path}` : "Demo: not saved"}
        </p>
      </section>
    );
  }

  return (
    <section className="signoff" aria-labelledby="signoff-h">
      <div className="signoff-text">
        <p className="eyebrow" id="signoff-h">
          Sign-off
        </p>
        <div className="progress" aria-label={`${decided} of ${decisions.length} decided`}>
          {decisions.map((d, i) => (
            <span key={i} className={d ? d.decision : ""} />
          ))}
          <span className="muted small">
            {decided}/{decisions.length} decided · {approved} approved
          </span>
        </div>
        {result && !result.released && <p className="muted small">Not released.</p>}
      </div>
      <div className="signoff-form">
        <label>
          <span className="sr-only">Reviewer</span>
          <input
            aria-label="Reviewer"
            className="sign-line"
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            placeholder="Reviewer name"
            maxLength={100}
          />
        </label>
        <div className="signoff-buttons">
          <button type="button" className="primary" disabled={!ready} onClick={() => onSubmit(reviewer, true)}>
            Release report
          </button>
          <button type="button" className="ghost" onClick={() => onSubmit(reviewer, false)}>
            Don't release
          </button>
        </div>
      </div>
    </section>
  );
}
