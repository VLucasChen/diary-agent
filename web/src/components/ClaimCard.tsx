import { useState } from "react";
import type { Claim, Decision, DecisionKind } from "../types";

interface Props {
  claim: Claim;
  index: number;
  decision: Decision | null;
  locked: boolean;
  active: boolean;
  onDecide: (index: number, decision: DecisionKind, reason?: string) => void;
  onHover: (date: string, quote: string) => void;
  onOpen: (date: string, quote: string) => void;
}

const fmt = (d: string) => new Date(`${d}T00:00:00`).toLocaleDateString("en-AU", { day: "numeric", month: "short" });

export default function ClaimCard({ claim, index, decision, locked, active, onDecide, onHover, onOpen }: Props) {
  const [reason, setReason] = useState("");
  const j = claim.judge;
  const cls = ["claim", claim.flagged ? "flagged" : "", decision?.decision ?? "", active ? "active" : ""].join(" ");

  return (
    <li
      className={cls}
      aria-label={`Claim ${index + 1}`}
      onMouseEnter={() => onHover(claim.citations[0].date, claim.citations[0].quote)}
    >
      <span className="claim-num" aria-hidden>
        {index + 1}
      </span>
      <div className="claim-body">
        <p className="statement">{claim.statement}</p>
        {claim.citations.map((c, i) => (
          <button key={`${c.date}-${i}`} type="button" className="quote" onClick={() => onOpen(c.date, c.quote)}>
            <span className="quote-date">{fmt(c.date)}</span>
            <span className="quote-text">“{c.quote}”</span>
          </button>
        ))}

        {claim.flagged && (claim.code_check || j) && (
          <p className="judge-flag" role="status">
            {claim.code_check && <>Code: {claim.code_check.reason}. </>}
            {j?.verdict === "not_supported" && <>{j.reason}</>}
            {j?.history?.verdict === "contradicted" && <> Other entries: {j.history.reason}</>}
          </p>
        )}
        {j?.verdict === "error" && <p className="muted small">{j.reason}</p>}

        <div className="claim-foot">
        <div className="stamps">
          <span
            className="stamp ok"
            title={
              claim.citations.length > 1
                ? `Code found all ${claim.citations.length} quotes word for word (ignoring case and spacing) in entries the agent retrieved`
                : "Code found this quote word for word (ignoring case and spacing) in an entry the agent retrieved"
            }
          >
            ✓ {claim.citations.length > 1 ? `${claim.citations.length} quotes` : "Quote"}
          </span>
          {j?.verdict === "supported" && !claim.flagged && <span className="stamp ok">✓ Judge</span>}
          {claim.flagged && <span className="stamp warn">{claim.code_check && !j ? "⚑ Check (code)" : "⚑ Check"}</span>}
          {j?.verdict === "error" && <span className="stamp muted">Judge error</span>}
          {!j && <span className="stamp muted">Judge off</span>}
        </div>

        <div className="decide">
          <button
            type="button"
            className={`approve ${decision?.decision === "approve" ? "on" : ""}`}
            aria-pressed={decision?.decision === "approve"}
            disabled={locked}
            onClick={() => onDecide(index, "approve")}
          >
            Approve
          </button>
          <button
            type="button"
            className={`reject ${decision?.decision === "reject" ? "on" : ""}`}
            aria-pressed={decision?.decision === "reject"}
            disabled={locked}
            onClick={() => onDecide(index, "reject", reason)}
          >
            Reject
          </button>
          {decision?.decision === "reject" && (
            <input
              aria-label={`Reason for rejecting claim ${index + 1}`}
              placeholder="Reason (optional)"
              value={reason}
              disabled={locked}
              onChange={(e) => {
                setReason(e.target.value);
                onDecide(index, "reject", e.target.value);
              }}
            />
          )}
        </div>
        </div>
      </div>
    </li>
  );
}
