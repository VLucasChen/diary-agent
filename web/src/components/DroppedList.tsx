import type { DroppedClaim } from "../types";

// Claims the verifier removed. Shown so the clinician knows something was not proven,
// which is not the same as it not having happened.
export default function DroppedList({ dropped }: { dropped: DroppedClaim[] }) {
  if (dropped.length === 0) return null;
  return (
    <section className="dropped" aria-labelledby="dropped-h">
      <details>
        <summary id="dropped-h">{dropped.length} claim(s) dropped by code for failing verification</summary>
        <ul>
          {dropped.map((d, i) => (
            <li key={i}>
              <s>{d.statement ?? "(no statement)"}</s> <span className="muted">— {d.reason}</span>
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
