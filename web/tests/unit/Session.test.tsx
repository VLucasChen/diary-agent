import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import App from "../../src/App";
import type { Api } from "../../src/api";
import { demoApi, pain, physio } from "./fixtures";

// A fake live API: the first answer opens a session, a follow-up continues it.
function apiWithSessions(): Api & { asked: (string | undefined)[] } {
  const base = demoApi();
  const asked: (string | undefined)[] = [];
  return {
    ...base,
    mode: "live",
    asked,
    ask: async (q, j, r, sessionId) => {
      asked.push(sessionId);
      const a = await base.ask(q, j, r);
      const turn = sessionId ? 2 : 1;
      return {
        ...a,
        id: `${a.id}-${turn}`,
        session: { id: "s1", turn, recap_turns: turn - 1, recap_full: turn - 1, context_chars: turn > 1 ? 300 : 0 },
        memory: turn === 1 ? ['2026-12-10, asked "Did the physio change the exercises?": the reviewer REJECTED "resumed"'] : [],
      };
    },
  };
}

describe("follow-up questions", () => {
  it("sends the session id, keeps the earlier turn above, and can start over", async () => {
    const api = apiWithSessions();
    render(<App api={api} />);
    await userEvent.click(await screen.findByRole("button", { name: physio.question }));
    await screen.findAllByRole("listitem", { name: /^Claim / });
    expect(api.asked).toEqual([undefined]);
    expect(screen.getByPlaceholderText(/Ask a follow-up/)).toBeInTheDocument();
    expect(screen.getByRole("region", { name: /From earlier sessions/ })).toHaveTextContent('REJECTED "resumed"');

    await userEvent.click(screen.getByRole("button", { name: pain.question }));
    await screen.findByText(/Follow-up · turn 2/);
    expect(api.asked).toEqual([undefined, "s1"]);
    const earlier = screen.getByText(/Earlier in this conversation · 1 turn/).closest("details")!;
    expect(within(earlier).getByText(physio.question)).toBeInTheDocument();
    expect(earlier).toHaveTextContent("the model saw 1 of 1 in full");

    await userEvent.click(screen.getByRole("button", { name: "New conversation" }));
    expect(screen.queryByText(/Follow-up/)).not.toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Ask about this patient/)).toBeInTheDocument();
  });

  it("the demo offers no follow-ups", async () => {
    render(<App api={demoApi()} />);
    await userEvent.click(await screen.findByRole("button", { name: physio.question }));
    await screen.findAllByRole("listitem", { name: /^Claim / });
    expect(screen.queryByPlaceholderText(/Ask a follow-up/)).not.toBeInTheDocument();
  });
});
