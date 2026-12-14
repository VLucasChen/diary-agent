import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import App from "../../src/App";
import type { Api } from "../../src/api";
import { demoApi, physio, resumed } from "./fixtures";

// The demo API with one multi-citation claim spliced into the physio answer.
function apiWithResumed(): Api {
  const base = demoApi();
  return {
    ...base,
    ask: async (q, j, r) => {
      const a = await base.ask(q, j, r);
      return { ...a, claims: [a.claims[0], resumed()] };
    },
  };
}

describe("a claim that cites two entries", () => {
  it("marks both days with the same claim number and opens the right quote from the timeline", async () => {
    render(<App api={apiWithResumed()} />);
    await userEvent.click(await screen.findByRole("button", { name: physio.question }));
    const claims = await screen.findAllByRole("listitem", { name: /^Claim / });
    expect(claims).toHaveLength(2);
    expect(screen.getByRole("button", { name: /2026-09-25.*cited by claim 2/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /2026-10-06.*cited by claim 2/ })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /2026-10-06.*cited by claim 2/ }));
    const entry = screen.getByRole("article", { name: "Diary entry 2026-10-06" });
    expect(within(entry).getByText("Did the full set of exercises and added a few more reps.").tagName).toBe("MARK");
    expect(within(entry).getByText(/cited by \[2\]/)).toBeInTheDocument();
  });
});
