import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import App from "../../src/App";
import { demoApi, medication, pain, physio } from "./fixtures";

async function ask(question: string) {
  render(<App api={demoApi()} />);
  await userEvent.click(await screen.findByRole("button", { name: question }));
}

describe("App, end to end on the demo data", () => {
  it("shows code-found attention entries above the answer, whatever was asked", async () => {
    await ask(pain.question);
    const box = await screen.findByRole("region", { name: "Needs attention" });
    expect(box).toHaveTextContent("Feels hopeless");
  });

  it("numbers the claims and marks the cited days on the timeline", async () => {
    await ask(physio.question);
    expect(await screen.findAllByRole("listitem", { name: /^Claim / })).toHaveLength(4);
    expect(screen.getByRole("button", { name: /2026-10-06.*cited by claim 4/ })).toBeInTheDocument();
    expect(screen.getByText("4 verified · 0 flagged · 0 dropped by code")).toBeInTheDocument();
  });

  it("opens the cited entry with the quote highlighted", async () => {
    await ask(physio.question);
    await userEvent.click(await screen.findByRole("button", { name: /Did the full set of exercises/ }));
    const entry = screen.getByRole("article", { name: "Diary entry 2026-10-06" });
    expect(within(entry).getByText("Did the full set of exercises and added a few more reps.").tagName).toBe("MARK");
  });

  it("shows computed numbers for a trend question", async () => {
    await ask(pain.question);
    const numbers = await screen.findByRole("region", { name: "Computed by code" });
    expect(numbers).toHaveTextContent("7 → 4");
    expect(numbers).toHaveTextContent("1 → 8");
  });

  it("the recorded trend answer cites two entries in one claim", async () => {
    await ask(pain.question);
    const [claim] = await screen.findAllByRole("listitem", { name: /^Claim / });
    expect(within(claim).getAllByRole("button", { name: /Sept|Oct/ })).toHaveLength(2);
    expect(within(claim).getByText("✓ 2 quotes")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /2026-09-01.*cited by claim 1/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /2026-10-12.*cited by claim 1/ })).toBeInTheDocument();
  });

  it("treats 'not in the diary' as an answer and offers nothing to sign", async () => {
    await ask(medication.question);
    expect(await screen.findByText("Not in the diary.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Release report" })).not.toBeInTheDocument();
  });

  it("signs off: decide every claim, name the reviewer, release", async () => {
    await ask(physio.question);
    const claims = await screen.findAllByRole("listitem", { name: /^Claim / });
    for (const [i, c] of claims.entries()) {
      await userEvent.click(within(c).getByRole("button", { name: i === 3 ? "Reject" : "Approve" }));
    }
    await userEvent.type(screen.getByLabelText("Reviewer"), "Dr Lee");
    await userEvent.click(screen.getByRole("button", { name: "Release report" }));
    const done = await screen.findByRole("region", { name: "Released" });
    expect(done).toHaveTextContent("3 approved, 1 rejected");
    expect(done).toHaveTextContent("Demo: not saved");
    expect(within(claims[0]).getByRole("button", { name: "Approve" })).toBeDisabled();
  });

  it("declining to release needs no decisions and saves nothing", async () => {
    await ask(physio.question);
    await screen.findAllByRole("listitem", { name: /^Claim / });
    await userEvent.click(screen.getByRole("button", { name: "Don't release" }));
    expect(screen.getByText("Not released.")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Released" })).not.toBeInTheDocument();
  });

  it("hovering a claim does not pull the reader away from the run log", async () => {
    await ask(physio.question);
    const claims = await screen.findAllByRole("listitem", { name: /^Claim / });
    await userEvent.click(screen.getByRole("tab", { name: /Run log/ }));
    await userEvent.hover(claims[2]);
    expect(screen.getByRole("tab", { name: /Run log/ })).toHaveAttribute("aria-selected", "true");
  });

  it("shows the run log with steps and tool calls", async () => {
    await ask(medication.question);
    await userEvent.click(await screen.findByRole("tab", { name: /Run log/ }));
    const log = screen.getByRole("region", { name: "Run log" });
    expect(log).toHaveTextContent("Step 4");
    expect(log).toHaveTextContent("BM25 search");
    expect(log).toHaveTextContent('search_entries(query="took mg dose"');
  });

  it("offers only BM25 in the demo, because that is what was recorded", async () => {
    render(<App api={demoApi()} />);
    const bm25 = await screen.findByRole("radio", { name: "BM25" });
    await waitFor(() => expect(bm25).toHaveAttribute("aria-checked", "true"));
    expect(screen.getByRole("radio", { name: "Hybrid" })).toBeDisabled();
  });

  it("explains an unknown demo question instead of failing silently", async () => {
    render(<App api={demoApi()} />);
    await userEvent.type(screen.getByLabelText("Question"), "What is her blood type?{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent(/suggested questions/);
  });
});
