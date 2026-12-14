import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import ClaimCard from "../../src/components/ClaimCard";
import { claim, resumed } from "./fixtures";

const setup = (props: Partial<Parameters<typeof ClaimCard>[0]> = {}) => {
  const onDecide = vi.fn();
  const onHover = vi.fn();
  const onOpen = vi.fn();
  render(
    <ul>
      <ClaimCard
        claim={claim()}
        index={0}
        decision={null}
        locked={false}
        active={false}
        onDecide={onDecide}
        onHover={onHover}
        onOpen={onOpen}
        {...props}
      />
    </ul>,
  );
  return { onDecide, onHover, onOpen };
};

describe("ClaimCard", () => {
  it("shows the statement, the quote and that both checks passed", () => {
    setup();
    expect(screen.getByText("The physio added single leg raises.")).toBeInTheDocument();
    expect(screen.getByText(/Physio changed the exercises/)).toBeInTheDocument();
    expect(screen.getByText("✓ Quote")).toBeInTheDocument();
    expect(screen.getByText("✓ Judge")).toBeInTheDocument();
  });

  it("marks a flagged claim and shows the judge's reason, without hiding the claim", () => {
    setup({ claim: claim({ flagged: true, judge: { verdict: "not_supported", reason: "It never stopped." } }) });
    expect(screen.getByText("⚑ Check")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("It never stopped.");
    expect(screen.getByRole("listitem")).toHaveClass("flagged");
    expect(screen.queryByText("✓ Judge")).not.toBeInTheDocument();
  });

  it("shows when the history check contradicts a 'first'", () => {
    setup({
      claim: claim({
        flagged: true,
        judge: { verdict: "supported", reason: "ok", history: { verdict: "contradicted", reason: "Also on 2026-09-09." } },
      }),
    });
    expect(screen.getByRole("status")).toHaveTextContent("Also on 2026-09-09.");
  });

  it("shows a code mark with its reason, even with the judge off", () => {
    setup({ claim: claim({ judge: undefined, flagged: true,
      code_check: { kind: "relation", reason: 'says "later" but cites one entry; the entry it compares with is not cited' } }) });
    expect(screen.getByText("⚑ Check (code)")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent('Code: says "later" but cites one entry');
  });

  it("says when the judge was off", () => {
    setup({ claim: claim({ judge: undefined }) });
    expect(screen.getByText("Judge off")).toBeInTheDocument();
  });

  it("reports approve and reject decisions", async () => {
    const { onDecide } = setup();
    await userEvent.click(screen.getByRole("button", { name: "Approve" }));
    expect(onDecide).toHaveBeenCalledWith(0, "approve");
    await userEvent.click(screen.getByRole("button", { name: "Reject" }));
    expect(onDecide).toHaveBeenCalledWith(0, "reject", "");
  });

  it("asks for a reason once rejected, and passes it on", async () => {
    const { onDecide } = setup({ decision: { decision: "reject", reason: "" } });
    await userEvent.type(screen.getByLabelText("Reason for rejecting claim 1"), "no");
    expect(onDecide).toHaveBeenLastCalledWith(0, "reject", "no");
  });

  it("cannot be changed after release", () => {
    setup({ locked: true, decision: { decision: "approve", reason: "" } });
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reject" })).toBeDisabled();
  });

  it("shows one quote per citation and opens whichever is clicked", async () => {
    const { onOpen, onHover } = setup({ claim: resumed() });
    const quotes = screen.getAllByRole("button", { name: /Sept|Oct/ });
    expect(quotes).toHaveLength(2);
    expect(screen.getByText("✓ 2 quotes")).toBeInTheDocument();
    await userEvent.click(quotes[1]);
    expect(onOpen).toHaveBeenCalledWith("2026-10-06", "Did the full set of exercises and added a few more reps.");
    await userEvent.hover(screen.getByRole("listitem"));
    expect(onHover).toHaveBeenCalledWith("2026-09-25", "Skipped the exercises.");
  });

  it("opens the source entry from the quote", async () => {
    const { onOpen } = setup();
    await userEvent.click(screen.getByRole("button", { name: /Physio changed/ }));
    expect(onOpen).toHaveBeenCalledWith("2026-09-20", "Physio changed the exercises to include single leg raises.");
  });
});
