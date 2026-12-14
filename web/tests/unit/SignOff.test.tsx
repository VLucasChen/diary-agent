import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import SignOff from "../../src/components/SignOff";

const approve = { decision: "approve", reason: "" } as const;

describe("SignOff", () => {
  it("cannot release until every claim is decided and a reviewer is named", async () => {
    const onSubmit = vi.fn();
    const { rerender } = render(<SignOff decisions={[approve, null]} result={null} saves onSubmit={onSubmit} />);
    const release = screen.getByRole("button", { name: "Release report" });
    await userEvent.type(screen.getByLabelText("Reviewer"), "Dr Lee");
    expect(release).toBeDisabled(); // one claim still undecided

    rerender(<SignOff decisions={[approve, approve]} result={null} saves onSubmit={onSubmit} />);
    expect(release).toBeEnabled();
    await userEvent.click(release);
    expect(onSubmit).toHaveBeenCalledWith("Dr Lee", true);
  });

  it("a name of only spaces does not count", async () => {
    render(<SignOff decisions={[approve]} result={null} saves onSubmit={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("Reviewer"), "   ");
    expect(screen.getByRole("button", { name: "Release report" })).toBeDisabled();
  });

  it("shows who signed and where the report was saved", () => {
    render(
      <SignOff
        decisions={[approve]}
        saves
        onSubmit={vi.fn()}
        result={{
          released: true,
          path: "reports/abc.json",
          report: {
            question: "q",
            reviewed_by: "Dr Lee",
            reviewed_at: "2026-12-14T03:00:00+00:00",
            approved_claims: [],
            rejected_claims: [],
          },
        }}
      />,
    );
    expect(screen.getByText("Dr Lee")).toBeInTheDocument();
    expect(screen.getByText(/reports\/abc.json/)).toBeInTheDocument();
  });
});
