import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import AskForm from "../../src/components/AskForm";

const all = { bm25: true, embed: true, hybrid: true };

describe("AskForm search method", () => {
  it("starts on the server's default and sends the chosen method", async () => {
    const onAsk = vi.fn();
    render(<AskForm loading={false} retrievers={all} defaultRetriever="embed" onAsk={onAsk} />);
    expect(screen.getByRole("radio", { name: "Embedding" })).toHaveAttribute("aria-checked", "true");

    await userEvent.type(screen.getByLabelText("Question"), "Any swelling?{Enter}");
    expect(onAsk).toHaveBeenLastCalledWith("Any swelling?", true, "embed");

    await userEvent.click(screen.getByRole("radio", { name: "Hybrid" }));
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(onAsk).toHaveBeenLastCalledWith("Any swelling?", true, "hybrid");
  });

  it("disables what the server cannot run and says why", () => {
    render(
      <AskForm
        loading={false}
        retrievers={{ bm25: true, embed: false, hybrid: false }}
        defaultRetriever="bm25"
        retrieverProblem="embedding search needs GEMINI_API_KEY"
        onAsk={vi.fn()}
      />,
    );
    expect(screen.getByRole("radio", { name: "BM25" })).toHaveAttribute("aria-checked", "true");
    const embed = screen.getByRole("radio", { name: "Embedding" });
    expect(embed).toBeDisabled();
    expect(embed).toHaveAttribute("title", "embedding search needs GEMINI_API_KEY");
  });

  it("keeps the user's choice when the default arrives later", async () => {
    const { rerender } = render(<AskForm loading={false} retrievers={all} onAsk={vi.fn()} />);
    await userEvent.click(screen.getByRole("radio", { name: "BM25" }));
    rerender(<AskForm loading={false} retrievers={all} defaultRetriever="embed" onAsk={vi.fn()} />);
    expect(screen.getByRole("radio", { name: "BM25" })).toHaveAttribute("aria-checked", "true");
  });
});
