import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import SpeechEntry from "../../src/components/SpeechEntry";
import type { Transcript } from "../../src/types";

const heard: Transcript = {
  text: "No spelling today. Pain 3 out of 10.",
  model: "small.en",
  words: [
    { word: "No", p: 0.98 },
    { word: "spelling", p: 0.985 },
    { word: "today.", p: 0.9 },
    { word: "Pain", p: 0.33 },
    { word: "3", p: 0.8 },
    { word: "out", p: 0.9 },
    { word: "of", p: 0.9 },
    { word: "10.", p: 0.9 },
  ],
  low_confidence: ["Pain"],
  threshold: 0.5,
};

function setup(over: Partial<Parameters<typeof SpeechEntry>[0]> = {}) {
  const transcribe = vi.fn().mockResolvedValue(heard);
  const onConfirm = vi.fn();
  render(
    <SpeechEntry transcribe={transcribe} available problem={null} takenDates={["2026-09-20"]} confirmed={null} onConfirm={onConfirm} onClear={vi.fn()} {...over} />,
  );
  return { transcribe, onConfirm };
}

async function upload() {
  await userEvent.click(screen.getByRole("button", { name: "+ Spoken entry" }));
  await userEvent.upload(screen.getByLabelText("Upload audio"), new File(["RIFF"], "entry.wav", { type: "audio/wav" }));
}

describe("SpeechEntry", () => {
  it("shows the transcript with the unsure words marked, and nothing is used until confirmed", async () => {
    const { transcribe, onConfirm } = setup();
    await upload();
    expect(transcribe).toHaveBeenCalledWith(expect.any(File), "entry.wav");
    const words = await screen.findByLabelText("Transcript as heard, uncertain words marked");
    expect(within(words).getByText("Pain")).toHaveClass("lowconf");
    expect(within(words).getByText("spelling")).not.toHaveClass("lowconf"); // sure, and wrong
    expect(screen.getByText(/Whisper was unsure of: Pain/)).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /Transcript, correct it/ })).toHaveValue(heard.text);
    expect(onConfirm).not.toHaveBeenCalled();
    // No date yet: cannot confirm.
    expect(screen.getByRole("button", { name: /use it/ })).toBeDisabled();
  });

  it("lets the speaker correct the text and confirms with the typed scores", async () => {
    const { onConfirm } = setup();
    await upload();
    const box = await screen.findByRole("textbox", { name: /Transcript, correct it/ });
    await userEvent.clear(box);
    await userEvent.type(box, "No swelling today. Pain 3 out of 10.");
    expect(screen.getByText(/Transcript · small.en · edited/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Date"), "2026-10-13");
    const pain = screen.getByLabelText("Pain");
    await userEvent.clear(pain);
    await userEvent.type(pain, "3");
    await userEvent.click(screen.getByRole("button", { name: /use it/ }));
    expect(onConfirm).toHaveBeenCalledWith({ date: "2026-10-13", pain: 3, mobility: 5, text: "No swelling today. Pain 3 out of 10." });
  });

  it("refuses a date the diary already has", async () => {
    setup();
    await upload();
    await screen.findByRole("textbox", { name: /Transcript, correct it/ });
    await userEvent.type(screen.getByLabelText("Date"), "2026-09-20");
    expect(screen.getByRole("alert")).toHaveTextContent("already has an entry for 2026-09-20");
    expect(screen.getByRole("button", { name: /use it/ })).toBeDisabled();
  });

  it("reports a server error and keeps going", async () => {
    setup({ transcribe: vi.fn().mockRejectedValue(new Error("could not transcribe: whisper-cli exited 3")) });
    await upload();
    expect(await screen.findByRole("alert")).toHaveTextContent("whisper-cli exited 3");
  });

  it("is greyed out with the reason when the server has no whisper", () => {
    setup({ available: false, problem: "set DIARY_AGENT_WHISPER_MODEL" });
    expect(screen.getByRole("button", { name: "+ Spoken entry" })).toBeDisabled();
    expect(screen.getByText(/set DIARY_AGENT_WHISPER_MODEL/)).toBeInTheDocument();
  });

  it("shows a confirmed entry and can remove it", async () => {
    const onClear = vi.fn();
    setup({ confirmed: { date: "2026-10-13", pain: 3, mobility: 7, text: "No swelling today." }, onClear });
    const status = screen.getByRole("status");
    expect(status).toHaveTextContent("2026-10-13 · pain 3 · mobility 7");
    expect(status).toHaveTextContent("confirmed by the speaker");
    await userEvent.click(within(status).getByRole("button", { name: "Remove" }));
    expect(onClear).toHaveBeenCalled();
  });

  it("renders nothing without a server to transcribe (the demo)", () => {
    const { container } = render(
      <SpeechEntry available={false} takenDates={[]} confirmed={null} onConfirm={vi.fn()} onClear={vi.fn()} />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});
