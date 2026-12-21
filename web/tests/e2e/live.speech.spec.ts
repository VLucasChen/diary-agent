import { expect, test, type Page } from "@playwright/test";
import path from "node:path";
import demoAnswers from "../../src/demo/answers.json" with { type: "json" };
import demoEntries from "../../src/demo/entries.json" with { type: "json" };

// The live page with the API played by the test: the same requests the FastAPI server would
// get, answered here, so the speech path runs in a real browser without whisper.cpp or a key.

const HEARD = "No swelling today. Pain free out of 10. I walked to the shop without the stick.";
const CORRECTED = "No swelling today. Pain 3 out of 10. I walked to the shop without the stick.";
const CLIP = path.resolve(process.cwd(), "../evals/audio/synthetic/s01_clean.flac"); // playwright runs from web/

async function playServer(page: Page, asks: unknown[]) {
  await page.route("**/api/health", (r) =>
    r.fulfill({ json: { ok: true, live: true, problem: null, patient_id: "synthetic-001", entries: demoEntries.entries.length,
                        retrievers: { bm25: true, embed: false, hybrid: false }, retriever_problem: "no key",
                        default_retriever: "bm25", speech: true, speech_problem: null } }));
  await page.route("**/api/entries", (r) => r.fulfill({ json: demoEntries.entries }));
  await page.route("**/api/transcribe", async (r) => {
    expect(r.request().method()).toBe("POST");
    expect(r.request().headers()["content-type"]).toContain("multipart/form-data");
    await r.fulfill({ json: { text: HEARD, model: "ggml-small.en.bin",
      words: HEARD.split(" ").map((w) => ({ word: w, p: w === "free" ? 0.42 : 0.95 })),
      low_confidence: ["free"], threshold: 0.5 } });
  });
  await page.route("**/api/ask", async (r) => {
    asks.push(r.request().postDataJSON());
    const base = demoAnswers.answers[0];
    await r.fulfill({ json: { ...base, id: "a1", question: "Was there any swelling on 2026-10-13?", retriever: "bm25",
      session: { id: "s1", turn: 1, recap_turns: 0, recap_full: 0, context_chars: 0 }, memory: [],
      claims: [{ statement: "No swelling on 2026-10-13; the patient walked to the shop without the stick.",
                 citations: [{ date: "2026-10-13", quote: "No swelling today." }], flagged: false }],
      dropped: [], attention: [], metrics: [], comparisons: [], note: "" } });
  });
}

test("a spoken entry is transcribed, corrected, confirmed, and then cited by the answer", async ({ page }) => {
  const asks: { spoken_entry?: { date: string; pain: number; mobility: number; text: string }; session_id?: string }[] = [];
  await playServer(page, asks);
  await page.goto("/");
  await expect(page.getByText("Live model")).toBeVisible();

  await page.getByRole("button", { name: "+ Spoken entry" }).click();
  await page.getByLabel("Upload audio").setInputFiles(CLIP);

  // What whisper heard, with the unsure word marked; nothing is an entry yet.
  const words = page.getByLabel("Transcript as heard, uncertain words marked");
  await expect(words).toContainText("Pain free out of 10");
  await expect(words.locator(".lowconf")).toHaveText("free");
  await expect(page.getByText("Whisper was unsure of: free")).toBeVisible();
  await expect(page.getByText(/43 entries/)).toHaveCount(0);

  // The speaker corrects it, types the scores, picks a free date, confirms.
  const box = page.getByLabel("Transcript, correct it if needed");
  await box.fill(CORRECTED);
  await expect(page.getByText(/· edited/)).toBeVisible();
  await page.getByLabel("Date").fill("2026-10-13");
  await page.getByRole("spinbutton", { name: "Pain" }).fill("3");
  await page.getByRole("spinbutton", { name: "Mobility" }).fill("7");
  await page.getByRole("button", { name: /use it/ }).click();

  const status = page.getByRole("status");
  await expect(status).toContainText("2026-10-13 · pain 3 · mobility 7");
  await expect(status).toContainText("confirmed by the speaker, for this conversation only");
  await expect(page.getByText(/43 entries · 1 Sept 2026 – 13 Oct 2026/)).toBeVisible();

  // The question goes with the confirmed text, and the answer cites that day.
  await page.getByLabel("Question").fill("Was there any swelling on 2026-10-13?");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(page.getByRole("listitem", { name: "Claim 1" })).toContainText("No swelling on 2026-10-13");
  expect(asks).toHaveLength(1);
  expect(asks[0].spoken_entry).toEqual({ date: "2026-10-13", pain: 3, mobility: 7, text: CORRECTED });
  expect(asks[0].session_id).toBeUndefined();
  await page.getByRole("listitem", { name: "Claim 1" }).getByRole("button", { name: /2026|Oct/ }).first().click();
  await expect(page.getByRole("article", { name: "Diary entry 2026-10-13" }).locator("mark")).toHaveText("No swelling today.");
});

test("a date the diary already has is refused, and the panel is off without whisper on the server", async ({ page }) => {
  await playServer(page, []);
  await page.goto("/");
  await page.getByRole("button", { name: "+ Spoken entry" }).click();
  await page.getByLabel("Upload audio").setInputFiles(CLIP);
  await page.getByLabel("Transcript, correct it if needed").waitFor();
  await page.getByLabel("Date").fill("2026-09-20");
  await expect(page.getByRole("alert")).toContainText("already has an entry for 2026-09-20");
  await expect(page.getByRole("button", { name: /use it/ })).toBeDisabled();

  await page.route("**/api/health", (r) =>
    r.fulfill({ json: { ok: true, live: true, problem: null, patient_id: "synthetic-001", entries: 42,
                        retrievers: { bm25: true, embed: false, hybrid: false }, retriever_problem: null,
                        default_retriever: "bm25", speech: false, speech_problem: "set DIARY_AGENT_WHISPER_MODEL" } }));
  await page.reload();
  await expect(page.getByRole("button", { name: "+ Spoken entry" })).toBeDisabled();
  await expect(page.getByText("set DIARY_AGENT_WHISPER_MODEL")).toBeVisible();
});
