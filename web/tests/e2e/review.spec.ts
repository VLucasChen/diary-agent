import { expect, test } from "@playwright/test";

const PHYSIO = "Did the physiotherapy exercises change, and how did the patient respond?";

test("a clinician checks the evidence, rejects the flagged claim and releases the report", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /What did the patient/ })).toBeVisible();
  await page.getByRole("button", { name: PHYSIO }).click();

  const claims = page.getByRole("listitem", { name: /^Claim / });
  await expect(claims).toHaveCount(4);
  await expect(page.getByRole("region", { name: "Needs attention" })).toContainText("Feels hopeless");

  // The flagged claim: read the judge's reason, then the entry it cites.
  const flagged = claims.nth(3);
  await expect(flagged).toContainText("⚑ Check");
  await expect(flagged.getByRole("status")).toContainText("resumed");
  await flagged.getByRole("button", { name: /Did the full set of exercises/ }).click();
  const entry = page.getByRole("article", { name: "Diary entry 2026-10-06" });
  await expect(entry.locator("mark")).toHaveText("Did the full set of exercises and added a few more reps.");

  for (let i = 0; i < 3; i++) await claims.nth(i).getByRole("button", { name: "Approve" }).click();
  await flagged.getByRole("button", { name: "Reject" }).click();
  await flagged.getByLabel("Reason for rejecting claim 4").fill("Entry does not say the exercises had stopped");

  const release = page.getByRole("button", { name: "Release report" });
  await expect(release).toBeDisabled();
  await page.getByLabel("Reviewer").fill("Dr Lee");
  await release.click();

  const done = page.getByRole("region", { name: "Released" });
  await expect(done).toContainText("Dr Lee");
  await expect(done).toContainText("3 approved, 1 rejected");
  await expect(claims.first().getByRole("button", { name: "Approve" })).toBeDisabled();
});

test("an unanswerable question is refused, and the run log shows the searches", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "What medication is the patient taking?" }).click();
  await expect(page.getByText("Not in the diary.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Release report" })).toHaveCount(0);

  await page.getByRole("tab", { name: /Run log/ }).click();
  const log = page.getByRole("region", { name: "Run log" });
  await expect(log).toContainText("Step 5");
  await expect(log).toContainText('search_entries(query="ibuprofen")');
});

test("a trend question shows numbers computed by code and shades the period", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "How did pain change between 2026-09-01 and 2026-10-12?" }).click();
  await expect(page.getByRole("region", { name: "Computed by code" })).toContainText("7 → 4");
  await expect(page.locator(".rail .tl-day.range")).toHaveCount(42);
});

test("the page has no console errors", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.getByRole("button", { name: PHYSIO }).click();
  await expect(page.getByRole("listitem", { name: /^Claim / })).toHaveCount(4);
  expect(errors).toEqual([]);
});
