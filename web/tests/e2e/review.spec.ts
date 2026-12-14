import { expect, test } from "@playwright/test";

const PHYSIO = "Did the physiotherapy exercises change, and how did the patient respond?";

test("a clinician checks the evidence, rejects one claim and releases the report", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /What did the patient/ })).toBeVisible();
  await page.getByRole("button", { name: PHYSIO }).click();

  const claims = page.getByRole("listitem", { name: /^Claim / });
  await expect(claims).toHaveCount(4);
  await expect(page.getByRole("region", { name: "Needs attention" })).toContainText("Feels hopeless");

  // The last claim: both checks passed, but read the entry it cites before deciding.
  const last = claims.nth(3);
  await expect(last).toContainText("✓ Quote");
  await expect(last).toContainText("✓ Judge");
  await last.getByRole("button", { name: /Did the full set of exercises/ }).click();
  const entry = page.getByRole("article", { name: "Diary entry 2026-10-06" });
  await expect(entry.locator("mark")).toHaveText("Did the full set of exercises and added a few more reps.");

  for (let i = 0; i < 3; i++) await claims.nth(i).getByRole("button", { name: "Approve" }).click();
  await last.getByRole("button", { name: "Reject" }).click();
  await last.getByLabel("Reason for rejecting claim 4").fill("'Early October' rests on one entry");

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
  await expect(log).toContainText("Step 4");
  await expect(log).toContainText('search_entries(query="took mg dose"');
});

test("a trend question shows numbers computed by code, shades the period, and its claim cites two entries", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "How did pain change between 2026-09-01 and 2026-10-12?" }).click();
  await expect(page.getByRole("region", { name: "Computed by code" })).toContainText("7 → 4");
  await expect(page.locator(".rail .tl-day.range")).toHaveCount(42);

  const claim = page.getByRole("listitem", { name: "Claim 1" });
  await expect(claim.locator(".quote")).toHaveCount(2);
  await expect(claim).toContainText("✓ 2 quotes");
  await claim.locator(".quote").nth(1).click();
  await expect(page.getByRole("article", { name: "Diary entry 2026-10-12" }).locator("mark")).toHaveText(
    "Drove a short distance and was careful at the junctions.",
  );
  await expect(page.getByRole("button", { name: /2026-09-01.*cited by claim 1/ })).toBeVisible();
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
