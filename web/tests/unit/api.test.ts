import { describe, expect, it } from "vitest";
import { demoApi, physio } from "./fixtures";

describe("demo api", () => {
  it("answers a suggested question, ignoring case and spaces", async () => {
    const a = await demoApi().ask(`  ${physio.question.toUpperCase()} `, true);
    expect(a.claims).toHaveLength(4);
  });

  it("refuses questions it has no recording for", async () => {
    await expect(demoApi().ask("What is the patient's blood type?", true)).rejects.toThrow(/suggested questions/);
  });

  it("hides the judge when it is turned off", async () => {
    const a = await demoApi().ask(physio.question, false);
    expect(a.claims.every((c) => !c.judge && !c.flagged)).toBe(true);
    expect(a.judge_input_tokens).toBe(0);
  });

  it("returns copies, so the page cannot change the bundled answers", async () => {
    const api = demoApi();
    (await api.ask(physio.question, true)).claims.pop();
    expect((await api.ask(physio.question, true)).claims).toHaveLength(4);
  });

  it("puts only approved claims in the report, and signs off once", async () => {
    const api = demoApi();
    const decisions = physio.claims.map((_, i) => ({ decision: i === 3 ? "reject" : "approve", reason: "" }) as const);
    const r = await api.review(physio.id, " Dr Lee ", decisions, true);
    expect(r.report?.reviewed_by).toBe("Dr Lee");
    expect(r.report?.approved_claims).toHaveLength(3);
    expect(r.report?.rejected_claims[0].statement).toMatch(/early October/);
    await expect(api.review(physio.id, "Dr Lee", decisions, true)).rejects.toThrow(/already/);
  });

  it("saves nothing when not released", async () => {
    const r = await demoApi().review(physio.id, "Dr Lee", [], false);
    expect(r).toEqual({ released: false, report: null, path: null });
  });
});
