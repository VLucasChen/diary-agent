import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "../../src/App";
import type { Api } from "../../src/api";
import type { Metrics } from "../../src/types";
import { demoApi } from "./fixtures";

const metrics = (over: Partial<Metrics> = {}): Metrics => ({
  window_hours: 24, asks: 12, errors: 1, error_rate: 0.077, claims_kept: 20, claims_dropped: 6, drop_rate: 0.231,
  abstain_rate: 0.25, unfinished: 0, code_flagged: 2, judge_flagged: 1, follow_ups: 4, tokens: 61297,
  cache_read_share: 0.8, cost_usd: 0.0761, latency_p50_s: 6.2, latency_p95_s: 14.9,
  reviews: { released: 3, not_released: 1, approved: 7, rejected: 2 },
  by_retriever: { bm25: { asks: 12, mean_tokens: 5108, mean_steps: 2.5 } },
  alerts: [{ metric: "drop_rate", value: 0.231, threshold: 0.2, meaning: "the model is submitting quotes the verifier cannot find" }],
  thresholds: { drop_rate: 0.2, error_rate: 0.2, p95_latency_s: 90, min_requests: 5 },
  ...over,
});

describe("Ops panel", () => {
  it("is offered only when the api has metrics, and shows alerts and rates", async () => {
    const api: Api = { ...demoApi(), mode: "live", metrics: vi.fn(async () => metrics()) };
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Ops" }));
    const alerts = await screen.findByRole("list", { name: "Alerts" });
    expect(alerts).toHaveTextContent("drop_rate 0.231 over 0.2");
    expect(screen.getByText("23%")).toBeInTheDocument();          // drop rate
    expect(screen.getByText("6.2s / 14.9s")).toBeInTheDocument();
    expect(screen.getByText("3 released (7 approved, 2 rejected), 1 not released", { exact: false })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "7 d" }));
    expect(api.metrics).toHaveBeenLastCalledWith(168);
  });

  it("says why no alert can fire on a quiet log", async () => {
    const api: Api = { ...demoApi(), mode: "live", metrics: async () => metrics({ asks: 2, alerts: [] }) };
    render(<App api={api} />);
    await userEvent.click(screen.getByRole("button", { name: "Ops" }));
    expect(await screen.findByText(/fewer than 5 requests/)).toBeInTheDocument();
  });

  it("the demo has no Ops button", async () => {
    render(<App api={demoApi()} />);
    expect(screen.queryByRole("button", { name: "Ops" })).not.toBeInTheDocument();
  });
});
