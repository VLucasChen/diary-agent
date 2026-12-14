"""Request log and metrics for the web API: the step from traces to monitoring.

Every /api/ask appends one JSON line to <reports>/requests.jsonl (what was asked, how it
went, what it cost, how long it took) and saves the full trace to <reports>/traces/<id>.json;
every sign-off and every failed request appends a line too. GET /api/metrics aggregates the
log over a window, and reports alerts when a rate crosses a threshold. Nothing here needs a
model or a key, and none of it is on the request's critical path for correctness: a logging
failure is reported, not raised into the answer.

What to watch first, in the absence of ground truth: the verifier's drop rate (invented
quotes), the abstention rate, flag rates, errors, latency and cost. Thresholds are
starting points, set from the evaluation runs, not tuned on production traffic.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.judge import is_flagged

# Alert thresholds (environment overrides, e.g. DIARY_AGENT_ALERT_DROP_RATE=0.3).
DEFAULT_THRESHOLDS = {
    "drop_rate": 0.20,        # dropped / (kept + dropped) claims
    "error_rate": 0.20,       # failed asks / all asks
    "p95_latency_s": 90.0,
    "min_requests": 5,        # a rate alert needs at least this many asks in the window
}


def thresholds() -> dict:
    out = dict(DEFAULT_THRESHOLDS)
    for key in out:
        env = os.environ.get(f"DIARY_AGENT_ALERT_{key.upper()}")
        if env:
            out[key] = type(out[key])(env)
    return out


class RequestLog:
    def __init__(self, reports_dir: Path):
        self.dir = Path(reports_dir)
        self.path = self.dir / "requests.jsonl"
        self.traces = self.dir / "traces"

    def _append(self, event: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event},
                               ensure_ascii=False) + "\n")

    def ask(self, answer_id: str, question: str, result, *, retriever: str, judge: bool,
            session_id: str, turn: int, latency_s: float, cost: float | None, model: str | None) -> None:
        kept, dropped = len(result.claims), len(result.dropped)
        self._append({
            "type": "ask", "id": answer_id, "session": session_id, "turn": turn, "model": model,
            "retriever": retriever, "judge": judge, "question_chars": len(question),
            "finished": result.finished, "kept": kept, "dropped": dropped,
            # Abstained means the model submitted nothing; "every claim dropped" is a failure, not an abstention.
            "abstained": result.finished and kept == 0 and dropped == 0,
            "code_flagged": sum(1 for c in result.claims if "code_check" in c),
            "judge_flagged": sum(1 for c in result.claims if "judge" in c and is_flagged(c["judge"])),
            "steps": result.steps, "tool_calls": result.tool_calls,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "cache_read_tokens": result.cache_read_tokens, "context_chars": result.context_chars,
            "cost_usd": cost, "latency_s": round(latency_s, 2),
        })
        self.traces.mkdir(parents=True, exist_ok=True)
        (self.traces / f"{answer_id}.json").write_text(json.dumps(
            {"id": answer_id, "question": question, "trace": result.trace,
             "claims": result.claims, "dropped": result.dropped}, indent=1, ensure_ascii=False), encoding="utf-8")

    def error(self, question: str, status: int, detail: str, latency_s: float) -> None:
        self._append({"type": "error", "question_chars": len(question), "status": status,
                      "detail": detail[:200], "latency_s": round(latency_s, 2)})

    def review(self, answer_id: str, released: bool, approved: int, rejected: int, reviewer: str) -> None:
        self._append({"type": "review", "id": answer_id, "released": released,
                      "approved": approved, "rejected": rejected, "reviewer": reviewer})

    def events(self, since: datetime | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if since is None or datetime.fromisoformat(ev["ts"]) >= since:
                out.append(ev)
        return out


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(p * (len(s) - 1))))], 2)


def aggregate(events: list[dict], window_hours: float, limits: dict | None = None) -> dict:
    """Counts, rates, latency and cost over the events, plus the alerts they trigger."""
    limits = limits or thresholds()
    asks = [e for e in events if e["type"] == "ask"]
    errors = [e for e in events if e["type"] == "error"]
    reviews = [e for e in events if e["type"] == "review"]
    kept = sum(e["kept"] for e in asks)
    dropped = sum(e["dropped"] for e in asks)
    n = len(asks)
    lat = [e["latency_s"] for e in asks]
    m = {
        "window_hours": window_hours, "asks": n, "errors": len(errors),
        "error_rate": round(len(errors) / (n + len(errors)), 3) if n + len(errors) else None,
        "claims_kept": kept, "claims_dropped": dropped,
        "drop_rate": round(dropped / (kept + dropped), 3) if kept + dropped else None,
        "abstain_rate": round(sum(e["abstained"] for e in asks) / n, 3) if n else None,
        "unfinished": sum(1 for e in asks if not e["finished"]),
        "code_flagged": sum(e["code_flagged"] for e in asks),
        "judge_flagged": sum(e["judge_flagged"] for e in asks),
        "follow_ups": sum(1 for e in asks if e["turn"] > 1),
        "tokens": sum(e["input_tokens"] + e["output_tokens"] for e in asks),
        "cache_read_share": (round(sum(e["cache_read_tokens"] for e in asks) / sum(e["input_tokens"] for e in asks), 3)
                             if sum(e["input_tokens"] for e in asks) else None),
        "cost_usd": round(sum(e["cost_usd"] or 0 for e in asks), 4),
        "latency_p50_s": _pct(lat, 0.5), "latency_p95_s": _pct(lat, 0.95),
        "reviews": {"released": sum(1 for r in reviews if r["released"]),
                    "not_released": sum(1 for r in reviews if not r["released"]),
                    "approved": sum(r["approved"] for r in reviews), "rejected": sum(r["rejected"] for r in reviews)},
        "by_retriever": {},
    }
    for r in sorted({e["retriever"] for e in asks}):
        sub = [e for e in asks if e["retriever"] == r]
        m["by_retriever"][r] = {"asks": len(sub),
                                "mean_tokens": round(statistics.mean(e["input_tokens"] + e["output_tokens"] for e in sub)),
                                "mean_steps": round(statistics.mean(e["steps"] for e in sub), 1)}
    alerts = []
    if n >= limits["min_requests"]:
        if m["drop_rate"] is not None and m["drop_rate"] > limits["drop_rate"]:
            alerts.append({"metric": "drop_rate", "value": m["drop_rate"], "threshold": limits["drop_rate"],
                           "meaning": "the model is submitting quotes the verifier cannot find"})
        if m["latency_p95_s"] is not None and m["latency_p95_s"] > limits["p95_latency_s"]:
            alerts.append({"metric": "latency_p95_s", "value": m["latency_p95_s"], "threshold": limits["p95_latency_s"],
                           "meaning": "answers are taking too long"})
    if n + len(errors) >= limits["min_requests"] and m["error_rate"] and m["error_rate"] > limits["error_rate"]:
        alerts.append({"metric": "error_rate", "value": m["error_rate"], "threshold": limits["error_rate"],
                       "meaning": "requests are failing (model, key or embedding errors)"})
    m["alerts"] = alerts
    m["thresholds"] = limits
    return m


def metrics(log: RequestLog, window_hours: float = 24.0) -> dict:
    since = datetime.now(timezone.utc) - timedelta(hours=window_hours)
    return aggregate(log.events(since), window_hours)
