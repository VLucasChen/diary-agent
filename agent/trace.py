"""Print an agent trace: what the model did at each step, and what each tool returned."""
from __future__ import annotations


def format_trace(trace: list) -> str:
    lines = []
    for rec in trace:
        cached = rec.get("cache_read_tokens")
        lines.append(f"step {rec['step']}  model {rec['model_ms']} ms, "
                     f"{rec['input_tokens']} in" + (f" ({cached} from cache)" if cached else "")
                     + f" / {rec['output_tokens']} out tokens")
        for call in rec["calls"]:
            args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items() if v not in ("", None))
            lines.append(f"  {call['tool']}({args})")
            lines.append(f"    -> {call['outcome']}")
        if "stopped_without_submit" in rec:
            lines.append(f"  stopped without submitting: {rec['stopped_without_submit']!r}")
        if rec.get("hit_step_limit"):
            lines.append("  hit the step limit without submitting")
    return "\n".join(lines)
