"""Metrics computed from a run's trace."""

from __future__ import annotations

from typing import Any


def compute_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    def of(name: str) -> list[dict[str, Any]]:
        return [e for e in events if e["event"] == name]

    calls, ends, run_end = of("llm.call"), of("task.end"), of("run.end")
    return {
        "succeeded": bool(run_end and run_end[-1]["succeeded"]),
        "tasks_run": len(ends),
        "first_pass_rate": (
            sum(e["status"] == "succeeded" and e["attempts"] == 1 for e in ends) / len(ends)
            if ends else 0.0
        ),
        "check_rejections": sum(not e["passed"] for e in of("check.result")),
        "critic_rejections": sum(not e["accepted"] for e in of("critic.verdict")),
        "ungrounded_citations": sum(e["ungrounded"] for e in of("check.result")),
        "replans": max(len(of("plan.created")) - 1, 0),
        "llm_calls": len(calls),
        "tokens": sum(c["input_tokens"] + c["output_tokens"] for c in calls),
        "cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
        "wall_time_s": round(events[-1]["ts"] - events[0]["ts"], 3) if events else 0.0,
    }
