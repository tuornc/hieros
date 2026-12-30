"""Shared example plumbing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hieros.eval.metrics import compute_metrics  # noqa: E402
from hieros.factory import providers_from_env  # noqa: E402
from hieros.llm.providers import ScriptedProvider  # noqa: E402
from hieros.observability.tracer import load_trace  # noqa: E402
from hieros.schemas import RunResult  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="use real models (costs money)")
    parser.add_argument("--allow-exec", action="store_true", help="run model-written code")
    return parser.parse_args()


def providers(live: bool, script: dict) -> dict:
    if live:
        return providers_from_env()
    print("OFFLINE DEMO: model replies are scripted; checks and tests run for real.\n")
    return {"scripted": ScriptedProvider(script)}


def report(result: RunResult, trace: Path) -> None:
    for r in result.results:
        print(f"  [{r.status.value}] {r.task.id} ({r.task.agent}) attempts={r.attempts}")
    print(f"succeeded={result.succeeded} issues={result.issues}")
    for name, value in compute_metrics(load_trace(trace)).items():
        print(f"  {name}: {value}")
    print(f"trace: {trace}")
