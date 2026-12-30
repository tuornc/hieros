"""Command line: run a goal, summarise a trace, or replay one."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from hieros.eval.metrics import compute_metrics
from hieros.factory import build_orchestrator, providers_from_env
from hieros.memory.long_term import LongTermMemory
from hieros.memory.manager import MemoryManager
from hieros.observability.replay import ReplayProvider
from hieros.observability.tracer import load_trace


def _sources(folder: str | None) -> dict[str, str]:
    files = sorted(Path(folder).glob("*.md")) if folder else []
    return {f"S{i}": f.read_text(encoding="utf-8") for i, f in enumerate(files, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(prog="hieros")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "replay"):
        cmd = sub.add_parser(name)
        cmd.add_argument("target", help="goal text (run) or trace file (replay)")
        cmd.add_argument("--sources", help="folder of .md documents")
        cmd.add_argument("--allow-exec", action="store_true", help="execute generated code")
    sub.choices["run"].add_argument("--budget", type=float, default=1.0)
    sub.add_parser("metrics").add_argument("trace")
    args = parser.parse_args()

    if args.command == "metrics":
        print(json.dumps(compute_metrics(load_trace(args.trace)), indent=2))
        return
    if args.command == "run":
        goal, memory = args.target, MemoryManager(LongTermMemory("hieros_memory.db"))
        system = build_orchestrator(
            providers_from_env(), sources=_sources(args.sources), budget_usd=args.budget,
            allow_execution=args.allow_exec, trace_path="traces/last.jsonl", memory=memory,
        )
    else:
        events = load_trace(args.target)
        goal = next(e["goal"] for e in events if e["event"] == "run.start")
        lessons = next(e["lessons"] for e in events if e["event"] == "memory.recall")
        memory = MemoryManager()
        memory.recall = lambda _: lessons  # type: ignore[method-assign]
        system = build_orchestrator(
            {"replay": ReplayProvider(events)}, sources=_sources(args.sources),
            allow_execution=args.allow_exec, memory=memory,
        )
    result = asyncio.run(system.run(goal))
    print(result.model_dump_json(indent=2))
    raise SystemExit(0 if result.succeeded else 1)


if __name__ == "__main__":
    main()
