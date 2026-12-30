"""Implement a feature from a natural-language request."""

import asyncio

from _common import ROOT, arguments, providers, report
from scripts import SOFTWARE

from hieros import build_orchestrator

GOAL = ("Add slugify(text, max_length=80) in slug.py: lowercase, hyphen-separated, "
        "URL-safe, never longer than max_length, no leading or trailing hyphen.")


async def main() -> None:
    args = arguments()
    if args.live and not args.allow_exec:
        raise SystemExit("--live runs model-written code: add --allow-exec inside a sandbox.")
    trace = ROOT / "traces" / "software.jsonl"
    system = build_orchestrator(providers(args.live, SOFTWARE), allow_execution=True,
                                trace_path=trace)
    result = await system.run(GOAL)
    report(result, trace)
    for r in result.results:
        if r.task.agent == "code" and r.output:
            for f in r.output["files"]:
                print(f"\n--- {f['path']} ---\n{f['content']}")
    raise SystemExit(0 if result.succeeded else 1)


if __name__ == "__main__":
    asyncio.run(main())
