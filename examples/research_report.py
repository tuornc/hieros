"""Research a question over a document library and write a cited report."""

import asyncio

from _common import ROOT, arguments, providers, report
from scripts import RESEARCH

from hieros import build_orchestrator

GOAL = "Should we roll out a semantic cache for support? Cover savings and risks."


async def main() -> None:
    args = arguments()
    folder = ROOT / "examples" / "sources"
    sources = {f"S{i}": f.read_text(encoding="utf-8")
               for i, f in enumerate(sorted(folder.glob("*.md")), 1)}
    trace = ROOT / "traces" / "research.jsonl"
    system = build_orchestrator(providers(args.live, RESEARCH), sources=sources,
                                trace_path=trace)
    result = await system.run(GOAL)
    report(result, trace)
    for r in result.results:
        if r.task.agent == "writer" and r.output:
            print("\n" + r.output["report"])
    raise SystemExit(0 if result.succeeded else 1)


if __name__ == "__main__":
    asyncio.run(main())
