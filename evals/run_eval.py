"""Score the system against hidden tests the agents never see.

The key number is the false-accept rate: runs Hieros called successful that
fail the hidden tests. Offline mode only demonstrates the harness.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from scripts import BUGGY, FIXED, OK, SOFTWARE, TESTS, files  # noqa: E402

from hieros import build_orchestrator  # noqa: E402
from hieros.eval.metrics import compute_metrics  # noqa: E402
from hieros.factory import providers_from_env  # noqa: E402
from hieros.llm.providers import ScriptedProvider  # noqa: E402
from hieros.verification.sandbox import run_unittests  # noqa: E402

GOAL = ("Add slugify(text, max_length=80) in slug.py: lowercase, hyphen-separated, "
        "URL-safe, never longer than max_length, no leading or trailing hyphen.")

HIDDEN = '''import unittest
from slug import slugify


class Hidden(unittest.TestCase):
    def test_limits(self):
        for n in range(1, 15):
            out = slugify("  Alpha beta -- gamma ", max_length=n)
            self.assertLessEqual(len(out), n)
            self.assertFalse(out.startswith("-") or out.endswith("-"))
'''

WEAK = "\n".join(TESTS.split("    def test_truncation")[0].splitlines()) + "\n"

SCENARIOS = {
    "correct_first_try": {**SOFTWARE, "code": [files("slug.py", FIXED)]},
    "bug_caught_then_fixed": SOFTWARE,
    "weak_tests_let_bug_through": {
        **SOFTWARE, "testing": [files("test_slug.py", WEAK)],
        "code": [files("slug.py", BUGGY)], "critic": [OK, OK, OK],
    },
}


async def main() -> None:
    live = "--live" in sys.argv
    if live and "--allow-exec" not in sys.argv:
        raise SystemExit("--live runs model-written code: add --allow-exec inside a sandbox.")
    names = [f"live_trial_{i}" for i in range(1, 4)] if live else list(SCENARIOS)
    accepted = correct = false_accepts = 0
    for name in names:
        provs = providers_from_env() if live else {"scripted": ScriptedProvider(SCENARIOS[name])}
        system = build_orchestrator(provs, allow_execution=True)
        result = await system.run(GOAL)
        produced = {f["path"]: f["content"] for r in result.results
                    if r.task.agent == "code" and r.output for f in r.output["files"]}
        truth = (await run_unittests({**produced, "test_hidden.py": HIDDEN})).passed
        accepted += result.succeeded
        correct += truth
        false_accepts += result.succeeded and not truth
        m = compute_metrics(system.tracer.events)
        print(f"{name:30} accepted={result.succeeded!s:5} hidden_pass={truth!s:5} "
              f"calls={m['llm_calls']} rejections={m['check_rejections']} "
              f"cost=${m['cost_usd']:.4f} time={m['wall_time_s']}s")
    print(f"\nhidden-test success: {correct}/{len(names)}")
    print(f"false accepts: {false_accepts}/{accepted} accepted runs")


if __name__ == "__main__":
    asyncio.run(main())
