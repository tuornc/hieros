import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

from scripts import BUGGY, FIXED, OK, RESEARCH, SOFTWARE, TESTS, files  # noqa: E402

from hieros import build_orchestrator  # noqa: E402
from hieros.agents.base import AgentContext  # noqa: E402
from hieros.agents.engineering import TestingAgent  # noqa: E402
from hieros.agents.research import WriterAgent  # noqa: E402
from hieros.agents.supervisor import validate_plan  # noqa: E402
from hieros.eval.metrics import compute_metrics  # noqa: E402
from hieros.kernel.budget import BudgetExceeded, CostGovernor  # noqa: E402
from hieros.llm.providers import ScriptedProvider  # noqa: E402
from hieros.observability.replay import ReplayProvider  # noqa: E402
from hieros.schemas import FilesOutput, Plan, ReportOutput, Task  # noqa: E402
from hieros.verification.sandbox import run_unittests  # noqa: E402

SOURCES = {f"S{i}": p.read_text() for i, p in
           enumerate(sorted((ROOT / "examples" / "sources").glob("*.md")), 1)}


def system(script, **kwargs):
    kwargs.setdefault("allow_execution", True)
    return build_orchestrator({"scripted": ScriptedProvider(script)}, **kwargs)


class BudgetTests(unittest.TestCase):
    def test_reservation_blocks_overspend(self):
        governor = CostGovernor(limit_usd=1.0, max_calls=2)
        self.assertTrue(governor.reserve(0.8))
        self.assertFalse(governor.reserve(0.3))
        governor.settle(0.8, 0.1)
        self.assertTrue(governor.reserve(0.3))
        with self.assertRaises(BudgetExceeded):
            governor.reserve(0.0)


class PlanTests(unittest.TestCase):
    def test_code_requires_tests_and_cycles_fail(self):
        agents = system({}).agents
        lone = Plan.model_validate({"tasks": [{"id": "a", "agent": "code", "instruction": "x"}]})
        self.assertTrue(validate_plan(lone, agents, {}))
        cycle = Plan.model_validate({"tasks": [
            {"id": "a", "agent": "testing", "instruction": "x", "depends_on": ["a"]}]})
        self.assertTrue(validate_plan(cycle, agents, {}))


class CheckTests(unittest.IsolatedAsyncioTestCase):
    ctx = AgentContext("goal", Task(id="t", agent="testing", instruction="x"))

    async def test_async_test_methods_are_accepted(self):
        source = ("import unittest\nclass T(unittest.IsolatedAsyncioTestCase):\n"
                  "    async def test_a(self): pass\n")
        output = FilesOutput.model_validate(files("test_a.py", source))
        self.assertTrue((await TestingAgent().check(output, self.ctx)).passed)

    async def test_text_under_a_heading_needs_a_citation(self):
        output = ReportOutput(report="Fact [S1].\n\n## Risks\nNo source here.")
        result = await WriterAgent().check(output, self.ctx)
        self.assertTrue(any("uncited" in issue for issue in result.issues))


class SandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_pass_timeout_skip_and_bad_path(self):
        good = await run_unittests({"slug.py": FIXED, "test_slug.py": TESTS})
        self.assertTrue(good.passed, good.output)
        hang = await run_unittests({"test_x.py": "while True: pass"}, timeout_s=1)
        self.assertFalse(hang.passed)
        skip = ("import unittest\nclass T(unittest.TestCase):\n"
                "    @unittest.skip('no')\n    def test_a(self): pass\n")
        self.assertFalse((await run_unittests({"test_x.py": skip})).passed)
        self.assertFalse((await run_unittests({"../x.py": ""})).passed)


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_after_real_test_failure_then_replay(self):
        first = system(SOFTWARE)
        result = await first.run("slugify")
        self.assertTrue(result.succeeded, result.issues)
        self.assertEqual(compute_metrics(first.tracer.events)["check_rejections"], 1)
        replay = build_orchestrator({"replay": ReplayProvider(first.tracer.events)},
                                    allow_execution=True)
        again = await replay.run("slugify")
        self.assertTrue(again.succeeded, again.issues)

    async def test_fabricated_quote_is_caught(self):
        run = system(RESEARCH, sources=SOURCES)
        result = await run.run("cache")
        self.assertTrue(result.succeeded, result.issues)
        self.assertEqual(compute_metrics(run.tracer.events)["ungrounded_citations"], 1)

    async def test_fails_closed_without_execution(self):
        script = {**SOFTWARE, "supervisor": SOFTWARE["supervisor"],
                  "code": [files("slug.py", FIXED)] * 3}
        result = await system(script, allow_execution=False).run("slugify")
        self.assertFalse(result.succeeded)

    async def test_critic_rejection_blocks_success(self):
        no = {"approved": False, "score": 0.1, "issues": ["misses requirement"]}
        script = {**SOFTWARE, "critic": [OK, no, no, no], "code": [files("slug.py", FIXED)] * 3}
        result = await system(script).run("slugify")
        self.assertFalse(result.succeeded)

    async def test_failed_task_is_replaced_by_a_new_plan(self):
        second_plan = {"tasks": [{"id": "t3", "agent": "code", "instruction": "Try again",
                                  "depends_on": ["t1"]}]}
        script = {**SOFTWARE, "supervisor": [*SOFTWARE["supervisor"], second_plan],
                  "code": [files("slug.py", BUGGY)] * 3 + [files("slug.py", FIXED)]}
        run = system(script)
        result = await run.run("slugify")
        self.assertTrue(result.succeeded, result.issues)
        self.assertEqual([r.task.id for r in result.results], ["t1", "t3"])
        self.assertEqual(compute_metrics(run.tracer.events)["replans"], 1)

    async def test_call_limit_ends_the_run_cleanly(self):
        run = system(SOFTWARE)
        run.router.governor.max_calls = 2
        result = await run.run("slugify")
        self.assertFalse(result.succeeded)
        self.assertIn("call limit", " ".join(result.issues))

if __name__ == "__main__":
    unittest.main()
