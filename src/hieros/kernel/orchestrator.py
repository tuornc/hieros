"""Main loop: plan, run tasks, verify, retry, and replan once if needed."""

from __future__ import annotations

import asyncio

from hieros.agents.base import Agent, AgentContext
from hieros.agents.critic import CriticAgent
from hieros.agents.supervisor import Supervisor
from hieros.kernel.budget import BudgetExceeded
from hieros.llm.base import LLMError
from hieros.llm.router import ModelRouter
from hieros.llm.structured import complete_structured
from hieros.memory.blackboard import Blackboard
from hieros.memory.manager import MemoryManager
from hieros.schemas import RunResult, Task, TaskResult, TaskStatus, Tier


class Orchestrator:
    """One instance per run: it owns that run's blackboard, budget and trace."""

    def __init__(
        self,
        router: ModelRouter,
        agents: dict[str, Agent],
        *,
        supervisor: Supervisor | None = None,
        critic: CriticAgent | None = None,
        memory: MemoryManager | None = None,
        max_attempts: int = 3,
        max_replans: int = 1,
        concurrency: int = 3,
    ) -> None:
        self.router = router
        self.agents = agents
        self.supervisor = supervisor or Supervisor()
        self.critic = critic or CriticAgent()
        self.memory = memory or MemoryManager()
        self.tracer = router.tracer
        self.blackboard = Blackboard()
        self.max_attempts = max_attempts
        self.max_replans = max_replans
        self._slots = asyncio.Semaphore(concurrency)
        self._used = False

    async def run(self, goal: str) -> RunResult:
        if self._used:
            raise RuntimeError("create a new Orchestrator for each run")
        self._used = True
        self.tracer.emit("run.start", goal=goal)
        lessons = self.memory.recall(goal)
        self.tracer.emit("memory.recall", lessons=lessons)
        results: dict[str, TaskResult] = {}
        issues: list[str] = []
        try:
            await self._plan_and_execute(goal, lessons, results)
            issues = await self._review_goal(goal, results)
        except (BudgetExceeded, LLMError) as exc:
            issues = [str(exc)]
        run = RunResult(
            run_id=self.tracer.run_id, goal=goal, succeeded=not issues,
            results=list(results.values()), issues=issues,
            cost_usd=self.router.governor.spent, llm_calls=self.router.governor.calls,
        )
        self.memory.remember(run)
        self.tracer.emit("run.end", succeeded=run.succeeded, issues=issues,
                         cost_usd=run.cost_usd)
        return run

    async def _plan_and_execute(
        self, goal: str, lessons: list[str], results: dict[str, TaskResult]
    ) -> None:
        failures: dict[str, list[str]] = {}
        must: set[str] = set()
        broken: list[TaskResult] = []
        for round_number in range(self.max_replans + 1):
            done = {k: r.task.agent for k, r in results.items()
                    if r.status == TaskStatus.SUCCEEDED}
            plan = await self.supervisor.plan(
                self.router, goal, self.agents, lessons=lessons, done=done,
                failures=failures, must_include=must,
            )
            for r in broken:  # superseded only once a valid new plan exists
                del results[r.task.id]
            self.tracer.emit("plan.created", round=round_number,
                             tasks=[t.model_dump() for t in plan.tasks])
            broken = await self._execute_graph(goal, plan.tasks, results)
            if not broken or round_number == self.max_replans:
                return
            failures = {r.task.id: r.issues for r in broken}
            must = {r.task.agent for r in broken}

    async def _execute_graph(
        self, goal: str, tasks: list[Task], results: dict[str, TaskResult]
    ) -> list[TaskResult]:
        """Run tasks in dependency waves; return those that did not succeed."""
        pending = {t.id: t for t in tasks}
        while pending:
            ready = [t for t in pending.values() if all(d in results for d in t.depends_on)]
            finished = await asyncio.gather(*(self._execute(goal, t) for t in ready))
            for result in finished:
                del pending[result.task.id]
                results[result.task.id] = result
                self.blackboard.post(f"task/{result.task.id}", result, result.task.agent)
        return [results[t.id] for t in tasks if results[t.id].status != TaskStatus.SUCCEEDED]

    async def _execute(self, goal: str, task: Task) -> TaskResult:
        dependencies = {d: self.blackboard.get(f"task/{d}") for d in task.depends_on}
        if any(r.status != TaskStatus.SUCCEEDED for r in dependencies.values()):
            return TaskResult(task=task, status=TaskStatus.SKIPPED, issues=["dependency failed"])
        agent = self.agents[task.agent]
        ctx = AgentContext(goal, task, dependencies)
        attempts = 0
        async with self._slots:
            self.tracer.emit("task.start", task_id=task.id, agent=agent.name)
            while attempts < self.max_attempts:
                attempts += 1
                try:
                    if await self._attempt(agent, ctx, attempts):
                        return self._finish(task, TaskStatus.SUCCEEDED, ctx, attempts)
                except BudgetExceeded as exc:
                    ctx.feedback = [str(exc)]
                    break
                except Exception as exc:  # one agent's crash must not kill the run
                    ctx.feedback = [f"{type(exc).__name__}: {exc}"]
                    self.tracer.emit("task.error", task_id=task.id, error=repr(exc))
            return self._finish(task, TaskStatus.FAILED, ctx, attempts)

    async def _attempt(self, agent: Agent, ctx: AgentContext, attempt: int) -> bool:
        """Produce, check, then critique. Each retry escalates one model tier."""
        output, provider = await complete_structured(
            self.router, agent.output_model, role=agent.name, task_id=ctx.task.id,
            system=agent.system_prompt, prompt=agent.build_prompt(ctx),
            tier=Tier(min(agent.tier + attempt - 1, Tier.PREMIUM)),
        )
        ctx.previous = output.model_dump(mode="json")
        check = await agent.check(output, ctx)
        self.tracer.emit("check.result", task_id=ctx.task.id, attempt=attempt,
                         passed=check.passed, issues=check.issues, ungrounded=check.ungrounded)
        if not check.passed:
            ctx.feedback = check.issues
            return False
        verdict = await self.critic.review(
            self.router, task_id=ctx.task.id, requirement=f"{ctx.goal}\n{ctx.task.instruction}",
            criteria=ctx.task.acceptance_criteria, output=ctx.previous,
            evidence=check.evidence, avoid=provider,
        )
        accepted = self.critic.accepts(verdict)
        self.tracer.emit("critic.verdict", task_id=ctx.task.id, attempt=attempt,
                         accepted=accepted, score=verdict.score, issues=verdict.issues)
        ctx.feedback = [] if accepted else verdict.issues or ["rejected by critic"]
        return accepted

    def _finish(
        self, task: Task, status: TaskStatus, ctx: AgentContext, attempts: int
    ) -> TaskResult:
        self.tracer.emit("task.end", task_id=task.id, status=status.value, attempts=attempts)
        return TaskResult(
            task=task, status=status, attempts=attempts, issues=ctx.feedback,
            output=ctx.previous if status == TaskStatus.SUCCEEDED else None,
        )

    async def _review_goal(self, goal: str, results: dict[str, TaskResult]) -> list[str]:
        """Catch plans whose tasks all pass but do not add up to the goal."""
        broken = [f"{k}: {r.status.value}: {r.issues}" for k, r in results.items()
                  if r.status != TaskStatus.SUCCEEDED]
        if broken:
            return broken
        verdict = await self.critic.review(
            self.router, task_id="goal", requirement=goal, criteria=[],
            output={k: r.output for k, r in results.items()},
        )
        accepted = self.critic.accepts(verdict)
        self.tracer.emit("goal.review", accepted=accepted, issues=verdict.issues)
        return [] if accepted else verdict.issues or ["goal review rejected the result"]
