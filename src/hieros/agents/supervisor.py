"""Supervisor: decomposes goals into a validated task graph, and replans on failure."""

from __future__ import annotations

import json

from hieros.agents.base import SAFETY, Agent
from hieros.llm.base import LLMError
from hieros.llm.router import ModelRouter
from hieros.llm.structured import complete_structured
from hieros.schemas import Plan, Tier


def validate_plan(plan: Plan, agents: dict[str, Agent], done: dict[str, str]) -> list[str]:
    """Check ids, agent names, required roles and acyclicity. ``done`` maps id -> agent."""
    ids = [t.id for t in plan.tasks]
    issues = [] if plan.tasks else ["plan is empty"]
    if len(set(ids)) != len(ids) or set(ids) & set(done):
        issues.append("task ids must be unique and new")
    role_of = {**done, **{t.id: t.agent for t in plan.tasks}}
    for task in plan.tasks:
        if task.agent not in agents:
            issues.append(f"{task.id}: unknown agent {task.agent!r}")
            continue
        unknown = [d for d in task.depends_on if d not in role_of]
        issues += [f"{task.id}: unknown dependency {d}" for d in unknown]
        have = {role_of.get(d) for d in task.depends_on}
        issues += [f"{task.id}: {task.agent} must depend on a {r} task"
                   for r in agents[task.agent].requires if r not in have]
    resolved = set(done)
    pending = list(plan.tasks)
    while ready := [t for t in pending if set(t.depends_on) <= resolved]:
        resolved |= {t.id for t in ready}
        pending = [t for t in pending if t.id not in resolved]
    if pending:
        issues.append("plan has a dependency cycle or unreachable task")
    return issues


class Supervisor:
    system_prompt = (
        "You are a supervisor. Split the goal into the fewest tasks that the listed agents "
        "can do, with concrete, checkable acceptance criteria. " + SAFETY
    )

    def __init__(self, tier: Tier = Tier.STANDARD) -> None:
        self.tier = tier

    async def plan(
        self, router: ModelRouter, goal: str, agents: dict[str, Agent], *,
        lessons: list[str], done: dict[str, str], failures: dict[str, list[str]],
        must_include: set[str],
    ) -> Plan:
        base = {
            "goal": goal,
            "agents": {n: {"does": a.description, "requires": list(a.requires)}
                       for n, a in agents.items()},
            "past_lessons": lessons,
            "completed_tasks": done,
            "failures_to_work_around": failures,
            "plan_must_use_agents": sorted(must_include),
        }
        issues: list[str] = []
        for attempt in range(2):
            plan, _ = await complete_structured(
                router, Plan, role="supervisor", task_id="", system=self.system_prompt,
                prompt=json.dumps({**base, "fix": issues}, sort_keys=True),
                tier=Tier(min(self.tier + attempt, Tier.PREMIUM)),
            )
            issues = validate_plan(plan, agents, done)
            missing = must_include - {t.agent for t in plan.tasks}
            if missing:  # don't let a replan pass by doing less
                issues.append(f"plan dropped required work: {sorted(missing)}")
            if not issues:
                return plan
        raise LLMError(f"invalid plan: {issues}")
