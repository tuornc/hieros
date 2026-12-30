"""Critic/Verifier: judges output in a fresh context, never its author's reasoning."""

from __future__ import annotations

import json

from hieros.agents.base import SAFETY
from hieros.llm.router import ModelRouter
from hieros.llm.structured import complete_structured
from hieros.schemas import Tier, Verdict


class CriticAgent:
    system_prompt = (
        "You are a skeptical verifier. Reject work that misses a requirement, games the "
        "tests, or states anything the evidence does not support. " + SAFETY
    )

    def __init__(self, threshold: float = 0.7, tier: Tier = Tier.STANDARD) -> None:
        self.threshold = threshold
        self.tier = tier

    async def review(
        self, router: ModelRouter, *, task_id: str, requirement: str, criteria: list[str],
        output: object, evidence: str = "", avoid: str | None = None,
    ) -> Verdict:
        prompt = json.dumps({"requirement": requirement, "criteria": criteria,
                             "output": output, "evidence": evidence}, sort_keys=True)
        verdict, _ = await complete_structured(
            router, Verdict, role="critic", task_id=task_id, system=self.system_prompt,
            prompt=prompt, tier=self.tier, avoid=avoid,
        )
        return verdict

    def accepts(self, verdict: Verdict) -> bool:
        return verdict.approved and verdict.score >= self.threshold
