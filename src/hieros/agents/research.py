"""Research and writer agents. Quotes and citations are checked in code."""

from __future__ import annotations

import json
import re

from hieros.agents.base import SAFETY, Agent, AgentContext
from hieros.memory.long_term import hashing_embedder, similarity
from hieros.schemas import CheckResult, ReportOutput, ResearchOutput, Tier


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


class ResearchAgent(Agent):
    name = "research"
    description = "Extracts claims, each backed by a verbatim quote, from the source library."
    system_prompt = (
        "You extract findings from the given sources only. Each quote must be copied "
        "verbatim from the cited source. " + SAFETY
    )
    output_model = ResearchOutput
    tier = Tier.CHEAP

    def __init__(self, sources: dict[str, str], top_k: int = 4) -> None:
        self.sources = sources
        self.top_k = top_k

    def _relevant(self, ctx: AgentContext) -> dict[str, str]:
        query = hashing_embedder(ctx.task.instruction)
        ranked = sorted(self.sources, reverse=True,
                        key=lambda s: similarity(query, hashing_embedder(self.sources[s])))
        return {s: self.sources[s] for s in ranked[: self.top_k]}

    def build_prompt(self, ctx: AgentContext) -> str:
        return super().build_prompt(ctx) + "\nSOURCES:\n" + json.dumps(self._relevant(ctx))

    async def check(self, output: ResearchOutput, ctx: AgentContext) -> CheckResult:
        issues = []
        for f in output.findings:
            quote = _normalise(f.quote)
            if len(quote) < 15 or quote not in _normalise(self.sources.get(f.source_id, "")):
                issues.append(f"quote not found in {f.source_id}: {f.quote[:100]!r}")
        ungrounded = len(issues)
        if not output.findings:
            issues.append("no findings")
        return CheckResult(passed=not issues, issues=issues, ungrounded=ungrounded,
                           evidence=json.dumps(self._relevant(ctx)))


class WriterAgent(Agent):
    name = "writer"
    description = "Writes a Markdown report from 'research' dependencies, citing [source_id]."
    system_prompt = (
        "You write a concise Markdown report using only upstream findings. Every paragraph "
        "that is not a heading must cite source ids like [S1]. " + SAFETY
    )
    output_model = ReportOutput
    requires = ("research",)

    async def check(self, output: ReportOutput, ctx: AgentContext) -> CheckResult:
        known = {f["source_id"] for r in ctx.dependencies.values() if r.output
                 for f in r.output.get("findings", [])}
        cited = set(re.findall(r"\[(S\d+)\]", output.report))
        issues = [f"citation [{c}] has no verified finding" for c in sorted(cited - known)]
        unknown = len(issues)
        for paragraph in output.report.split("\n\n"):
            # A heading may sit directly on top of its text, so drop heading lines only.
            body = "\n".join(line for line in paragraph.splitlines()
                             if not line.lstrip().startswith("#")).strip()
            if body and not re.search(r"\[S\d+\]", body):
                issues.append(f"uncited paragraph: {body[:80]!r}")
        if not cited:
            issues.append("report cites nothing")
        return CheckResult(passed=not issues, issues=issues, ungrounded=unknown)
