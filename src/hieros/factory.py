"""Wire up a default system."""

from __future__ import annotations

import os
from pathlib import Path

from hieros.agents.base import Agent
from hieros.agents.engineering import CodeAgent, TestingAgent
from hieros.agents.research import ResearchAgent, WriterAgent
from hieros.kernel.budget import CostGovernor
from hieros.kernel.orchestrator import Orchestrator
from hieros.llm.base import LLMProvider
from hieros.llm.providers import AnthropicProvider, OpenAIProvider
from hieros.llm.router import ModelRouter
from hieros.memory.manager import MemoryManager
from hieros.observability.tracer import Tracer


def providers_from_env() -> dict[str, LLMProvider]:
    providers: dict[str, LLMProvider] = {}
    if os.getenv("ANTHROPIC_API_KEY"):
        providers["anthropic"] = AnthropicProvider()
    if os.getenv("OPENAI_API_KEY"):
        providers["openai"] = OpenAIProvider()
    if not providers:
        raise SystemExit("Set ANTHROPIC_API_KEY and/or OPENAI_API_KEY.")
    return providers


def build_orchestrator(
    providers: dict[str, LLMProvider],
    *,
    sources: dict[str, str] | None = None,
    budget_usd: float = 1.0,
    allow_execution: bool = False,
    trace_path: str | Path | None = None,
    memory: MemoryManager | None = None,
) -> Orchestrator:
    """Research agents are registered only when ``sources`` are supplied."""
    agents: list[Agent] = [TestingAgent(), CodeAgent(allow_execution)]
    if sources:
        agents += [ResearchAgent(sources), WriterAgent()]
    router = ModelRouter(providers, CostGovernor(budget_usd), Tracer(trace_path))
    return Orchestrator(router, {a.name: a for a in agents}, memory=memory)
