"""Memory Manager: decides what is worth keeping."""

from __future__ import annotations

from hieros.memory.long_term import LongTermMemory
from hieros.schemas import RunResult


class MemoryManager:
    """Writes only after verified success, to limit memory poisoning."""

    def __init__(self, store: LongTermMemory | None = None) -> None:
        self.store = store or LongTermMemory()

    def recall(self, goal: str) -> list[str]:
        return self.store.search(goal)

    def remember(self, run: RunResult) -> None:
        if run.succeeded:
            route = " -> ".join(r.task.agent for r in run.results)
            self.store.add(f"Goal: {run.goal[:300]} | Verified agent route: {route}")
