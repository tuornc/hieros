"""Replay a run by serving recorded model responses. No API calls are made.

Deterministic checks (including tests) execute again for real.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from typing import Any

from hieros.llm.base import LLMError, LLMRequest, LLMResponse


def _key(role: str, task_id: str, system: str, prompt: str) -> str:
    return hashlib.sha256("\x00".join((role, task_id, system, prompt)).encode()).hexdigest()


class ReplayProvider:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self._calls: defaultdict[str, deque[LLMResponse]] = defaultdict(deque)
        for e in events:
            if e["event"] == "llm.call":
                key = _key(e["role"], e["task_id"], e["system"], e["prompt"])
                self._calls[key].append(LLMResponse(e["response"], stop_reason=e["stop_reason"]))

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse:
        key = _key(request.role, request.task_id, request.system, request.prompt)
        if not self._calls[key]:
            raise LLMError(f"replay diverged at {request.role}:{request.task_id}")
        return self._calls[key].popleft()
