"""Provider-neutral LLM interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

StopReason = Literal["end", "truncated", "refused"]


class LLMError(Exception):
    """A model call failed or returned unusable output."""


@dataclass(frozen=True)
class LLMRequest:
    role: str
    system: str
    prompt: str
    task_id: str = ""
    max_tokens: int = 8000


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: StopReason = "end"


class LLMProvider(Protocol):
    """Implement this to add a vendor."""

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse: ...
