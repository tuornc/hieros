"""Vendor adapters. SDKs are imported lazily so each one stays optional."""

from __future__ import annotations

import json
from collections import deque
from typing import Any

from hieros.llm.base import LLMError, LLMRequest, LLMResponse, StopReason


class AnthropicProvider:
    def __init__(self) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic()

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse:
        msg = await self._client.messages.create(
            model=model,
            max_tokens=request.max_tokens,
            system=request.system,
            messages=[{"role": "user", "content": request.prompt}],
        )
        stops: dict[str, StopReason] = {"max_tokens": "truncated", "refusal": "refused"}
        return LLMResponse(
            text="".join(b.text for b in msg.content if b.type == "text"),
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            stop_reason=stops.get(msg.stop_reason or "", "end"),
        )


class OpenAIProvider:
    def __init__(self) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI()

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse:
        resp = await self._client.responses.create(
            model=model,
            instructions=request.system,
            input=request.prompt,
            max_output_tokens=request.max_tokens,
        )
        return LLMResponse(
            text=resp.output_text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason="truncated" if resp.status == "incomplete" else "end",
        )


class OpenAICompatibleProvider:
    """Chat Completions servers such as Ollama or vLLM."""

    def __init__(self, base_url: str, api_key: str = "not-needed") -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse:
        resp = await self._client.chat.completions.create(
            model=model,
            max_tokens=request.max_tokens,
            messages=[
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
        )
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            stop_reason="truncated" if choice.finish_reason == "length" else "end",
        )


class ScriptedProvider:
    """Deterministic offline provider for tests and demos. No model is involved.

    Keys are ``"role:task_id"`` or ``"role"``; values are queues of replies.
    """

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self._script = {key: deque(values) for key, values in script.items()}

    async def complete(self, model: str, request: LLMRequest) -> LLMResponse:
        for key in (f"{request.role}:{request.task_id}", request.role):
            if self._script.get(key):
                reply = self._script[key].popleft()
                return LLMResponse(reply if isinstance(reply, str) else json.dumps(reply))
        raise LLMError(f"no scripted reply for {request.role}:{request.task_id}")
