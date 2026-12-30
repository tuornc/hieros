"""Turn free text into validated Pydantic objects, with bounded repair."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from hieros.llm.base import LLMError, LLMRequest
from hieros.llm.router import ModelRouter
from hieros.schemas import Tier

M = TypeVar("M", bound=BaseModel)


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text`` (tolerates code fences and prose)."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise ValueError("no JSON object found")


async def complete_structured(
    router: ModelRouter,
    model_cls: type[M],
    *,
    role: str,
    task_id: str,
    system: str,
    prompt: str,
    tier: Tier,
    avoid: str | None = None,
) -> tuple[M, str]:
    """Return ``(parsed, provider_name)``."""
    schema = json.dumps(model_cls.model_json_schema())
    system += f"\nReply with one JSON object matching this schema, and nothing else:\n{schema}"
    error = ""
    for _ in range(2):
        request = LLMRequest(role, system, prompt + error, task_id)
        response, spec = await router.complete(request, tier, avoid)
        if response.stop_reason != "end":
            raise LLMError(f"model response was {response.stop_reason}")
        try:
            return model_cls.model_validate(extract_json(response.text)), spec.provider
        except (ValueError, ValidationError) as exc:
            error = f"\n\nYour last reply was invalid ({str(exc)[:500]}). Return valid JSON."
    raise LLMError(f"{role} did not return valid {model_cls.__name__}")
