"""Model routing: tier choice, escalation, budget degradation and failover."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from hieros.kernel.budget import BudgetExceeded, CostGovernor
from hieros.llm.base import LLMError, LLMProvider, LLMRequest, LLMResponse
from hieros.llm.catalog import DEFAULT_CATALOG, ModelSpec
from hieros.observability.tracer import Tracer
from hieros.schemas import Tier


class ModelRouter:
    def __init__(
        self,
        providers: dict[str, LLMProvider],
        governor: CostGovernor,
        tracer: Tracer,
        catalog: Sequence[ModelSpec] = DEFAULT_CATALOG,
        timeout_s: float = 300.0,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers
        self.governor = governor
        self.tracer = tracer
        self.catalog = tuple(catalog)
        self.timeout_s = timeout_s

    def candidates(self, tier: Tier, avoid: str | None = None) -> list[ModelSpec]:
        """Models at ``tier`` or below, best tier first. ``avoid`` goes last within a tier."""
        if self.governor.remaining < 0.25 * self.governor.limit_usd:
            tier = min(tier, Tier.STANDARD)
        order = sorted(self.providers, key=lambda name: name == avoid)
        specs = [s for s in self.catalog if s.provider in order and s.tier <= tier]
        return sorted(specs, key=lambda s: (-s.tier, order.index(s.provider)))

    async def complete(
        self, request: LLMRequest, tier: Tier, avoid: str | None = None
    ) -> tuple[LLMResponse, ModelSpec]:
        last_error: Exception | None = None
        estimate_in = (len(request.system) + len(request.prompt)) // 3 + 50
        specs = self.candidates(tier, avoid)
        if not specs:
            raise LLMError(f"no catalog entry for providers {sorted(self.providers)}")
        for spec in specs:
            held = spec.cost(estimate_in, request.max_tokens)
            if not self.governor.reserve(held):
                continue
            start = asyncio.get_running_loop().time()
            actual = 0.0
            try:
                response = await asyncio.wait_for(
                    self.providers[spec.provider].complete(spec.model, request), self.timeout_s
                )
                actual = spec.cost(response.input_tokens, response.output_tokens)
            except Exception as exc:  # any vendor failure triggers failover
                last_error = exc
                self.tracer.emit("llm.error", model=spec.model, role=request.role, error=repr(exc))
                continue
            finally:
                self.governor.settle(held, actual)
            self.tracer.emit(
                "llm.call",
                role=request.role,
                task_id=request.task_id,
                provider=spec.provider,
                model=spec.model,
                system=request.system,
                prompt=request.prompt,
                response=response.text,
                stop_reason=response.stop_reason,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                cost_usd=actual,
                latency_s=asyncio.get_running_loop().time() - start,
            )
            return response, spec
        if last_error is None:
            raise BudgetExceeded(f"no model affordable with ${self.governor.remaining:.4f} left")
        raise LLMError(f"all candidate models failed: {last_error!r}")
