"""Model catalog. Prices are USD per million tokens, list prices as of December 2026.

Verify them against the vendors' pricing pages before relying on cost figures.
"""

from __future__ import annotations

from dataclasses import dataclass

from hieros.schemas import Tier


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    tier: Tier
    input_price: float
    output_price: float
    long_after: int | None = None  # prompt tokens above which long prices apply
    long_input_price: float = 0.0
    long_output_price: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        long = self.long_after is not None and input_tokens > self.long_after
        in_price = self.long_input_price if long else self.input_price
        out_price = self.long_output_price if long else self.output_price
        return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


DEFAULT_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec("anthropic", "claude-haiku-5-5", Tier.CHEAP, 0.10, 0.50, 100_000, 0.50, 2.50),
    ModelSpec("anthropic", "claude-sonnet-5-6", Tier.STANDARD, 2.0, 10.0),
    ModelSpec("anthropic", "claude-opus-5-6", Tier.PREMIUM, 4.0, 20.0),
    ModelSpec("openai", "gpt-6-luna", Tier.CHEAP, 0.10, 0.50, 272_000, 0.20, 0.75),
    ModelSpec("openai", "gpt-6.2-sol", Tier.STANDARD, 2.0, 10.0, 272_000, 4.0, 15.0),
    ModelSpec("openai", "gpt-6.3-astra", Tier.PREMIUM, 8.0, 40.0, 272_000, 16.0, 60.0),
    *(ModelSpec(p, p, t, 0.0, 0.0) for p in ("scripted", "replay") for t in Tier),
)
