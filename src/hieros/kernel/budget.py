"""Cost governor: reserve before spending so concurrent agents cannot overshoot."""

from __future__ import annotations


class BudgetExceeded(Exception):
    pass


class CostGovernor:
    """Tracks spend against a USD cap and a call cap.

    Methods never await, so each is atomic under asyncio. The cap is only as
    exact as the pre-call token estimate.
    """

    def __init__(self, limit_usd: float = 1.0, max_calls: int = 50) -> None:
        self.limit_usd = limit_usd
        self.max_calls = max_calls
        self.spent = 0.0
        self.reserved = 0.0
        self.calls = 0

    @property
    def remaining(self) -> float:
        return self.limit_usd - self.spent - self.reserved

    def reserve(self, amount: float) -> bool:
        """Hold ``amount``; return False if unaffordable."""
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"call limit of {self.max_calls} reached")
        if amount > self.remaining:
            return False
        self.reserved += amount
        self.calls += 1
        return True

    def settle(self, held: float, actual: float) -> None:
        self.reserved -= held
        self.spent += actual
