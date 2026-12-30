"""Short-term working memory: an append-only blackboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Entry:
    key: str
    value: Any
    author: str


class Blackboard:
    """Task results are shared through here. Old entries are never overwritten."""

    def __init__(self) -> None:
        self._entries: list[Entry] = []

    def post(self, key: str, value: Any, author: str) -> None:
        self._entries.append(Entry(key, value, author))

    def get(self, key: str) -> Any:
        """Latest value for ``key``, or None."""
        return next((e.value for e in reversed(self._entries) if e.key == key), None)

    def history(self, key: str) -> list[Entry]:
        return [e for e in self._entries if e.key == key]
