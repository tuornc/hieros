"""Long-term memory: SQLite rows plus a vector per row.

The default embedder hashes words, so matching is lexical, not semantic. Pass a
real embedding function for semantic recall.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Callable

Embedder = Callable[[str], list[float]]


def hashing_embedder(text: str, dims: int = 256) -> list[float]:
    vector = [0.0] * dims
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 2:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class LongTermMemory:
    def __init__(self, path: str = ":memory:", embed: Embedder = hashing_embedder) -> None:
        self.embed = embed
        self._db = sqlite3.connect(path)
        self._db.execute("CREATE TABLE IF NOT EXISTS memory (text TEXT UNIQUE, vector TEXT)")

    def add(self, text: str) -> None:
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO memory VALUES (?, ?)",
                             (text, json.dumps(self.embed(text))))

    def search(self, query: str, k: int = 3, min_score: float = 0.2) -> list[str]:
        target = self.embed(query)
        scored = [(similarity(target, json.loads(vector)), text)
                  for text, vector in self._db.execute("SELECT text, vector FROM memory")]
        return [text for score, text in sorted(scored, reverse=True)[:k] if score >= min_score]
