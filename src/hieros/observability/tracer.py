"""Append-only JSONL event log. Traces contain full prompts: treat them as sensitive."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: str | Path | None = None) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        self.events: list[dict[str, Any]] = []
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def emit(self, event: str, **data: Any) -> None:
        record = {"run_id": self.run_id, "seq": len(self.events), "ts": time.time(),
                  "event": event, **data}
        self.events.append(record)
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
