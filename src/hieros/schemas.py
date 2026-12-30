"""Data models shared across the package."""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Any

from pydantic import BaseModel, Field


class Tier(IntEnum):
    """Model capability tier; higher costs more."""

    CHEAP = 0
    STANDARD = 1
    PREMIUM = 2


class Task(BaseModel):
    """A single step in the plan."""

    id: str
    agent: str
    instruction: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    tasks: list[Task]


class FileArtifact(BaseModel):
    path: str
    content: str


class FilesOutput(BaseModel):
    summary: str
    files: list[FileArtifact]


class Finding(BaseModel):
    claim: str
    source_id: str
    quote: str


class ResearchOutput(BaseModel):
    findings: list[Finding]


class ReportOutput(BaseModel):
    report: str


class Verdict(BaseModel):
    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)


class CheckResult(BaseModel):
    """Result of a deterministic (non-LLM) verification step."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
    evidence: str = ""
    ungrounded: int = 0


class TaskStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class TaskResult(BaseModel):
    task: Task
    status: TaskStatus
    output: dict[str, Any] | None = None
    attempts: int = 0
    issues: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    run_id: str
    goal: str
    succeeded: bool
    results: list[TaskResult] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
    llm_calls: int = 0
