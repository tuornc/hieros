"""Testing and code agents.

The tests are written first, and not by the agent that writes the code.
"""

from __future__ import annotations

import ast

from hieros.agents.base import SAFETY, Agent, AgentContext
from hieros.schemas import CheckResult, FilesOutput
from hieros.verification.sandbox import invalid_names, run_unittests


def _syntax_issues(files: dict[str, str]) -> list[str]:
    issues = [f"disallowed file name: {p}" for p in invalid_names(list(files))]
    for path, source in files.items():
        try:
            ast.parse(source)
        except (SyntaxError, ValueError) as exc:
            issues.append(f"{path}: {exc}")
    return issues or ([] if files else ["no files were produced"])


class TestingAgent(Agent):
    name = "testing"
    description = "Writes unittest acceptance tests from requirements, before code exists."
    system_prompt = (
        "You write thorough stdlib unittest tests from requirements. Name files test_*.py. "
        "Fix the module and function names so the implementer can follow them. " + SAFETY
    )
    output_model = FilesOutput

    async def check(self, output: FilesOutput, ctx: AgentContext) -> CheckResult:
        files = {f.path: f.content for f in output.files}
        issues = _syntax_issues(files)
        issues += [f"{p}: must be named test_*.py" for p in files if not p.startswith("test_")]
        if not issues:
            has_test = any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
                for source in files.values() for node in ast.walk(ast.parse(source))
            )
            issues = [] if has_test else ["no test_ functions found"]
        return CheckResult(passed=not issues, issues=issues)


class CodeAgent(Agent):
    name = "code"
    description = "Implements Python modules that pass the tests of a 'testing' dependency."
    system_prompt = (
        "You implement small, typed, documented stdlib-only Python modules that satisfy the "
        "requirements and the upstream tests. Never write or modify test files. " + SAFETY
    )
    output_model = FilesOutput
    requires = ("testing",)

    def __init__(self, allow_execution: bool = False) -> None:
        self.allow_execution = allow_execution

    async def check(self, output: FilesOutput, ctx: AgentContext) -> CheckResult:
        files = {f.path: f.content for f in output.files}
        tests = ctx.upstream_files("testing")
        issues = _syntax_issues(files)
        issues += [f"{p}: code may not provide test files" for p in files
                   if p.startswith("test_") or p in tests]
        if not tests:
            issues.append("no upstream tests to verify against")
        if not self.allow_execution:
            issues.append("code execution is disabled, so this cannot be verified")
        if issues:
            return CheckResult(passed=False, issues=issues)
        result = await run_unittests({**ctx.upstream_files("code"), **files, **tests})
        return CheckResult(
            passed=result.passed,
            issues=[] if result.passed else [f"tests failed:\n{result.output}"],
            evidence=f"{result.tests_run} tests run\n{result.output}",
        )
