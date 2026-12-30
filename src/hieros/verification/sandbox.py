"""Run generated unit tests in a restricted subprocess.

This limits accidents. It is NOT a security boundary: run untrusted workloads in
a container or VM with no network and no secrets.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.py$")


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    tests_run: int
    output: str


def invalid_names(paths: list[str]) -> list[str]:
    """Only flat module names that do not shadow the standard library."""
    return [p for p in paths if not _NAME.match(p) or p[:-3] in sys.stdlib_module_names]


def _limits() -> None:
    import resource

    for kind, value in ((resource.RLIMIT_CPU, 20), (resource.RLIMIT_FSIZE, 5_000_000),
                        (resource.RLIMIT_AS, 1_000_000_000)):
        try:
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass


async def run_unittests(files: dict[str, str], timeout_s: float = 30.0) -> SandboxResult:
    if bad := invalid_names(list(files)):
        return SandboxResult(False, 0, f"rejected file names: {bad}")
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryFile() as log:
        for name, content in files.items():
            Path(root, name).write_text(content, encoding="utf-8")
        posix = os.name == "posix"
        env = {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}  # no secrets
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", ".", "-v",
            cwd=root, env=env, stdout=log, stderr=log,
            start_new_session=posix, preexec_fn=_limits if posix else None,
        )
        timed_out = False
        try:
            await asyncio.wait_for(process.wait(), timeout_s)
        except asyncio.TimeoutError:
            timed_out = True
            if posix:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            await process.wait()
        log.seek(0)
        text = log.read().decode(errors="replace")
        # On macOS the temp dir is a symlink, so tracebacks may show either path.
        # Both must go, otherwise prompts differ between runs and replay breaks.
        for path in (os.path.realpath(root), root):
            text = text.replace(path, ".")
    text = re.sub(r"in \d+\.\d+s", "in Xs", re.sub(r"0x[0-9a-f]+", "0x?", text))
    match = re.search(r"^Ran (\d+) tests?", text, re.MULTILINE)
    count = int(match.group(1)) if match else 0
    skipped = re.search(r"^OK \(.*skipped=\d+", text, re.MULTILINE) is not None
    passed = not timed_out and process.returncode == 0 and count > 0 and not skipped
    note = "TIMED OUT\n" if timed_out else ""
    return SandboxResult(passed, count, note + text[-3000:])
