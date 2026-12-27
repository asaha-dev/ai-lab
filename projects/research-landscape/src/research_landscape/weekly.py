"""The scheduled refresh: run each step in order and keep a report of the run.

A failing step is recorded and the run continues, because the steps are mostly
independent (a feed outage should not stop the trials refresh), and the build at
the end shows whatever the stores hold. The run exits non-zero if any step
failed, so the timer's status shows it.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

Step = tuple[str, Callable[[], int]]


@dataclass(frozen=True)
class StepResult:
    name: str
    ok: bool
    seconds: float
    detail: str = ""


def run_steps(
    steps: Sequence[Step], clock: Callable[[], float] = time.monotonic
) -> list[StepResult]:
    results = []
    for name, step in steps:
        began = clock()
        try:
            code = step()
        except Exception as e:  # recorded, not swallowed: it fails the run
            detail = "".join(traceback.format_exception_only(e)).strip()
            results.append(StepResult(name, False, clock() - began, detail))
            continue
        ok = code == 0
        results.append(
            StepResult(name, ok, clock() - began, "" if ok else f"exit code {code}")
        )
    return results


def report(results: Sequence[StepResult], started: datetime) -> str:
    lines = [
        f"research-landscape weekly run, started {started.isoformat(timespec='seconds')}"
    ]
    for r in results:
        status = "ok" if r.ok else "FAILED"
        detail = f"  {r.detail}" if r.detail else ""
        lines.append(f"  {r.name:13} {status:6} {r.seconds:7.1f} s{detail}")
    failed = [r.name for r in results if not r.ok]
    lines.append("all steps ok" if not failed else f"failed: {', '.join(failed)}")
    return "\n".join(lines)


def save_report(text: str, folder: Path, started: datetime) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{started.strftime('%Y-%m-%dT%H%M%S')}.txt"
    path.write_text(text + "\n", encoding="utf-8")
    return path
