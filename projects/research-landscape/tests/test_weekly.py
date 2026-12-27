"""The scheduled refresh: steps run in order, failures are recorded, runs exclude each other."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from research_landscape import weekly
from research_landscape.queue import QueueBusy, exclusive


def test_failures_are_recorded_and_later_steps_still_run(tmp_path: Path) -> None:
    ran: list[str] = []

    def step(name: str, code: int = 0, boom: bool = False) -> Callable[[], int]:
        def run() -> int:
            ran.append(name)
            if boom:
                raise RuntimeError("feed down")
            return code

        return run

    ticks = iter(range(100))
    results = weekly.run_steps(
        [
            ("a", step("a")),
            ("b", step("b", boom=True)),
            ("c", step("c", code=2)),
            ("d", step("d")),
        ],
        clock=lambda: float(next(ticks)),
    )
    assert ran == ["a", "b", "c", "d"]
    assert [(r.name, r.ok) for r in results] == [
        ("a", True),
        ("b", False),
        ("c", False),
        ("d", True),
    ]
    assert (
        "RuntimeError: feed down" in results[1].detail
        and results[2].detail == "exit code 2"
    )
    started = datetime(2026, 12, 27, 7, tzinfo=UTC)
    text = weekly.report(results, started)
    assert "failed: b, c" in text
    path = weekly.save_report(text, tmp_path / "runs", started)
    assert path.name == "2026-12-27T070000.txt" and "failed: b, c" in path.read_text()


def test_a_second_weekly_run_is_refused(tmp_path: Path) -> None:
    busy = "a weekly run is already in progress"
    with (
        exclusive(tmp_path / "weekly", busy=busy),
        pytest.raises(QueueBusy, match="weekly run"),
        exclusive(tmp_path / "weekly", busy=busy),  # the second holder
    ):
        pass
