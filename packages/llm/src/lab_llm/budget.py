"""Budgets: limits checked before every call against a ledger of actual usage.

The ledger is the accounting record, separate from telemetry: traces can be
sampled or dropped, the ledger cannot. Each call reserves its worst case
(estimated input plus the output cap) before it starts, so concurrent calls
cannot overshoot a limit, then settles with the tokens actually used.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from .config import BudgetConfig, ModelConfig


class BudgetExceeded(Exception):
    """A limit would be crossed. Permanent for the current window."""


class ModelNotAllowed(Exception):
    """The budget forbids this model (pattern mismatch, or paid with no allowance)."""


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.calls + other.calls,
            self.tokens + other.tokens,
            self.cost_usd + other.cost_usd,
        )

    def __sub__(self, other: Usage) -> Usage:
        return Usage(
            self.calls - other.calls,
            self.tokens - other.tokens,
            self.cost_usd - other.cost_usd,
        )


@dataclass(frozen=True)
class CallRecord:
    project: str
    run_id: str
    task: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    at: datetime


class Ledger(Protocol):
    def usage_since(self, project: str, since: datetime) -> Usage: ...

    def record(self, call: CallRecord) -> None: ...


class SQLiteLedger:
    """One row per completed call. Local to one machine; see the package README
    for running several workers against one budget."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS calls (
                project TEXT NOT NULL, run_id TEXT NOT NULL, task TEXT NOT NULL,
                model TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL,
                at TEXT NOT NULL)"""
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS calls_project_at ON calls (project, at)"
        )
        self._db.commit()

    def usage_since(self, project: str, since: datetime) -> Usage:
        calls, tokens, cost = self._db.execute(
            """SELECT COUNT(*), COALESCE(SUM(input_tokens + output_tokens), 0),
                      COALESCE(SUM(cost_usd), 0)
               FROM calls WHERE project = ? AND at >= ?""",
            (project, since.isoformat()),
        ).fetchone()
        return Usage(int(calls), int(tokens), float(cost))

    def record(self, call: CallRecord) -> None:
        self._db.execute(
            "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                call.project,
                call.run_id,
                call.task,
                call.model,
                call.input_tokens,
                call.output_tokens,
                call.cost_usd,
                call.at.isoformat(),
            ),
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()


@dataclass(frozen=True)
class Reservation:
    model: str
    usage: Usage


class Budget:
    def __init__(
        self,
        config: BudgetConfig,
        models: dict[str, ModelConfig],
        ledger: Ledger,
        project: str,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.config = config
        self._models = models
        self._ledger = ledger
        self._project = project
        self._clock = clock
        self._pending = Usage()
        self._lock = asyncio.Lock()

    def check_model(self, model: str) -> None:
        if not self.config.allows(model):
            raise ModelNotAllowed(f"{model} does not match budget.allowed_models")
        if self._models[model].paid and self.config.max_cost_usd == 0:
            raise ModelNotAllowed(
                f"{model} is paid and budget.max_cost_usd is 0; raise it to allow"
            )

    def used(self) -> Usage:
        since = self._clock() - timedelta(days=self.config.window_days)
        return self._ledger.usage_since(self._project, since)

    async def reserve(
        self, model: str, input_tokens: int, output_tokens: int
    ) -> Reservation:
        cost = self._models[model].cost_usd(input_tokens, output_tokens)
        wanted = Usage(1, input_tokens + output_tokens, cost)
        async with self._lock:
            total = self.used() + self._pending + wanted
            c = self.config
            if c.max_calls is not None and total.calls > c.max_calls:
                raise BudgetExceeded(f"max_calls {c.max_calls} reached")
            if c.max_tokens is not None and total.tokens > c.max_tokens:
                raise BudgetExceeded(f"max_tokens {c.max_tokens} reached")
            if cost > 0 and total.cost_usd > c.max_cost_usd:
                raise BudgetExceeded(f"max_cost_usd {c.max_cost_usd} reached")
            self._pending = self._pending + wanted
            return Reservation(model, wanted)

    def release(self, reservation: Reservation) -> None:
        """Return a reservation whose call consumed nothing (it failed)."""
        self._pending = self._pending - reservation.usage

    def settle(
        self,
        reservation: Reservation,
        *,
        run_id: str,
        task: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Replace the reservation with actual usage; returns the call's cost."""
        self.release(reservation)
        cost = self._models[reservation.model].cost_usd(input_tokens, output_tokens)
        self._ledger.record(
            CallRecord(
                project=self._project,
                run_id=run_id,
                task=task,
                model=reservation.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
                at=self._clock(),
            )
        )
        return cost
