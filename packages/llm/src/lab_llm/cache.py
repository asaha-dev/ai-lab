"""Result cache: validated outputs keyed on task, version, model and prompt."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


class Cache(Protocol):
    def get(self, key: str) -> str | None: ...

    def put(
        self, key: str, *, task: str, version: str, model: str, value: str
    ) -> None: ...


class SQLiteCache:
    """Stores only outputs that passed validation, so a hit never needs rechecking
    beyond parsing."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS results (
                key TEXT PRIMARY KEY, task TEXT NOT NULL, version TEXT NOT NULL,
                model TEXT NOT NULL, value TEXT NOT NULL, created_at TEXT NOT NULL)"""
        )
        self._db.commit()

    def get(self, key: str) -> str | None:
        row = self._db.execute(
            "SELECT value FROM results WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row[0])

    def put(self, key: str, *, task: str, version: str, model: str, value: str) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?, ?, ?)",
            (key, task, version, model, value, datetime.now(UTC).isoformat()),
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()
