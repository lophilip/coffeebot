"""What the bot remembers between conversations: short notes, names, counts, spend.

No pictures, audio or full transcripts are stored.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, names TEXT NOT NULL, summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS totals (
    day TEXT NOT NULL, kind TEXT NOT NULL, value REAL NOT NULL, PRIMARY KEY (day, kind));
"""


class Memory:
    """Use from one thread only (the controller's)."""

    def __init__(self, path: Path | str, clock=datetime.now):
        self._clock = clock
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(SCHEMA)

    def add_note(self, summary: str, names: list[str]) -> None:
        at = self._clock().strftime("%Y-%m-%d %H:%M")
        with self._db:
            self._db.execute(
                "INSERT INTO notes (at, names, summary) VALUES (?, ?, ?)",
                (at, ", ".join(names), summary),
            )

    def recent_notes(self, limit: int = 100) -> list[str]:
        """The newest notes, oldest first, one line each."""
        rows = self._db.execute(
            "SELECT at, names, summary FROM notes ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [f"{at} [{names or 'no name given'}] {summary}" for at, names, summary in reversed(rows)]

    def add(self, kind: str, amount: float = 1) -> None:
        """Add to one of today's totals: 'coffee', 'prevented' or 'usd'."""
        with self._db:
            self._db.execute(
                "INSERT INTO totals VALUES (?, ?, ?) "
                "ON CONFLICT (day, kind) DO UPDATE SET value = value + excluded.value",
                (self._today(), kind, amount),
            )

    def today(self, kind: str) -> float:
        row = self._db.execute(
            "SELECT value FROM totals WHERE day = ? AND kind = ?", (self._today(), kind)
        ).fetchone()
        return row[0] if row else 0.0

    def total(self, kind: str) -> float:
        """The sum over every day so far."""
        return self._db.execute("SELECT COALESCE(SUM(value), 0.0) FROM totals WHERE kind = ?", (kind,)).fetchone()[0]

    def _today(self) -> str:
        return self._clock().strftime("%Y-%m-%d")

    def close(self) -> None:
        self._db.close()
