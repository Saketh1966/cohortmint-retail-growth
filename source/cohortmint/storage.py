"""SQLite decision notes persistence for CohortMint merchandising workbench."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class DecisionNotesStorage:
    """Thread-safe SQLite store for analyst prioritization notes and audit trail."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decision_notes (
                    note_id TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    action_tag TEXT NOT NULL,
                    note TEXT NOT NULL,
                    author TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def add_note(self, entity_type: str, entity_id: str, priority: str, action_tag: str, note: str, author: str) -> dict[str, Any]:
        nid = f"note-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decision_notes (note_id, entity_type, entity_id, priority, action_tag, note, author, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (nid, entity_type, entity_id, priority, action_tag, note, author, now),
            )
            row = conn.execute("SELECT * FROM decision_notes WHERE note_id = ?", (nid,)).fetchone()
        return dict(row)

    def list_notes(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM decision_notes ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
