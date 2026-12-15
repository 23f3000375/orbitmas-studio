"""SQLite WAL persistent trace & checkpoint store for run auditability and time-travel replay."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

from orbitmas.models import RunRecord


class TraceStore:
    """Lightweight SQLite WAL store persisting complete multi-agent run traces and node checkpoints."""

    def __init__(self, db_path: Path | str = "orbitmas_traces.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    parent_run_id TEXT,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    total_cost_usd REAL NOT NULL,
                    total_duration_ms REAL NOT NULL,
                    task TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_run(self, record: RunRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, parent_run_id, created_at, status,
                    total_tokens, total_cost_usd, total_duration_ms, task, record_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.run_id,
                    record.parent_run_id,
                    record.created_at,
                    record.status,
                    record.total_tokens,
                    record.total_cost_usd,
                    record.total_duration_ms,
                    record.state.task,
                    record.model_dump_json(),
                ),
            )
            conn.commit()

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT record_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            return RunRecord.model_validate_json(row["record_json"])

    def list_runs(self, limit: int = 25) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, parent_run_id, created_at, status,
                       total_tokens, total_cost_usd, total_duration_ms, task
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
