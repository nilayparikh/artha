"""Session stores for Short-Term Memory (SQLite persistence + in-memory)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from virtual_ca.models import SessionState, utcnow
from virtual_ca.storage.local.sqlite_db import dt_to_iso, iso_to_dt

_SESSIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_sessions_expires_at ON sessions(expires_at);
"""


class SQLiteSessionStore:
    """Persistent STM session store (``sessions.db``)."""

    def __init__(self, path: Path | str) -> None:
        self._path = path if isinstance(path, str) else str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        with self._lock:
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SESSIONS_SCHEMA)
            self._conn.commit()

    def load(self, session_id: str, now: datetime | None = None) -> SessionState | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if row is None:
            return None
        state = SessionState.model_validate_json(row["state_json"])
        return None if state.is_expired(now) else state

    def save(self, state: SessionState) -> None:
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, state_json, created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        state_json = excluded.state_json,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at,
                        expires_at = excluded.expires_at
                    """,
                    (
                        state.session_id,
                        state.model_dump_json(),
                        dt_to_iso(state.created_at),
                        dt_to_iso(state.updated_at),
                        dt_to_iso(state.expires_at) if state.expires_at is not None else None,
                    ),
                )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def delete(self, session_id: str) -> bool:
        with self._lock:
            try:
                cursor = self._conn.execute(
                    "DELETE FROM sessions WHERE session_id = ?", (session_id,)
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                self._conn.rollback()
                raise

    def list_session_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id FROM sessions ORDER BY session_id"
            ).fetchall()
        return [row["session_id"] for row in rows]

    def prune_expired(self, now: datetime | None = None) -> int:
        reference = now if now is not None else utcnow()
        with self._lock:
            rows = self._conn.execute("SELECT session_id, expires_at FROM sessions").fetchall()
            expired = [
                row["session_id"]
                for row in rows
                if row["expires_at"] is not None and iso_to_dt(row["expires_at"]) <= reference
            ]
            if not expired:
                return 0
            try:
                for session_id in expired:
                    self._conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            return len(expired)

    def clear(self) -> None:
        with self._lock:
            try:
                self._conn.execute("DELETE FROM sessions")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True


class InMemorySessionStore:
    """Non-persistent session store (tests and one-shot CLI flows)."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.RLock()

    def load(self, session_id: str, now: datetime | None = None) -> SessionState | None:
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return None
            if state.is_expired(now):
                return None
            return state.model_copy(deep=True)

    def save(self, state: SessionState) -> None:
        with self._lock:
            self._sessions[state.session_id] = state.model_copy(deep=True)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_session_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._sessions)

    def prune_expired(self, now: datetime | None = None) -> int:
        reference = now if now is not None else utcnow()
        with self._lock:
            expired = [sid for sid, state in self._sessions.items() if state.is_expired(reference)]
            for sid in expired:
                del self._sessions[sid]
            return len(expired)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
