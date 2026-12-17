"""SQLite-backed LLM response cache (``llm_cache`` table in ``fts.db``)."""

from __future__ import annotations

import sqlite3

from virtual_ca.models import LLMCacheEntry
from virtual_ca.storage.local.sqlite_db import (
    SQLiteDatabase,
    dt_to_iso,
    iso_to_dt,
    json_dumps,
    json_loads,
)


def _row_to_entry(row: sqlite3.Row) -> LLMCacheEntry:
    return LLMCacheEntry(
        cache_key=row["cache_key"],
        model=row["model"],
        prompt_version=row["prompt_version"],
        response=json_loads(row["response_json"]),
        created_at=iso_to_dt(row["created_at"]),
    )


class SQLiteLLMCache:
    """Content-hash LLM cache persisted in the metadata database."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def get(self, cache_key: str) -> LLMCacheEntry | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM llm_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def set(self, entry: LLMCacheEntry) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO llm_cache (cache_key, model, prompt_version, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    model = excluded.model,
                    prompt_version = excluded.prompt_version,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (
                    entry.cache_key,
                    entry.model,
                    entry.prompt_version,
                    json_dumps(entry.response),
                    dt_to_iso(entry.created_at),
                ),
            )

    def delete(self, cache_key: str) -> bool:
        with self._db.transaction() as conn:
            cursor = conn.execute("DELETE FROM llm_cache WHERE cache_key = ?", (cache_key,))
            return cursor.rowcount > 0

    def count(self) -> int:
        with self._db.read() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM llm_cache").fetchone()
        return int(row["n"])

    def clear(self) -> None:
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM llm_cache")
