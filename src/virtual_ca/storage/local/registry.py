"""SQLite-backed document registry (``documents`` table in ``fts.db``)."""

from __future__ import annotations

import sqlite3

from virtual_ca.models import DocumentRecord
from virtual_ca.storage.local.sqlite_db import (
    SQLiteDatabase,
    date_to_iso,
    dt_to_iso,
    iso_to_date,
    iso_to_dt,
    json_dumps,
    json_loads,
)
from virtual_ca.storage.protocols import DuplicateDocumentError


def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        doc_id=row["doc_id"],
        sha256=row["sha256"],
        filename=row["filename"],
        statute_code=row["statute_code"],
        effective_date=iso_to_date(row["effective_date"]),
        source_path=row["source_path"],
        source_format=row["source_format"],
        metadata=json_loads(row["metadata_json"]),
        learn_run_id=row["learn_run_id"],
        ingested_at=iso_to_dt(row["ingested_at"]),
    )


class SQLiteDocumentRegistry:
    """Document registry with SHA-256 dedup semantics."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def upsert(self, record: DocumentRecord) -> None:
        with self._db.transaction() as conn:
            existing = conn.execute(
                "SELECT doc_id FROM documents WHERE sha256 = ?", (record.sha256,)
            ).fetchone()
            if existing is not None and existing["doc_id"] != record.doc_id:
                raise DuplicateDocumentError(
                    f"sha256 {record.sha256} already registered to doc_id {existing['doc_id']!r}"
                )
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, sha256, filename, statute_code, effective_date, source_path,
                    source_format, metadata_json, learn_run_id, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    sha256 = excluded.sha256,
                    filename = excluded.filename,
                    statute_code = excluded.statute_code,
                    effective_date = excluded.effective_date,
                    source_path = excluded.source_path,
                    source_format = excluded.source_format,
                    metadata_json = excluded.metadata_json,
                    learn_run_id = excluded.learn_run_id,
                    ingested_at = excluded.ingested_at
                """,
                (
                    record.doc_id,
                    record.sha256,
                    record.filename,
                    record.statute_code,
                    date_to_iso(record.effective_date),
                    record.source_path,
                    record.source_format,
                    json_dumps(record.metadata),
                    record.learn_run_id,
                    dt_to_iso(record.ingested_at),
                ),
            )

    def get(self, doc_id: str) -> DocumentRecord | None:
        with self._db.read() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return _row_to_record(row) if row is not None else None

    def get_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self._db.read() as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return _row_to_record(row) if row is not None else None

    def list(self, statute_code: str | None = None) -> list[DocumentRecord]:
        with self._db.read() as conn:
            if statute_code is None:
                rows = conn.execute("SELECT * FROM documents ORDER BY doc_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE statute_code = ? ORDER BY doc_id ASC",
                    (statute_code,),
                ).fetchall()
        return [_row_to_record(row) for row in rows]

    def delete(self, doc_id: str) -> bool:
        with self._db.transaction() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount > 0

    def count(self) -> int:
        with self._db.read() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
        return int(row["n"])
