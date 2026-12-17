"""SQLite FTS5 lexical store + canonical chunk payload store."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence

from virtual_ca.models import Chunk, ChunkMetadata, HardFilters, utcnow
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase, dt_to_iso, json_dumps
from virtual_ca.storage.protocols import FTSHit

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_FTS_OPERATOR_TOKENS = frozenset({"and", "or", "not", "near"})


def sanitize_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    Only alphanumeric tokens (which keeps identifiers such as ``80C``, ``194J``,
    ``3CD`` and the ``2``/``1`` tokens of ``2(1)``) are quoted and joined with
    ``OR``. FTS operators, boolean keywords and punctuation are discarded, so
    malformed queries can never raise an FTS5 syntax error. Returns ``""`` when
    no tokens remain.
    """
    tokens = _TOKEN_RE.findall(query)
    unique = [
        token for token in dict.fromkeys(tokens) if token.casefold() not in _FTS_OPERATOR_TOKENS
    ]
    if not unique:
        return ""
    return " OR ".join(f'"{token}"' for token in unique)


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    page_start = row["page_start"]
    page_end = row["page_end"]
    page_range = (
        (int(page_start), int(page_end))
        if page_start is not None and page_end is not None
        else None
    )
    metadata = ChunkMetadata.model_validate_json(row["metadata_json"])
    return Chunk(
        uid=row["uid"],
        doc_id=row["doc_id"],
        statute_code=row["statute_code"],
        entity_type=row["entity_type"],
        section_number=row["section_number"],
        title=row["title"],
        markdown_content=row["markdown_content"],
        page_range=page_range,
        metadata=metadata,
    )


class SQLiteFTSStore:
    """FTS5 + ``chunks`` tables backed by a shared :class:`SQLiteDatabase`."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def index_chunks(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        now = dt_to_iso(utcnow())
        with self._db.transaction() as conn:
            for chunk in chunks:
                page_start = chunk.page_range[0] if chunk.page_range is not None else None
                page_end = chunk.page_range[1] if chunk.page_range is not None else None
                conn.execute(
                    """
                    INSERT INTO chunks (
                        uid, doc_id, statute_code, entity_type, section_number, title,
                        markdown_content, page_start, page_end, metadata_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(uid) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        statute_code = excluded.statute_code,
                        entity_type = excluded.entity_type,
                        section_number = excluded.section_number,
                        title = excluded.title,
                        markdown_content = excluded.markdown_content,
                        page_start = excluded.page_start,
                        page_end = excluded.page_end,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        chunk.uid,
                        chunk.doc_id,
                        chunk.statute_code,
                        chunk.entity_type,
                        chunk.section_number,
                        chunk.title,
                        chunk.markdown_content,
                        page_start,
                        page_end,
                        json_dumps(chunk.metadata.model_dump(mode="json")),
                        now,
                    ),
                )
                conn.execute("DELETE FROM chunks_fts WHERE uid = ?", (chunk.uid,))
                conn.execute(
                    """
                    INSERT INTO chunks_fts (uid, title, context_header, markdown_content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        chunk.uid,
                        chunk.title,
                        chunk.metadata.context_header,
                        chunk.markdown_content,
                    ),
                )

    def get(self, uid: str) -> Chunk | None:
        with self._db.read() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE uid = ?", (uid,)).fetchone()
        return _row_to_chunk(row) if row is not None else None

    def get_many(self, uids: Sequence[str]) -> list[Chunk]:
        unique = list(dict.fromkeys(uids))
        if not unique:
            return []
        placeholders = ",".join("?" for _ in unique)
        with self._db.read() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE uid IN ({placeholders})",
                unique,
            ).fetchall()
        by_uid = {row["uid"]: _row_to_chunk(row) for row in rows}
        return [by_uid[uid] for uid in unique if uid in by_uid]

    def delete(self, uids: Sequence[str]) -> None:
        if not uids:
            return
        with self._db.transaction() as conn:
            for uid in dict.fromkeys(uids):
                conn.execute("DELETE FROM chunks_fts WHERE uid = ?", (uid,))
                conn.execute("DELETE FROM chunks WHERE uid = ?", (uid,))

    def delete_by_doc(self, doc_id: str) -> None:
        with self._db.transaction() as conn:
            rows = conn.execute("SELECT uid FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
            uids = [row["uid"] for row in rows]
            for uid in uids:
                conn.execute("DELETE FROM chunks_fts WHERE uid = ?", (uid,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def search(
        self,
        query: str,
        top_k: int = 30,
        filters: HardFilters | None = None,
    ) -> list[FTSHit]:
        if top_k <= 0:
            return []
        match_query = sanitize_fts_query(query)
        if not match_query:
            return []
        clauses = ["chunks_fts MATCH ?"]
        params: list[object] = [match_query]
        if filters is not None:
            for key, value in filters.items().items():
                clauses.append(f"c.{key} = ?")
                params.append(value)
        params.append(top_k)
        sql = (
            "SELECT c.uid AS uid, bm25(chunks_fts, 0.0, 5.0, 2.0, 1.0) AS rank "
            "FROM chunks_fts JOIN chunks AS c ON c.uid = chunks_fts.uid "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY rank ASC, c.uid ASC LIMIT ?"
        )
        with self._db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [FTSHit(uid=row["uid"], score=-float(row["rank"])) for row in rows]

    def count(self) -> int:
        with self._db.read() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    def entity_type_counts(self) -> dict[str, int]:
        """Count canonical chunks per ``entity_type`` (stats/reporting helper)."""
        with self._db.read() as conn:
            rows = conn.execute(
                "SELECT entity_type, COUNT(*) AS n FROM chunks GROUP BY entity_type"
            ).fetchall()
        return {str(row["entity_type"]): int(row["n"]) for row in rows}

    def clear(self) -> None:
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM chunks")
