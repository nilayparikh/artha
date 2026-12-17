"""SQLite-backed learning ledger and human review queue."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from virtual_ca.models import (
    LearningItem,
    LearningItemStatus,
    LearningRun,
    LearningRunStatus,
    ReviewItem,
    ReviewStatus,
    TokenUsage,
    utcnow,
)
from virtual_ca.storage.local.sqlite_db import (
    SQLiteDatabase,
    dt_to_iso,
    iso_to_dt,
    json_dumps,
    json_loads,
)

_RESOLVED_STATUSES = ("resolved", "dismissed")


def _row_to_run(row: sqlite3.Row) -> LearningRun:
    raw_counts = json_loads(row["counts_json"])
    counts: dict[str, int] = {str(k): int(v) for k, v in raw_counts.items()}
    return LearningRun(
        run_id=row["run_id"],
        doc_id=row["doc_id"],
        mode=row["mode"],
        model=row["model"],
        prompt_version=row["prompt_version"],
        status=row["status"],
        counts=counts,
        token_usage=TokenUsage(
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
            cached_tokens=int(row["cached_tokens"]),
            llm_calls=int(row["llm_calls"]),
        ),
        estimated_cost_usd=float(row["estimated_cost_usd"]),
        started_at=iso_to_dt(row["started_at"]),
        finished_at=iso_to_dt(row["finished_at"]) if row["finished_at"] is not None else None,
        error=row["error"],
    )


def _row_to_item(row: sqlite3.Row) -> LearningItem:
    return LearningItem(
        run_id=row["run_id"],
        stage=row["stage"],
        item_id=row["item_id"],
        status=row["status"],
        reason=row["reason"],
        evidence=row["evidence"],
        payload=json_loads(row["payload_json"]),
        created_at=iso_to_dt(row["created_at"]),
    )


def _row_to_review(row: sqlite3.Row) -> ReviewItem:
    return ReviewItem(
        id=int(row["id"]),
        run_id=row["run_id"],
        doc_id=row["doc_id"],
        stage=row["stage"],
        item_id=row["item_id"],
        payload=json_loads(row["payload_json"]),
        reason=row["reason"],
        status=row["status"],
        created_at=iso_to_dt(row["created_at"]),
        resolved_at=iso_to_dt(row["resolved_at"]) if row["resolved_at"] is not None else None,
        resolution=row["resolution"],
    )


class SQLiteLearningLedger:
    """Learning run/item ledger and review queue backed by ``fts.db``."""

    def __init__(self, db: SQLiteDatabase) -> None:
        self._db = db

    def create_run(self, run: LearningRun) -> LearningRun:
        usage = run.token_usage
        try:
            with self._db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO learning_runs (
                        run_id, doc_id, mode, model, prompt_version, status, counts_json,
                        prompt_tokens, completion_tokens, cached_tokens, llm_calls,
                        estimated_cost_usd, started_at, finished_at, error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.doc_id,
                        run.mode,
                        run.model,
                        run.prompt_version,
                        run.status,
                        json_dumps(run.counts),
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.cached_tokens,
                        usage.llm_calls,
                        run.estimated_cost_usd,
                        dt_to_iso(run.started_at),
                        dt_to_iso(run.finished_at) if run.finished_at is not None else None,
                        run.error,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"learning run already exists: {run.run_id!r}") from exc
        return run

    def finish_run(
        self,
        run_id: str,
        *,
        status: LearningRunStatus,
        counts: dict[str, int] | None = None,
        token_usage: TokenUsage | None = None,
        estimated_cost_usd: float | None = None,
        error: str | None = None,
        finished_at: datetime | None = None,
    ) -> LearningRun:
        with self._db.transaction() as conn:
            row = conn.execute("SELECT * FROM learning_runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(run_id)
            run = _row_to_run(row)
            updates: dict[str, object] = {
                "status": status,
                "finished_at": dt_to_iso(finished_at or utcnow()),
                "error": error,
            }
            if counts is not None:
                updates["counts_json"] = json_dumps(counts)
                run.counts = dict(counts)
            if token_usage is not None:
                updates.update(
                    {
                        "prompt_tokens": token_usage.prompt_tokens,
                        "completion_tokens": token_usage.completion_tokens,
                        "cached_tokens": token_usage.cached_tokens,
                        "llm_calls": token_usage.llm_calls,
                    }
                )
                run.token_usage = token_usage
            if estimated_cost_usd is not None:
                updates["estimated_cost_usd"] = estimated_cost_usd
                run.estimated_cost_usd = estimated_cost_usd
            conn.execute(
                """
                UPDATE learning_runs SET
                    status = ?, counts_json = ?, prompt_tokens = ?, completion_tokens = ?,
                    cached_tokens = ?, llm_calls = ?, estimated_cost_usd = ?,
                    finished_at = ?, error = ?
                WHERE run_id = ?
                """,
                (
                    updates["status"],
                    updates.get("counts_json", json_dumps(run.counts)),
                    updates.get("prompt_tokens", run.token_usage.prompt_tokens),
                    updates.get("completion_tokens", run.token_usage.completion_tokens),
                    updates.get("cached_tokens", run.token_usage.cached_tokens),
                    updates.get("llm_calls", run.token_usage.llm_calls),
                    updates.get("estimated_cost_usd", run.estimated_cost_usd),
                    updates["finished_at"],
                    updates.get("error"),
                    run_id,
                ),
            )
        run.status = status
        run.error = error
        run.finished_at = iso_to_dt(str(updates["finished_at"]))
        return run

    def get_run(self, run_id: str) -> LearningRun | None:
        with self._db.read() as conn:
            row = conn.execute("SELECT * FROM learning_runs WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row is not None else None

    def list_runs(self, doc_id: str | None = None, limit: int | None = None) -> list[LearningRun]:
        with self._db.read() as conn:
            if doc_id is None:
                rows = conn.execute(
                    "SELECT * FROM learning_runs ORDER BY started_at ASC, run_id ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM learning_runs WHERE doc_id = ? "
                    "ORDER BY started_at ASC, run_id ASC",
                    (doc_id,),
                ).fetchall()
        if limit is not None:
            rows = rows[:limit]
        return [_row_to_run(row) for row in rows]

    def record_item(self, item: LearningItem) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO learning_items (
                    run_id, stage, item_id, status, reason, evidence, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.run_id,
                    item.stage,
                    item.item_id,
                    item.status,
                    item.reason,
                    item.evidence,
                    json_dumps(item.payload),
                    dt_to_iso(item.created_at),
                ),
            )

    def list_items(
        self,
        run_id: str | None = None,
        status: LearningItemStatus | None = None,
    ) -> list[LearningItem]:
        clauses: list[str] = []
        params: list[object] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db.read() as conn:
            rows = conn.execute(
                f"SELECT * FROM learning_items {where} ORDER BY id ASC", params
            ).fetchall()
        return [_row_to_item(row) for row in rows]

    def add_review_item(self, item: ReviewItem) -> ReviewItem:
        with self._db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO review_queue (
                    run_id, doc_id, stage, item_id, payload_json, reason, status,
                    created_at, resolved_at, resolution
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.run_id,
                    item.doc_id,
                    item.stage,
                    item.item_id,
                    json_dumps(item.payload),
                    item.reason,
                    item.status,
                    dt_to_iso(item.created_at),
                    dt_to_iso(item.resolved_at) if item.resolved_at is not None else None,
                    item.resolution,
                ),
            )
            assert cursor.lastrowid is not None
            review_id = int(cursor.lastrowid)
        return item.model_copy(update={"id": review_id})

    def get_review_item(self, review_id: int) -> ReviewItem | None:
        with self._db.read() as conn:
            row = conn.execute("SELECT * FROM review_queue WHERE id = ?", (review_id,)).fetchone()
        return _row_to_review(row) if row is not None else None

    def list_review_items(self, status: ReviewStatus | None = None) -> list[ReviewItem]:
        with self._db.read() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM review_queue ORDER BY id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_queue WHERE status = ? ORDER BY id ASC", (status,)
                ).fetchall()
        return [_row_to_review(row) for row in rows]

    def resolve_review_item(
        self,
        review_id: int,
        *,
        resolution: str,
        status: ReviewStatus = "resolved",
    ) -> ReviewItem:
        if status not in _RESOLVED_STATUSES:
            raise ValueError(f"resolution status must be one of {_RESOLVED_STATUSES}")
        now = utcnow()
        with self._db.transaction() as conn:
            row = conn.execute("SELECT * FROM review_queue WHERE id = ?", (review_id,)).fetchone()
            if row is None:
                raise KeyError(review_id)
            conn.execute(
                "UPDATE review_queue SET status = ?, resolution = ?, resolved_at = ? WHERE id = ?",
                (status, resolution, dt_to_iso(now), review_id),
            )
        item = _row_to_review(row)
        item.status = status
        item.resolution = resolution
        item.resolved_at = now
        return item
