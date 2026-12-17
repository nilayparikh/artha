"""Storage factory tests (local layout, settings wiring, teardown)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.contracts.helpers import make_chunk
from virtual_ca.config import Settings
from virtual_ca.models import GraphNode
from virtual_ca.storage import create_local_storage, create_storage
from virtual_ca.storage.local.fts import SQLiteFTSStore
from virtual_ca.storage.local.networkx import NetworkXGraphStore


def test_create_local_storage_layout_and_writes(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    storage = create_local_storage(kb)
    assert (kb / "chroma").exists()
    assert (kb / "fts.db").exists()
    assert (kb / "sessions.db").exists()

    storage.fts.index_chunks([make_chunk("a")])
    storage.graph.upsert_node(GraphNode(uid="a", label="Section"))
    storage.graph.flush()
    assert (kb / "graph.json").exists()
    assert storage.fts.count() == 1
    storage.close()
    storage.close()  # idempotent


def test_create_storage_local_uses_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("STORAGE_BACKEND", raising=False)
    monkeypatch.delenv("LOCAL_KB_DIR", raising=False)
    monkeypatch.delenv("STM_DB_PATH", raising=False)
    settings = Settings(
        _env_file=None,
        local_kb_dir=tmp_path / "kb",
        stm_db_path=tmp_path / "sessions" / "s.db",
    )
    storage = create_storage(settings)
    assert (tmp_path / "kb" / "chroma").exists()
    assert (tmp_path / "sessions" / "s.db").exists()
    storage.close()


def test_create_storage_postgres_raises_not_implemented() -> None:
    settings = Settings(
        _env_file=None,
        storage_backend="postgres",
        database_url="postgresql://user:pass@localhost:5432/db",
    )
    with pytest.raises(NotImplementedError, match="Phase 7"):
        create_storage(settings)


def test_create_storage_postgres_without_database_url_rejected() -> None:
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(_env_file=None, storage_backend="postgres")


def test_storage_components_typed_as_protocols(tmp_path: Path) -> None:
    storage = create_local_storage(tmp_path / "kb")
    assert isinstance(storage.fts, SQLiteFTSStore)
    assert isinstance(storage.graph, NetworkXGraphStore)
    storage.close()
