"""Persistence tests: atomic graph.json, SQLite reopen, Chroma PersistentClient."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.contracts.helpers import make_chunk
from virtual_ca.models import Applicability, ChunkMetadata, GraphEdge, GraphNode, SessionState
from virtual_ca.storage import create_local_storage
from virtual_ca.storage.local.fts import SQLiteFTSStore
from virtual_ca.storage.local.networkx import GraphPersistenceError, NetworkXGraphStore
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase


def _graph_fixture(graph: NetworkXGraphStore) -> None:
    graph.upsert_nodes(
        [
            GraphNode(uid="new", label="Section", properties={"source_doc_id": "d1"}),
            GraphNode(
                uid="old", label="Section", properties={"stub": True, "has_full_text": False}
            ),
        ]
    )
    graph.upsert_edge(
        GraphEdge(
            source_uid="new",
            target_uid="old",
            edge_type="MAPS_FROM",
            properties={"mapping_type": "direct", "source_doc_id": "d1"},
        )
    )


def test_graph_json_roundtrip_and_atomic_layout(tmp_path: Path) -> None:
    path = tmp_path / "kb" / "graph.json"
    store = NetworkXGraphStore(path)
    _graph_fixture(store)
    store.flush()

    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "edges" in data
    assert "links" not in data
    leftovers = [p.name for p in path.parent.iterdir() if p.name != "graph.json"]
    assert leftovers == []

    reopened = NetworkXGraphStore(path)
    assert reopened.stats() == {"nodes": 2, "edges": 1}
    assert {node.uid for node in reopened.get_nodes(["new", "old"])} == {"new", "old"}
    edges = reopened.edges_of("new", direction="out")
    assert len(edges) == 1
    assert edges[0].properties == {"mapping_type": "direct", "source_doc_id": "d1"}
    reopened.close()


def test_graph_missing_file_starts_empty_and_flush_creates(tmp_path: Path) -> None:
    path = tmp_path / "kb" / "graph.json"
    store = NetworkXGraphStore(path)
    assert store.stats() == {"nodes": 0, "edges": 0}
    store.upsert_node(GraphNode(uid="a", label="Section"))
    store.flush()
    assert path.exists()


def test_graph_corrupt_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(GraphPersistenceError):
        NetworkXGraphStore(path)
    path.write_text('{"directed": false, "nodes": [], "edges": []}', encoding="utf-8")
    with pytest.raises(GraphPersistenceError):
        NetworkXGraphStore(path)


def test_graph_flush_replaces_without_temp_leftovers(tmp_path: Path) -> None:
    path = tmp_path / "graph.json"
    store = NetworkXGraphStore(path)
    store.upsert_node(GraphNode(uid="a", label="Section"))
    store.flush()
    first = path.read_text(encoding="utf-8")
    store.upsert_node(GraphNode(uid="b", label="Section"))
    store.flush()
    second = path.read_text(encoding="utf-8")
    assert first != second
    assert [p.name for p in path.parent.iterdir()] == ["graph.json"]


def test_fts_and_metadata_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "fts.db"
    db = SQLiteDatabase(db_path)
    store = SQLiteFTSStore(db)
    metadata = ChunkMetadata(
        applicability=Applicability(taxpayer_categories=["HUF"], regime="both")
    )
    store.index_chunks([make_chunk("a", content="section 80C deduction", metadata=metadata)])
    db.close()

    db2 = SQLiteDatabase(db_path)
    store2 = SQLiteFTSStore(db2)
    assert store2.count() == 1
    assert store2.search("80C")[0].uid == "a"
    loaded = store2.get("a")
    assert loaded is not None
    assert loaded.metadata.applies_huf is True
    assert loaded.metadata.applies_regime_both is True
    db2.close()


def test_session_reopen(tmp_path: Path) -> None:
    from virtual_ca.storage.local.sessions import SQLiteSessionStore

    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    store.save(SessionState(session_id="s1", rolling_summary="hi"))
    store.close()

    reopened = SQLiteSessionStore(path)
    loaded = reopened.load("s1")
    assert loaded is not None
    assert loaded.rolling_summary == "hi"
    reopened.close()


def test_full_local_storage_reopen_roundtrip(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    storage = create_local_storage(kb)
    chunk = make_chunk("a", content="section 80C deduction")
    storage.fts.index_chunks([chunk])
    storage.vector.upsert([chunk], [[float(i % 5) for i in range(2560)]])
    _graph_fixture(storage.graph)  # type: ignore[arg-type]
    storage.graph.flush()
    storage.sessions.save(SessionState(session_id="s1"))
    storage.close()

    assert (kb / "chroma").exists()
    assert (kb / "fts.db").exists()
    assert (kb / "graph.json").exists()
    assert (kb / "sessions.db").exists()

    reopened = create_local_storage(kb)
    assert reopened.fts.count() == 1
    assert reopened.fts.search("80C")[0].uid == "a"
    assert reopened.vector.count() == 1
    assert reopened.graph.stats() == {"nodes": 2, "edges": 1}
    assert reopened.sessions.load("s1") is not None
    reopened.close()
