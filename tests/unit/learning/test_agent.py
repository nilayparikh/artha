"""End-to-end tests for the deterministic LearningAgent (offline, local backend)."""

from __future__ import annotations

from pathlib import Path

import chromadb
import pytest

from virtual_ca.config import Settings
from virtual_ca.documents.formats import load_metadata_json
from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.learning.agent import LearningAgent
from virtual_ca.storage.factory import Storage, create_local_storage

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def make_storage(tmp_path: Path) -> Storage:
    return create_local_storage(
        tmp_path / "kb",
        chroma_client=chromadb.EphemeralClient(),
        collection_name=f"agent_{abs(hash(str(tmp_path))) % 10**9}",
    )


def load_fixture_doc(name: str) -> tuple:
    metadata = load_metadata_json(FIXTURES / "metadata.json")
    doc = SourceBundleLoader().load_file(FIXTURES / name, metadata=metadata)
    return doc


async def test_learn_hierarchy_fixture_end_to_end(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = load_fixture_doc("docling_hierarchy.json")

    report = await agent.learn_document(doc, run_id="run-1", mode="off")
    assert report.status == "completed"
    assert report.rejected == []
    assert report.counts["sections"] == 2
    assert report.counts["sub_units"] >= 5
    assert report.counts["chunks"] >= 7
    assert report.counts["nodes"] >= 10

    stats = storage.graph.stats()
    assert stats["nodes"] == report.counts["nodes"]
    assert stats["edges"] == report.counts["edges"]
    assert storage.fts.count() == report.counts["chunks"]
    assert storage.registry.count() == 1
    assert storage.registry.get(doc.doc_id) is not None

    # Graph spot checks.
    node = storage.graph.get_node("ITA_2025:SEC:15")
    assert node is not None
    assert node.properties["has_full_text"] is True
    proviso = storage.graph.get_node("ITA_2025:PROV:15-1")
    assert proviso is not None
    assert proviso.properties["kind"] == "proviso"
    rule = storage.graph.get_node("ITR_2026:RULE:163")
    assert rule is not None
    assert rule.properties["stub"] is True
    finance = storage.graph.get_node("FA_2026:STATUTE:FA_2026")
    assert finance is not None

    # FTS can find the indexed proviso chunk.
    hits = storage.fts.search("wages", top_k=5)
    assert any("ITA_2025:EXPL:15-1" in hit.uid for hit in hits)

    # Ledger: run + accepted items.
    run = storage.ledger.get_run("run-1")
    assert run is not None
    assert run.status == "completed"
    assert run.mode == "off"
    items = storage.ledger.list_items(run_id="run-1")
    assert any(item.item_id == "summary-sections" for item in items)
    storage.close()


async def test_learn_idempotency_and_force(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = load_fixture_doc("docling_hierarchy.json")

    first = await agent.learn_document(doc, run_id="run-1", mode="off")
    stats_before = storage.graph.stats()

    second = await agent.learn_document(doc, run_id="run-2", mode="off")
    assert second.status == "unchanged"
    assert storage.graph.stats() == stats_before
    assert storage.ledger.get_run("run-2") is None  # skip creates no run

    forced = await agent.learn_document(doc, run_id="run-3", mode="off", force=True)
    assert forced.status == "completed"
    assert storage.graph.stats() == stats_before  # zero net change
    assert first.counts["nodes"] == forced.counts["nodes"]
    storage.close()


async def test_learn_dry_run_commits_nothing(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = load_fixture_doc("docling_hierarchy.json")

    report = await agent.learn_document(doc, run_id="run-dry", mode="off", dry_run=True)
    assert report.status == "dry_run"
    assert report.counts["sections"] == 2
    assert storage.graph.stats() == {"nodes": 0, "edges": 0}
    assert storage.fts.count() == 0
    assert storage.registry.count() == 0
    assert storage.ledger.get_run("run-dry") is None
    storage.close()


async def test_learn_modes(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = load_fixture_doc("docling_hierarchy.json")

    with pytest.raises(NotImplementedError, match="Phase 4"):
        await agent.learn_document(doc, run_id="run-full", mode="full")

    auto = await agent.learn_document(doc, run_id="run-auto", mode="auto")
    assert auto.status == "completed"
    assert any("falls back to deterministic-only" in w for w in auto.warnings)
    storage.close()


async def test_learn_mapping_glitches_fixture(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = load_fixture_doc("docling_mapping_glitches.json")

    report = await agent.learn_document(doc, run_id="run-map", mode="off")
    assert report.status == "completed"
    assert report.rejected == []
    assert report.counts["mappings"] >= 9
    assert report.counts["maps_from_edges"] >= 10
    assert report.counts["degraded_tables"] == 1

    edge_targets = {
        edge.target_uid
        for edge in storage.graph.edges_of("ITA_2025:SEC:45", direction="out")
        if edge.edge_type == "MAPS_FROM"
    }
    assert "ITA_1961:SEC:35" in edge_targets
    remarks = [
        edge.properties.get("remarks")
        for edge in storage.graph.edges_of("ITA_2025:SEC:45", direction="out")
        if edge.edge_type == "MAPS_FROM"
    ]
    assert "[Read with Schedule XIII]" in remarks
    storage.close()
