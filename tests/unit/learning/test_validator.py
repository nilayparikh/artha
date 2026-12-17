"""Tests for the deterministic commit validation gate."""

from __future__ import annotations

from virtual_ca.documents.normalize import make_uid
from virtual_ca.learning.validator import validate_deterministic_commit
from virtual_ca.models import Chunk, ChunkMetadata, GraphEdge, GraphNode


def make_node(uid: str, label: str = "Section") -> GraphNode:
    return GraphNode(uid=uid, label=label, properties={})


def make_edge(source: str, target: str, edge_type: str = "MAPS_FROM", **props: object) -> GraphEdge:
    return GraphEdge(source_uid=source, target_uid=target, edge_type=edge_type, properties=props)


def make_chunk(uid: str, *, parent_uid: str | None = None) -> Chunk:
    return Chunk(
        uid=uid,
        doc_id="doc-1",
        statute_code="ITA_2025",
        entity_type="section",
        markdown_content="content",
        metadata=ChunkMetadata(parent_uid=parent_uid),
    )


def test_valid_commit_passes() -> None:
    report = validate_deterministic_commit(
        nodes=[make_node("ITA_2025:SEC:1"), make_node("ITA_1961:SEC:1")],
        edges=[make_edge("ITA_2025:SEC:1", "ITA_1961:SEC:1")],
        chunks=[make_chunk("ITA_2025:SEC:1")],
        evidence_texts={},
    )
    assert report.ok is True
    assert report.rejected == []


def test_rejections_for_bad_uids_labels_endpoints() -> None:
    bad_label = GraphNode.model_construct(uid="ITA_2025:SEC:1", label="Bogus", properties={})
    bad_type = GraphEdge.model_construct(
        source_uid="ITA_2025:SEC:1",
        target_uid="ITA_2025:SEC:1",
        edge_type="NOPE",
        key=None,
        properties={},
    )
    report = validate_deterministic_commit(
        nodes=[make_node("bad-uid"), bad_label],
        edges=[
            make_edge("ITA_2025:SEC:1", "ITA_2025:SEC:99"),
            bad_type,
        ],
        chunks=[],
        evidence_texts={},
    )
    assert report.ok is False
    joined = " ".join(report.rejected)
    assert "malformed UID" in joined
    assert "disallowed label" in joined
    assert "unknown target UID" in joined
    assert "disallowed type" in joined


def test_evidence_quote_verification() -> None:
    edge_ok = make_edge(
        "ITA_2025:SEC:1",
        "ITA_1961:SEC:1",
        evidence="row 2: 16 | Income from salary",
        evidence_source="#/tables/1",
    )
    edge_bad = make_edge(
        "ITA_2025:SEC:1",
        "ITA_1961:SEC:2",
        evidence="row 9: 99 | fabricated",
        evidence_source="#/tables/1",
    )
    report = validate_deterministic_commit(
        nodes=[
            make_node("ITA_2025:SEC:1"),
            make_node("ITA_1961:SEC:1"),
            make_node("ITA_1961:SEC:2"),
        ],
        edges=[edge_ok, edge_bad],
        chunks=[],
        evidence_texts={"#/tables/1": "row 2: 16 | Income from salary | 45 | 17"},
    )
    assert report.ok is False
    assert len(report.rejected) == 1
    assert "evidence quote not found" in report.rejected[0]


def test_text_evidence_uses_source_uid() -> None:
    edge_ok = make_edge("ITA_2025:SEC:1", "ITA_2025:SEC:15", evidence="section 15")
    edge_bad = make_edge("ITA_2025:SEC:1", "ITA_2025:SEC:16", evidence="section 99")
    report = validate_deterministic_commit(
        nodes=[
            make_node("ITA_2025:SEC:1"),
            make_node("ITA_2025:SEC:15"),
            make_node("ITA_2025:SEC:16"),
        ],
        edges=[edge_ok, edge_bad],
        chunks=[],
        evidence_texts={"ITA_2025:SEC:1": "see section 15 for details"},
    )
    assert report.ok is False
    assert len(report.rejected) == 1


def test_chunk_checks_duplicates_parent_entity() -> None:
    report = validate_deterministic_commit(
        nodes=[make_node("ITA_2025:SEC:1")],
        edges=[],
        chunks=[
            make_chunk("ITA_2025:SEC:1"),
            make_chunk("ITA_2025:SEC:1"),
            make_chunk(make_uid("ITA_2025", "SUB", "1-1"), parent_uid="ITA_2025:SEC:9"),
            make_chunk(make_uid("ITA_2025", "SUB", "1-2"), parent_uid="ITA_2025:SEC:1").model_copy(
                update={"entity_type": "bogus"}
            ),
        ],
        evidence_texts={},
    )
    joined = " ".join(report.rejected)
    assert "duplicate chunk uid" in joined
    assert "unknown parent_uid" in joined
    assert "disallowed entity_type" in joined
