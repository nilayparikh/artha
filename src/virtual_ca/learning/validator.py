"""Deterministic validation gate for graph/chunk commits (no LLM).

Phase 3 scope: structural validation of deterministic extractions — UID
format, label/edge-type whitelists, endpoint resolution, chunk parent links,
and evidence verification against the source registry. Phase 4 extends this
with LLM proposal gates (schema/enum checks, UID resolution against the
graph, evidence quotes, numeric fact checks, confidence thresholds).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import Field

from virtual_ca.documents.normalize import parse_uid
from virtual_ca.models import (
    EDGE_LABELS,
    ENTITY_TYPES,
    NODE_LABELS,
    Chunk,
    GraphEdge,
    GraphNode,
    _Model,
)


class ValidationReport(_Model):
    """Outcome of deterministic commit validation."""

    ok: bool = True
    rejected: list[str] = Field(default_factory=list)


_WHITESPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).casefold().strip()


def validate_deterministic_commit(
    *,
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
    chunks: Sequence[Chunk],
    evidence_texts: dict[str, str],
) -> ValidationReport:
    """Validate nodes/edges/chunks before commit.

    ``evidence_texts`` maps a source key to the text an edge's evidence quote
    must occur in: section UIDs for text-derived edges and table ids for
    mapping-row evidence (edges carry ``evidence_source`` in that case).
    """
    rejected: list[str] = []
    node_uids = {node.uid for node in nodes}

    seen_nodes: set[str] = set()
    for node in nodes:
        if node.uid in seen_nodes:
            rejected.append(f"duplicate node uid {node.uid!r}")
            continue
        seen_nodes.add(node.uid)
        if parse_uid(node.uid) is None:
            rejected.append(f"node {node.uid!r}: malformed UID")
        if node.label not in NODE_LABELS:
            rejected.append(f"node {node.uid!r}: disallowed label {node.label!r}")

    for edge in edges:
        if edge.edge_type not in EDGE_LABELS:
            rejected.append(
                f"edge {edge.source_uid}->{edge.target_uid}: disallowed type {edge.edge_type!r}"
            )
            continue
        if edge.source_uid not in node_uids:
            rejected.append(f"edge {edge.source_uid}->{edge.target_uid}: unknown source UID")
        if edge.target_uid not in node_uids:
            rejected.append(f"edge {edge.source_uid}->{edge.target_uid}: unknown target UID")
        evidence = edge.properties.get("evidence")
        if isinstance(evidence, str) and evidence.strip():
            evidence_source = edge.properties.get("evidence_source")
            source_text = (
                evidence_texts.get(str(evidence_source), "")
                if isinstance(evidence_source, str)
                else evidence_texts.get(edge.source_uid, "")
            )
            if source_text and _normalize(evidence) not in _normalize(source_text):
                rejected.append(
                    f"edge {edge.source_uid}->{edge.target_uid}: evidence quote not found "
                    f"in source text"
                )

    seen_chunks: set[str] = set()
    for chunk in chunks:
        if chunk.uid in seen_chunks:
            rejected.append(f"duplicate chunk uid {chunk.uid!r}")
            continue
        seen_chunks.add(chunk.uid)
        if parse_uid(chunk.uid) is None:
            rejected.append(f"chunk {chunk.uid!r}: malformed UID")
        if chunk.entity_type not in ENTITY_TYPES:
            rejected.append(f"chunk {chunk.uid!r}: disallowed entity_type {chunk.entity_type!r}")
        if chunk.metadata.parent_uid is not None and chunk.metadata.parent_uid not in node_uids:
            rejected.append(
                f"chunk {chunk.uid!r}: unknown parent_uid {chunk.metadata.parent_uid!r}"
            )

    return ValidationReport(ok=not rejected, rejected=rejected)
