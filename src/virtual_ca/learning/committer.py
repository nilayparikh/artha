"""Deterministic long-term-memory commit (graph + FTS; vectors in Phase 4)."""

from __future__ import annotations

from collections.abc import Sequence

from virtual_ca.models import Chunk, GraphEdge, GraphNode
from virtual_ca.storage.protocols import FTSStore, GraphStore


class MemoryCommitter:
    """Commits validated deterministic extractions to the graph and FTS."""

    def __init__(self, graph: GraphStore, fts: FTSStore) -> None:
        self._graph = graph
        self._fts = fts

    def commit(
        self,
        *,
        doc_id: str,
        nodes: Sequence[GraphNode],
        edges: Sequence[GraphEdge],
        chunks: Sequence[Chunk],
        force: bool,
    ) -> None:
        """Upsert graph + FTS content; ``force`` reconciles stale content first.

        All upserts are idempotent, so re-learning identical content is a
        zero-net-change operation even under ``force``.
        """
        if force:
            self._graph.delete_by_doc(doc_id)
            self._fts.delete_by_doc(doc_id)
        self._graph.upsert_nodes(list(nodes))
        self._graph.upsert_edges(list(edges))
        self._graph.flush()
        if chunks:
            self._fts.index_chunks(list(chunks))
