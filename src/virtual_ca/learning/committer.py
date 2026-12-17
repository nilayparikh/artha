"""Long-term-memory commit: graph + FTS + contextual embedding batches (Chroma).

Commit order: optionally reconcile stale content for ``doc_id`` → FTS
canonical chunks → contextualized embedding batches (validated 2,560-dim
vectors, L2-normalized) → VectorStore upsert → graph upsert → atomic graph
flush. Embedding failures degrade gracefully: graph + FTS still commit and a
warning is reported.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from virtual_ca.clients.embeddings import EmbeddingsClient, EmbeddingsError
from virtual_ca.models import Chunk, GraphEdge, GraphNode
from virtual_ca.storage.protocols import FTSStore, GraphStore, VectorStore

logger = logging.getLogger(__name__)

EMBED_SLICE_SIZE = 64


def embedding_text(chunk: Chunk) -> str:
    """Contextualized embedding text: ``context_header + title + statute + markdown``."""
    parts = [
        chunk.metadata.context_header.strip(),
        chunk.title.strip(),
        chunk.statute_code.strip(),
        chunk.markdown_content.strip(),
    ]
    return "\n".join(part for part in parts if part)


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return a unit-length copy of ``vector`` (zero vectors unchanged)."""
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        return values
    return [value / norm for value in values]


@dataclass
class CommitResult:
    """Result of one LTM commit: embedded chunk count + degradation warnings."""

    embedded: int = 0
    warnings: list[str] = field(default_factory=list)


class MemoryCommitter:
    """Commits validated graph nodes/edges, FTS chunks and Chroma vectors."""

    def __init__(
        self,
        graph: GraphStore,
        fts: FTSStore,
        vector: VectorStore | None = None,
    ) -> None:
        self._graph = graph
        self._fts = fts
        self._vector = vector

    async def commit(
        self,
        *,
        doc_id: str,
        nodes: Sequence[GraphNode],
        edges: Sequence[GraphEdge],
        chunks: Sequence[Chunk],
        force: bool,
        embeddings: EmbeddingsClient | None = None,
    ) -> CommitResult:
        """Upsert FTS, embeddings/vector store, and graph; ``force`` reconciles first.

        All upserts are idempotent, so re-learning identical content is a
        zero-net-change operation even under ``force``.
        """
        result = CommitResult()
        if force:
            self._graph.delete_by_doc(doc_id)
            self._fts.delete_by_doc(doc_id)
            if self._vector is not None:
                self._vector.delete_by_doc(doc_id)

        chunk_list = list(chunks)
        if chunk_list:
            self._fts.index_chunks(chunk_list)

        if self._vector is not None and chunk_list:
            if embeddings is None:
                result.warnings.append(
                    "no embedding client available; vector store was not updated"
                )
            else:
                for start in range(0, len(chunk_list), EMBED_SLICE_SIZE):
                    batch = chunk_list[start : start + EMBED_SLICE_SIZE]
                    texts = [embedding_text(chunk) for chunk in batch]
                    try:
                        vectors = await embeddings.embed_documents(texts)
                    except (EmbeddingsError, ValueError) as exc:
                        remaining = len(chunk_list) - start
                        message = (
                            f"embedding failed ({remaining} chunk(s) not vector-indexed): {exc}"
                        )
                        logger.warning(message)
                        result.warnings.append(message)
                        break
                    normalized = [l2_normalize(vector) for vector in vectors]
                    self._vector.upsert(batch, normalized)
                    result.embedded += len(batch)

        self._graph.upsert_nodes(list(nodes))
        self._graph.upsert_edges(list(edges))
        self._graph.flush()
        return result
