"""Shared builders for storage contract tests (backend-agnostic)."""

from __future__ import annotations

import math
import random

from virtual_ca.models import Chunk, ChunkMetadata, EntityType


def make_chunk(
    uid: str,
    *,
    statute_code: str = "ITA_2025",
    entity_type: EntityType = "section",
    title: str = "",
    content: str | None = None,
    metadata: ChunkMetadata | None = None,
    doc_id: str = "doc-1",
) -> Chunk:
    """Build a chunk with deterministic defaults for contract tests."""
    return Chunk(
        uid=uid,
        doc_id=doc_id,
        statute_code=statute_code,
        entity_type=entity_type,
        section_number=uid.rsplit(":", 1)[-1],
        title=title or uid,
        markdown_content=content if content is not None else f"Statutory text for {uid}",
        metadata=metadata if metadata is not None else ChunkMetadata(),
    )


def basis_vector(index: int, dim: int = 2560) -> list[float]:
    """Unit basis vector with a 1.0 at ``index`` and 0.0 elsewhere."""
    vector = [0.0] * dim
    vector[index % dim] = 1.0
    return vector


def unit_vectors(n: int, dim: int = 2560, seed: int = 42) -> list[list[float]]:
    """``n`` distinct random unit vectors (deterministic seed)."""
    rng = random.Random(seed)
    vectors: list[list[float]] = []
    for _ in range(n):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(value * value for value in raw))
        vectors.append([value / norm for value in raw])
    return vectors
