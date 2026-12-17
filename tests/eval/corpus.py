"""Offline golden-eval corpus built on the synthetic serving KB."""

from __future__ import annotations

from pathlib import Path

from tests.unit.serving.helpers import (
    DIM,
    add_note,
    build_serving_kb,
    lexical_vector,
    make_lexical_embeddings,
    make_settings,
)
from virtual_ca.config import Settings
from virtual_ca.models import (
    Applicability,
    Chunk,
    ChunkMetadata,
    GraphEdge,
    GraphNode,
)
from virtual_ca.serving.agent import ServingAgent
from virtual_ca.storage.factory import Storage


async def build_eval_kb(tmp_path: Path) -> tuple[Storage, Settings]:
    settings = make_settings(
        default_query_top_k=8,
        expansion_top_k=5,
        context_max_chars=24000,
    )
    storage, settings, _doc = await build_serving_kb(
        tmp_path, settings=settings, name="golden_eval"
    )
    add_note(
        storage,
        settings,
        uid="ITA_2025:MEM:SEC-15-summary",
        kind="summary",
        title="Section 15 summary",
        content=(
            "Section 15 allows a deduction under the new regime for payments claimed in the "
            "prescribed form subject to the return-filing condition."
        ),
        applicability=Applicability(
            statute_year="2025",
            assessment_year="AY 2026-27",
            taxpayer_categories=["Individual", "HUF"],
            regime="new",
        ),
        section_number="15",
        source_uid="ITA_2025:SEC:15",
    )
    add_note(
        storage,
        settings,
        uid="ITA_2025:MEM:TBL-0002-fact-01",
        kind="table_fact",
        title="New regime corporate rate 25%",
        content=(
            "Under the new regime, a Company is taxed at 25% for AY 2026-27 on specified "
            "business income."
        ),
        applicability=Applicability(
            statute_year="2025",
            assessment_year="AY 2026-27",
            taxpayer_categories=["Company"],
            regime="new",
        ),
        section_number="30",
        source_uid="ITA_2025:SEC:30",
    )
    storage.graph.upsert_node(
        GraphNode(
            uid="CONCEPT:capital-expenditure",
            label="Concept",
            properties={
                "name": "Capital expenditure",
                "slug": "capital-expenditure",
                "facet": False,
            },
        )
    )
    storage.graph.upsert_edge(
        GraphEdge(
            source_uid="ITA_2025:SEC:25",
            target_uid="CONCEPT:capital-expenditure",
            edge_type="TAGGED_WITH",
            properties={"confidence": 0.9, "evidence": "capital expenditure deduction"},
        )
    )
    # An omitted-mapping provision (not produced by the mapping table parser,
    # but part of the controlled mapping vocabulary and verifier checks).
    omitted_chunk = Chunk(
        uid="ITA_2025:SEC:40",
        doc_id="doc-serving",
        statute_code="ITA_2025",
        entity_type="section",
        section_number="40",
        title="Omitted provision",
        markdown_content=(
            "Omitted provision. 40. This provision corresponds to a 1961 Act provision "
            "that has been omitted and has no direct equivalent."
        ),
        metadata=ChunkMetadata(
            context_header="Omitted provision — Section 40, Income-tax Act, 2025",
            mapping_type="omitted",
            mapping_remarks="No corresponding 1961 Act provision",
            method="deterministic",
        ),
    )
    storage.fts.index_chunks([omitted_chunk])
    storage.vector.upsert(
        [omitted_chunk],
        [
            lexical_vector(
                f"{omitted_chunk.metadata.context_header}\n{omitted_chunk.title}\n"
                f"{omitted_chunk.statute_code}\n{omitted_chunk.markdown_content}",
                settings.embedding_dim,
            )
        ],
    )
    storage.graph.upsert_node(
        GraphNode(
            uid="ITA_2025:SEC:40",
            label="Section",
            properties={
                "section_number": "40",
                "title": "Omitted provision",
                "statute_code": "ITA_2025",
                "stub": False,
                "has_full_text": True,
            },
        )
    )
    return storage, settings


def make_eval_agent(
    storage: Storage,
    settings: Settings,
) -> ServingAgent:
    return ServingAgent(
        storage,
        settings=settings,
        embeddings=make_lexical_embeddings(settings),
    )


__all__ = ["DIM", "build_eval_kb", "make_eval_agent"]
