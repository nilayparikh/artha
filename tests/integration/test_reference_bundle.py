"""Local regression against the real reference bundle (skipped when absent).

``data/examples/income-tax-act-2025-india/`` is git-ignored; these assertions
pin Phase 2 acceptance (canonical blocks, 303 tables, furniture stripping),
baseline segmentation, and the Phase 3 deterministic learn (536 mapping rows,
43 degraded rotated tables excluded, validated zero-reject commit).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import chromadb
import pytest

from virtual_ca.config import Settings
from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.documents.segmentation import segment_sections
from virtual_ca.documents.tables import build_manifests
from virtual_ca.learning.agent import LearningAgent
from virtual_ca.storage.factory import create_local_storage

BUNDLE = Path("data/examples/income-tax-act-2025-india/Income-Tax-Act-2025.json")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not BUNDLE.is_file(), reason="reference bundle not present"),
]


def test_reference_bundle_loads_to_canonical_blocks() -> None:
    doc = SourceBundleLoader().load_file(BUNDLE)
    assert doc.source_format == "docling_json_raw"
    assert doc.page_count == 910
    assert len(doc.sha256) == 64
    assert doc.metadata.statute_code == "ITA_2025"
    assert sum(1 for block in doc.blocks if block.kind == "table") == 303
    assert doc.blocks[0].kind == "text"

    joined = "\n".join(block.text or "" for block in doc.blocks)
    assert "Direct Taxes Committee" not in joined
    assert "[Sec" not in joined


def test_reference_bundle_table_manifests() -> None:
    doc = SourceBundleLoader().load_file(BUNDLE)
    manifests = build_manifests(doc)
    assert len(manifests) == 303
    # The 29 clean section-mapping tables on pp. 12-40 get the deterministic
    # mapping guess; the rotated schedule tables do not.
    mapping = [
        manifest for manifest in manifests if manifest.classification == "comparative_mapping_table"
    ]
    assert len(mapping) >= 29
    assert all(manifest.n_cols >= 1 and manifest.n_rows >= 1 for manifest in manifests)


def test_reference_bundle_baseline_segmentation() -> None:
    doc = SourceBundleLoader().load_file(BUNDLE)
    result = segment_sections(doc.blocks, expected=range(1, 537))
    assert len(result.sections) >= 400
    assert result.sections[0].section_number == 1
    assert result.sections[0].page_no == 84
    assert result.sections[-1].section_number == 536
    missing = [w for w in result.warnings if w.startswith("sections not detected")]
    assert len(missing) == 1  # baseline report; Phase 3 targets 536/536 or reported misses


def test_reference_bundle_deterministic_learn(tmp_path: Path) -> None:
    storage = create_local_storage(
        tmp_path / "kb",
        chroma_client=chromadb.EphemeralClient(),
        collection_name="reference_bundle_learn",
    )
    agent = LearningAgent(storage, settings=Settings(_env_file=None))
    doc = SourceBundleLoader().load_file(BUNDLE)
    report = asyncio.run(
        agent.learn_document(doc, run_id="reference-learn", mode="off", dry_run=True)
    )
    assert report.status == "dry_run"
    assert report.rejected == []  # every deterministic proposal validates
    assert report.counts["mappings"] == 536
    assert report.counts["sections"] >= 490  # remaining misses reported in warnings
    assert report.counts["degraded_tables"] == 43  # rotated schedule tables excluded
    assert report.counts["maps_from_edges"] >= 550
    assert report.counts["chunks"] >= 3000
    assert report.counts["nodes"] >= 3800
    assert report.counts["edges"] >= 6000
    assert any("sections not detected" in w for w in report.warnings)
    storage.close()


def test_reference_bundle_auto_dry_run_limited(tmp_path: Path) -> None:
    from tests.unit.learning.helpers import make_llm

    storage = create_local_storage(
        tmp_path / "kb_auto",
        chroma_client=chromadb.EphemeralClient(),
        collection_name="reference_bundle_auto",
        embedding_dim=8,
    )
    settings = Settings(_env_file=None, embedding_dim=8)
    batch_sizes: list[int] = []

    def handler(payload: object, prompt: str, data: dict[str, object]) -> object:
        del payload
        if prompt == "table_classifier_v1":
            tables = data["tables"]
            assert isinstance(tables, list)
            batch_sizes.append(len(tables))
            return {
                "tables": [
                    {
                        "table_id": entry["table_id"],
                        "classification": "other",
                        "confidence": 0.85,
                        "column_roles": {
                            "new_col": None,
                            "old_col": None,
                            "title_col": None,
                            "page_col": None,
                            "remarks_col": None,
                        },
                        "direction": None,
                        "statute_hint": None,
                        "applicability_hint": None,
                        "notes": None,
                    }
                    for entry in tables
                ]
            }
        if prompt == "section_enricher_v1":
            section_number = str(data["section_number"])
            text = str(data["section_text"])
            return {
                "context_header": f"Context header for section {section_number}.",
                "applicability": {
                    "statute_year": None,
                    "assessment_year": None,
                    "tax_year": None,
                    "taxpayer_categories": [],
                    "regime": "unspecified",
                    "conditions": [],
                },
                "concepts": [],
                "implicit_links": [],
                "summary": f"Summary of section {section_number}.",
                "mapping_explanation": None,
                "evidence_quotes": [text[:80].strip()],
                "confidence": 0.9,
            }
        raise AssertionError(f"unexpected prompt {prompt}")

    llm = make_llm(settings, handler, cache=storage.llm_cache)  # type: ignore[arg-type]
    agent = LearningAgent(storage, settings=settings, llm=llm)
    doc = SourceBundleLoader().load_file(BUNDLE)
    report = asyncio.run(
        agent.learn_document(
            doc, run_id="ref-auto-limited", mode="auto", dry_run=True, limit_sections=3
        )
    )
    assert report.status == "dry_run"
    assert report.counts["tables_classified"] == 233
    assert all(size <= 10 for size in batch_sizes)
    assert len(batch_sizes) == 24
    assert report.counts["sections_enriched"] == 3
    assert report.counts["memory_notes"] == 3
    assert report.llm_calls == len(batch_sizes) + 3
    assert report.rejected == []
    assert storage.registry.count() == 0
    assert storage.fts.count() == 0
    assert storage.graph.stats() == {"nodes": 0, "edges": 0}
    storage.close()
