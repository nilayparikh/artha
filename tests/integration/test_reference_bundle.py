"""Local regression against the real reference bundle (skipped when absent).

``data/examples/income-tax-act-2025-india/`` is git-ignored; these assertions
pin Phase 2 acceptance (canonical blocks, 303 tables, furniture stripping)
plus baseline segmentation quality. Phase 3 extends this with mapping-table,
row-state-machine, and 536/536-section assertions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.documents.segmentation import segment_sections
from virtual_ca.documents.tables import build_manifests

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
