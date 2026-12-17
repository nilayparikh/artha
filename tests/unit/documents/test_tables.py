"""Tests for the deterministic table pre-parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from virtual_ca.documents.formats import load_metadata_json
from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.documents.tables import (
    build_grid,
    build_manifests,
    build_table_manifest,
    guess_classification,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def test_build_grid_from_data_grid_pads_and_keeps_blank_cells() -> None:
    data = {
        "num_rows": 3,
        "num_cols": 4,
        "grid": [
            [{"text": "A"}, {"text": "B"}, {"text": "C"}, {"text": "D"}],
            [{"text": "16"}, {"text": "Income from salary"}, {"text": "45"}, {"text": "17"}],
            [{"text": ""}, {"text": "carry-over row"}],
        ],
    }
    grid = build_grid(data)
    assert grid.grid == [
        ["A", "B", "C", "D"],
        ["16", "Income from salary", "45", "17"],
        ["", "carry-over row", "", ""],
    ]


def test_build_grid_from_table_cells_expands_spans() -> None:
    cells = [
        {
            "text": "Banner",
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 0,
            "end_col_offset_idx": 2,
        },
        {
            "text": "Page",
            "start_row_offset_idx": 0,
            "end_row_offset_idx": 1,
            "start_col_offset_idx": 2,
            "end_col_offset_idx": 3,
        },
        {
            "text": "45",
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 3,
            "start_col_offset_idx": 1,
            "end_col_offset_idx": 2,
        },
    ]
    data = {"num_rows": 3, "num_cols": 3, "table_cells": cells}
    grid = build_grid(data)
    assert grid.grid == [
        ["Banner", "Banner", "Page"],
        ["", "45", ""],
        ["", "45", ""],
    ]


def test_build_grid_from_empty_data() -> None:
    assert build_grid({}).grid == []
    assert build_grid({"num_rows": 2, "num_cols": 2, "table_cells": []}).grid == [
        ["", ""],
        ["", ""],
    ]


def test_build_table_manifest_shape_and_headers() -> None:
    grid = [
        ["Chapters & Sections", "Chapters & Sections", "Page", "Parallel"],
        ["Section No.", "Chapter heading", "No.", "Section(s) of 1961 Act"],
        ["[1-3]", "CHAPTER I-PRELIMINARY", "1-28", ""],
        ["16", "Income from salary", "45", "17"],
    ]
    manifest = build_table_manifest(
        table_id="#/tables/0",
        doc_id="doc-1",
        page_no=12,
        caption="Tabular Mapping",
        heading="Tabular Mapping",
        grid=grid,
    )
    assert manifest.n_rows == 4
    assert manifest.n_cols == 4
    assert manifest.header_rows == grid[:2]
    assert manifest.first_rows == grid[:3]
    assert manifest.column_signature.startswith("Chapters & Sections | ")
    assert manifest.classification == "comparative_mapping_table"
    assert manifest.confidence == pytest.approx(0.85)
    assert manifest.page_no == 12


def test_guess_classification_variants() -> None:
    guess = guess_classification(
        caption="Rate slab for FY 2026-27", heading=None, n_cols=3, first_rows=[]
    )
    assert guess is not None
    assert guess[0] == "rate_or_slab_table"

    guess = guess_classification(caption=None, heading="Table of Contents", n_cols=2, first_rows=[])
    assert guess is not None
    assert guess[0] == "toc"

    guess = guess_classification(
        caption=None, heading="Form 3CD particulars", n_cols=5, first_rows=[]
    )
    assert guess is not None
    assert guess[0] == "compliance_or_form_table"

    assert (
        guess_classification(caption=None, heading=None, n_cols=2, first_rows=[["a", "b"]]) is None
    )


def test_guess_classification_4col_parallel_shape() -> None:
    guess = guess_classification(
        caption=None,
        heading=None,
        n_cols=4,
        first_rows=[["Section No.", "Chapter", "Page", "Parallel Section(s) of 1961 Act"]],
    )
    assert guess is not None
    assert guess[0] == "comparative_mapping_table"
    assert guess[1] == pytest.approx(0.7)


def test_build_manifests_from_fixture_document() -> None:
    metadata = load_metadata_json(FIXTURES / "metadata.json")
    doc = SourceBundleLoader().load_file(FIXTURES / "docling_sections.json", metadata=metadata)
    manifests = build_manifests(doc)
    assert len(manifests) == 2

    first, second = manifests
    assert first.page_no == 12
    assert first.n_rows == 4
    assert first.n_cols == 4
    assert first.caption is None
    assert first.heading is not None
    assert first.heading.startswith("Definitions. 2.")
    assert first.classification == "comparative_mapping_table"  # 4-col + parallel headers

    assert second.page_no == 13
    assert second.caption == (
        "Tabular Mapping - Sections of the Income-tax Act, 2025 vis-a-vis Income-tax Act, 1961"
    )
    assert second.classification == "comparative_mapping_table"
    assert second.confidence == pytest.approx(0.85)
