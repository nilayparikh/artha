"""Tests for baseline run-in section segmentation."""

from __future__ import annotations

from pathlib import Path

from virtual_ca.documents.loader import SourceBundleLoader
from virtual_ca.documents.segmentation import segment_sections
from virtual_ca.models import SourceBlock

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def block(text: str, *, page_no: int | None = None, label: str = "text") -> SourceBlock:
    return SourceBlock(
        block_id=f"b-{abs(hash(text)) % 10**9}",
        kind="text",
        label=label,
        text=text,
        page_no=page_no,
    )


def test_detects_run_in_sections_with_titles_and_pages() -> None:
    blocks = [
        block(
            "PRELIMINARY Short title, extent and commencement. 1. (1) This Act may be called "
            "the Income-tax Act, 2025.",
            page_no=2,
            label="code",
        ),
        block("Definitions. 2. (1) In this Act, unless the context otherwise requires—", page_no=2),
        block(
            "...computed. Income from salaries. 3. (1) The income chargeable under the head "
            '"Salaries" shall be computed.',
            page_no=3,
        ),
        block(
            "...any sum received. Income from other sources. 4. (1) Where any sum is received "
            "by the assessee, it shall be deemed to be income.",
            page_no=3,
        ),
    ]
    result = segment_sections(blocks, expected=[1, 2, 3, 4])
    assert [span.section_id for span in result.sections] == ["1", "2", "3", "4"]
    assert [span.section_number for span in result.sections] == [1, 2, 3, 4]
    assert [span.page_no for span in result.sections] == [2, 2, 3, 3]
    assert "Short title, extent and commencement" in result.sections[0].title
    assert result.sections[1].title == "Definitions"
    assert result.sections[2].title == "Income from salaries"
    assert result.sections[3].title == "Income from other sources"
    # Mid-block split: section 3 starts inside block 2.
    assert result.sections[2].start_block == 2
    assert result.sections[2].start_offset > 0
    # Last section runs to the end of the last text block.
    assert result.sections[-1].end_block == 3
    assert result.sections[-1].end_offset == len(blocks[3].text or "")
    assert result.warnings == []


def test_section_start_without_recoverable_title_uses_number_fallback() -> None:
    blocks = [block("...deemed to be income. 5. (1) Where the sum is received by the assessee.")]
    result = segment_sections(blocks, expected=[5])
    assert [span.section_id for span in result.sections] == ["5"]
    assert result.sections[0].title == ""
    assert result.sections[0].start_offset > 0


def test_missing_expected_sections_reported() -> None:
    blocks = [block("Short title. 1. (1) This Act...")]
    result = segment_sections(blocks, expected=[1, 2, 3])
    assert len(result.sections) == 1
    assert "sections not detected: 2, 3" in result.warnings


def test_line_lead_number_first_headings_markdown_and_toc() -> None:
    blocks = [
        block("## 1. Short title, extent and commencement\n(1) This Act may be called..."),
        block("## 2. Definitions\nIn this Act, unless the context otherwise requires—"),
    ]
    result = segment_sections(blocks, expected=[1, 2])
    assert [span.section_id for span in result.sections] == ["1", "2"]
    assert result.sections[0].title == "Short title, extent and commencement"
    assert result.sections[1].title == "Definitions"


def test_toc_page_number_suffix_stripped_from_title() -> None:
    blocks = [block("1. Short title, extent and commencement. 5")]
    result = segment_sections(blocks)
    assert len(result.sections) == 1
    assert result.sections[0].title == "Short title, extent and commencement"


def test_duplicate_number_keeps_first_in_sequence() -> None:
    blocks = [
        block("1. Short title, extent and commencement. 5"),  # TOC row
        block("Short title, extent and commencement. 1. (1) This Act may be called..."),  # body
    ]
    result = segment_sections(blocks, expected=[1])
    assert len(result.sections) == 1
    assert result.sections[0].start_block == 0
    assert result.sections[0].title == "Short title, extent and commencement"
    assert any("duplicate" in warning for warning in result.warnings)


def test_out_of_sequence_candidates_skipped_with_expected() -> None:
    # Late false candidates (schedule list style) must not displace body
    # sections already matched in sequence.
    blocks = [
        block("Short title. 1. (1) This Act..."),
        block("Definitions. 2. (1) In this Act..."),
        block("MINERALS 1. Aluminium ores. 2. Apatite and phosphatic ores."),  # schedule list
    ]
    result = segment_sections(blocks, expected=[1, 2])
    assert [span.section_id for span in result.sections] == ["1", "2"]
    assert result.sections[0].start_block == 0
    assert result.sections[1].start_block == 1


def test_cross_reference_phrases_rejected() -> None:
    blocks = [
        block(
            "...deduction referred to in section 15. The provisions of this section shall apply."
        ),
        block("...as per Rule 15. (2) The provisions shall apply."),
    ]
    result = segment_sections(blocks, expected=[15])
    assert result.sections == []
    assert "sections not detected: 15" in result.warnings


def test_non_monotonic_candidate_dropped() -> None:
    blocks = [
        block("Definitions. 2. (1) In this Act..."),
        block("Short title. 1. (1) This Act..."),
    ]
    result = segment_sections(blocks)
    assert [span.section_id for span in result.sections] == ["2"]
    assert any("non-monotonic" in warning for warning in result.warnings)


def test_segment_sections_on_markdown_fixture() -> None:
    doc = SourceBundleLoader().load_file(FIXTURES / "markdown_only.md")
    result = segment_sections(doc.blocks)
    assert [span.section_id for span in result.sections] == ["1", "2"]
    assert result.sections[0].title == "Short title, extent and commencement"
    assert result.sections[1].title == "Definitions"


def test_alpha_suffixed_section_ids() -> None:
    blocks = [block("Deduction in respect of certain incomes. 80C. (1) Where the assessee...")]
    result = segment_sections(blocks)
    assert [span.section_id for span in result.sections] == ["80C"]
    assert result.sections[0].section_number is None
