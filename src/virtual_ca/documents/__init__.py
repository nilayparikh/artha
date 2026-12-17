"""Offline post-Docling bundle loading, format normalization, tables, and segmentation."""

from virtual_ca.documents.formats import (
    detect_format,
    infer_metadata,
    is_docling_document,
    load_metadata_json,
    unwrap_docling,
)
from virtual_ca.documents.furniture import (
    is_page_number_only,
    strip_furniture,
    strip_markdown_image_refs,
    strip_page_number_edges,
)
from virtual_ca.documents.loader import BundleLoadError, SourceBundleLoader
from virtual_ca.documents.mapping_tables import (
    MappingParseResult,
    SectionMapping,
    parse_mapping_tables,
)
from virtual_ca.documents.normalize import (
    OldSectionRef,
    concept_uid,
    make_uid,
    normalize_section_id,
    parse_old_section_cell,
    parse_uid,
    section_key,
    statute_uid,
)
from virtual_ca.documents.segmentation import (
    ChapterSpan,
    ScheduleSpan,
    SectionSpan,
    SegmentationResult,
    SubUnit,
    detect_chapters,
    detect_schedules,
    segment_sections,
    span_text,
    split_sub_units,
)
from virtual_ca.documents.tables import (
    build_grid,
    build_manifests,
    build_table_manifest,
    guess_classification,
    looks_rotated,
)

__all__ = [
    "BundleLoadError",
    "ChapterSpan",
    "MappingParseResult",
    "OldSectionRef",
    "ScheduleSpan",
    "SectionMapping",
    "SectionSpan",
    "SegmentationResult",
    "SourceBundleLoader",
    "SubUnit",
    "build_grid",
    "build_manifests",
    "build_table_manifest",
    "concept_uid",
    "detect_chapters",
    "detect_format",
    "detect_schedules",
    "guess_classification",
    "infer_metadata",
    "is_docling_document",
    "is_page_number_only",
    "load_metadata_json",
    "looks_rotated",
    "make_uid",
    "normalize_section_id",
    "parse_mapping_tables",
    "parse_old_section_cell",
    "parse_uid",
    "section_key",
    "segment_sections",
    "span_text",
    "split_sub_units",
    "statute_uid",
    "strip_furniture",
    "strip_markdown_image_refs",
    "strip_page_number_edges",
    "unwrap_docling",
]
