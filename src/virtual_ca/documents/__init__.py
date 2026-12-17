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
from virtual_ca.documents.segmentation import SectionSpan, SegmentationResult, segment_sections
from virtual_ca.documents.tables import (
    build_grid,
    build_manifests,
    build_table_manifest,
    guess_classification,
)

__all__ = [
    "BundleLoadError",
    "SectionSpan",
    "SegmentationResult",
    "SourceBundleLoader",
    "build_grid",
    "build_manifests",
    "build_table_manifest",
    "detect_format",
    "guess_classification",
    "infer_metadata",
    "is_docling_document",
    "is_page_number_only",
    "load_metadata_json",
    "segment_sections",
    "strip_furniture",
    "strip_markdown_image_refs",
    "strip_page_number_edges",
    "unwrap_docling",
]
