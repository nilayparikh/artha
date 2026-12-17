"""Deterministic table pre-parser: grids, manifests, heuristic classification.

Builds rectangular text grids from Docling table items (spans expanded),
summarizes shape/headers/first rows/caption/heading per table into a
:class:`~virtual_ca.models.TableManifest`, and attaches a coarse deterministic
classification guess. Row-level parsing/cross-page carry-over and
degraded-table quarantine are handled by the mapping row state machine; LLM
classification (``table_classifier_v1``) refines uncertain manifests during
enrichment.
"""

from __future__ import annotations

from typing import Any, Literal

from virtual_ca.models import (
    SourceBlock,
    SourceDocument,
    TableClassification,
    TableData,
    TableManifest,
)

_HEADER_KEYWORDS = frozenset(
    {
        "section",
        "chapter",
        "page",
        "parallel",
        "no.",
        "particular",
        "rate",
        "slab",
        "amount",
        "form",
        "rule",
        "assessment",
        "heading",
    }
)


def build_grid(table_data: dict[str, Any]) -> TableData:
    """Build a rectangular text grid from a Docling table item ``data``.

    Prefers the already-expanded ``data.grid``; falls back to offset-based
    ``data.table_cells``, filling every cell covered by a span with its text.
    """
    num_rows = int(table_data.get("num_rows") or 0)
    num_cols = int(table_data.get("num_cols") or 0)
    grid = table_data.get("grid")
    if isinstance(grid, list):
        rows: list[list[str]] = []
        for row in grid:
            if not isinstance(row, list):
                continue
            rows.append(
                [(cell.get("text") or "") if isinstance(cell, dict) else "" for cell in row]
            )
        return TableData(grid=_normalize_grid(rows, num_rows, num_cols))
    cells = table_data.get("table_cells")
    if not isinstance(cells, list):
        return TableData(grid=[])
    if num_rows <= 0 or num_cols <= 0:
        num_rows, num_cols = _grid_extent(cells)
    if num_rows <= 0 or num_cols <= 0:
        return TableData(grid=[])
    blank = [[""] * num_cols for _ in range(num_rows)]
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        text = cell.get("text")
        if not isinstance(text, str):
            continue
        start_row = int(cell.get("start_row_offset_idx") or 0)
        end_row = int(cell.get("end_row_offset_idx") or start_row + 1)
        start_col = int(cell.get("start_col_offset_idx") or 0)
        end_col = int(cell.get("end_col_offset_idx") or start_col + 1)
        for row in range(max(start_row, 0), min(end_row, num_rows)):
            for col in range(max(start_col, 0), min(end_col, num_cols)):
                blank[row][col] = text
    return TableData(grid=blank)


def _normalize_grid(rows: list[list[str]], num_rows: int, num_cols: int) -> list[list[str]]:
    if num_cols <= 0:
        num_cols = max((len(row) for row in rows), default=0)
    result = [(row + [""] * max(0, num_cols - len(row)))[:num_cols] for row in rows]
    if num_rows > len(result):
        result.extend([""] * num_cols for _ in range(num_rows - len(result)))
    return result


def _grid_extent(cells: list[Any]) -> tuple[int, int]:
    end_row = max(
        (int(c.get("end_row_offset_idx") or 0) for c in cells if isinstance(c, dict)),
        default=0,
    )
    end_col = max(
        (int(c.get("end_col_offset_idx") or 0) for c in cells if isinstance(c, dict)),
        default=0,
    )
    return end_row, end_col


def build_manifests(doc: SourceDocument) -> list[TableManifest]:
    """Build one :class:`TableManifest` per table block of a document.

    The surrounding heading is the nearest preceding non-empty text block;
    the caption is that block when its label is ``caption``.
    """
    manifests: list[TableManifest] = []
    for index, block in enumerate(doc.blocks):
        if block.kind != "table" or block.table is None:
            continue
        heading, caption = _surrounding_text(doc.blocks, index)
        manifests.append(
            build_table_manifest(
                table_id=block.block_id,
                doc_id=doc.doc_id,
                page_no=block.page_no,
                caption=caption,
                heading=heading,
                grid=block.table.grid,
            )
        )
    return manifests


def _surrounding_text(blocks: list[SourceBlock], index: int) -> tuple[str | None, str | None]:
    for previous in reversed(blocks[:index]):
        if previous.kind != "text" or not previous.text:
            continue
        text = previous.text.strip()
        if not text:
            continue
        heading = text[:200]
        caption = text[:300] if previous.label == "caption" else None
        return heading, caption
    return None, None


def build_table_manifest(
    *,
    table_id: str,
    doc_id: str | None,
    page_no: int | None,
    caption: str | None,
    heading: str | None,
    grid: list[list[str]],
) -> TableManifest:
    """Summarize one table grid into a deterministic ``TableManifest``."""
    n_rows = len(grid)
    n_cols = max((len(row) for row in grid), default=0)
    header_rows, first_rows = _rows(grid)
    if header_rows:
        column_signature = " | ".join(header_rows[0])[:160]
    elif first_rows:
        column_signature = " | ".join(first_rows[0])[:160]
    else:
        column_signature = ""
    classification: TableClassification | None = None
    confidence: float | None = None
    notes: str | None = None
    guess = guess_classification(
        caption=caption, heading=heading, n_cols=n_cols, first_rows=first_rows
    )
    if guess is not None:
        classification, confidence, notes = guess
    quality: Literal["ok", "degraded"] = (
        "degraded" if classification == "degraded_unreadable" else "ok"
    )
    return TableManifest(
        table_id=table_id,
        doc_id=doc_id,
        page_no=page_no,
        caption=caption,
        heading=heading,
        n_rows=n_rows,
        n_cols=n_cols,
        column_signature=column_signature,
        header_rows=header_rows,
        first_rows=first_rows,
        classification=classification,
        confidence=confidence,
        notes=notes,
        quality=quality,
    )


def _rows(grid: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    header_rows: list[list[str]] = []
    for row in grid[:3]:
        if _looks_like_header(row):
            header_rows.append(row)
        else:
            break
    return header_rows, grid[:3]


def _looks_like_header(row: list[str]) -> bool:
    non_blank = [cell for cell in row if cell.strip()]
    if not non_blank or _looks_like_data(row):
        return False
    hits = sum(
        1 for cell in non_blank if any(keyword in cell.casefold() for keyword in _HEADER_KEYWORDS)
    )
    return hits >= max(1, len(non_blank) // 2)


def _looks_like_data(row: list[str]) -> bool:
    first = row[0].strip() if row else ""
    return bool(first) and (first[0].isdigit() or first.startswith("["))


def guess_classification(
    *,
    caption: str | None,
    heading: str | None,
    n_cols: int,
    first_rows: list[list[str]],
) -> tuple[TableClassification, float, str] | None:
    """Deterministic heuristic table guess (refined by the LLM classifier during enrichment)."""
    if looks_rotated(first_rows[:2]):
        return (
            "degraded_unreadable",
            0.9,
            "rotated schedule-mapping header detected; excluded",
        )
    text = " ".join(filter(None, (caption, heading))).casefold()
    if "mapping" in text or "vis-a-vis" in text:
        return "comparative_mapping_table", 0.85, "caption/heading mentions mapping"
    joined = " ".join(" ".join(row) for row in first_rows).casefold()
    if n_cols == 4 and "parallel" in joined and ("section" in joined or "page" in joined):
        return (
            "comparative_mapping_table",
            0.7,
            "4-column shape with section/page/parallel headers",
        )
    if "contents" in text:
        return "toc", 0.6, "caption/heading mentions contents"
    if "index" in text:
        return "index", 0.6, "caption/heading mentions index"
    if "rate" in text or "slab" in text:
        return "rate_or_slab_table", 0.6, "caption/heading mentions rates/slabs"
    if "rate" in joined or "slab" in joined:
        return "rate_or_slab_table", 0.55, "table cells mention rates/slabs"
    if "form" in text or "compliance" in text:
        return "compliance_or_form_table", 0.5, "caption/heading mentions forms/compliance"
    if any(token in joined for token in ("form no.", "due date", "return", "audit report")):
        return "compliance_or_form_table", 0.45, "table cells mention forms/compliance"
    return None


def looks_rotated(head_rows: list[list[str]]) -> bool:
    """Detect rotated/garbled schedule-mapping tables from their header rows.

    The reference bundle's rotated tables (pp. 41-83) scramble the header
    text ``Parallel Section(s) of Income-tax Act, 1961`` into the first rows
    and lose the clean ``Section No.`` column header.
    """
    head = " ".join(" ".join(row) for row in head_rows)
    if "parallel section" not in head.casefold():
        return False
    return "section no." not in head.casefold()
