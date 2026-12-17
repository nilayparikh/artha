"""Baseline run-in section segmentation (deterministic, LLM-free).

Detects Act-style section headings in canonical text blocks:

- **Run-in (title before number):** ``Title. N. (1)`` / ``Title. N.`` where the
  title is the sentence immediately preceding the section number. Titles that
  are cross-reference phrases (``...in section 15. The...``) are rejected via a
  banned-word check, and ``N.`` must be followed by ``(1)`` or a capitalized
  word (which excludes ``...in section 162. (11) In...`` style citations).
- **Line-lead (number before title):** ``N. Title`` at the start of a line
  (table-of-contents rows, Markdown ``## N. Title`` headings).

An optional ``expected`` sequence of section numbers (e.g. ``1..536`` for the
2025 Act) acts as a hard acceptance filter and drives the missing-coverage
report. Candidate selection is a greedy sequence alignment over position
order: for each expected number, the **first** candidate at or after the
previous selection is kept, so table-of-contents rows, schedule mineral
lists, and cross-references with out-of-sequence numbers are skipped instead
of displacing the real body headings. Without ``expected``, candidates are
kept in strictly increasing first-occurrence order. Proviso/explanation
sub-splitting is provided separately via ``split_sub_units``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from virtual_ca.models import SourceBlock, SubSectionKind, _Model

_TITLE_BEFORE_NUM_RE = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}[A-Z]{0,2})\.[ \t]*"
    r"(?=\([ \t]*1[ \t]*\)[ \t]*(?:[A-Z(])|[ \t]*[A-Z]|\[[ \t]*Read with)"
)
_LINE_LEAD_NUM_RE = re.compile(
    r"(?m)(?:^|\n)\s*[#]*\s*(?P<num>\d{1,3}[A-Z]{0,2})\.\s*(?P<title>[A-Z][^\n(]{1,150})"
)
_TITLE_BEFORE_RE = re.compile(r"(?:^|\n|[.;]\s)(?P<title>[^\n.;]{1,150})$")
_TRAILING_PAGE_REF = re.compile(r"\s*\d{1,4}\s*$")
_BANNED_TITLE_WORDS = frozenset(
    {
        "section",
        "sections",
        "sub-section",
        "subsection",
        "rule",
        "rules",
        "schedule",
        "chapter",
        "clause",
        "article",
        "form",
        "annexure",
        "appendix",
        "page",
        "pages",
    }
)


class SectionSpan(_Model):
    """One detected section with position anchors over the block sequence.

    ``start_block``/``start_offset`` and ``end_block``/``end_offset`` bound the
    section's text (offset = character index within that block's text). The
    final section ends at the end of the last text block.
    """

    section_id: str
    section_number: int | None = None
    title: str = ""
    page_no: int | None = None
    start_block: int
    start_offset: int
    end_block: int
    end_offset: int


class SegmentationResult(_Model):
    """Ordered section spans plus deterministic warnings (coverage/monotonicity)."""

    sections: list[SectionSpan] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


@dataclass
class _Candidate:
    block: int
    start: int
    end: int
    num: str
    num_base: int
    title: str


def segment_sections(
    blocks: Sequence[SourceBlock], *, expected: Sequence[int] | None = None
) -> SegmentationResult:
    """Detect run-in/line-lead section headings across text blocks."""
    expected_list: list[int] | None = None
    expected_set: set[int] | None = None
    if expected:
        expected_list = [int(value) for value in expected]
        expected_set = set(expected_list)

    warnings: list[str] = []
    collected: list[_Candidate] = []
    text_positions = [
        (index, block) for index, block in enumerate(blocks) if block.kind == "text" and block.text
    ]
    for index, block in text_positions:
        text = block.text or ""
        for match in _TITLE_BEFORE_NUM_RE.finditer(text):
            num_str = match.group("num")
            num_base = _num_base(num_str)
            if expected_set is not None and num_base not in expected_set:
                continue
            before = _title_before(text, match.start())
            if before is not None:
                collected.append(
                    _Candidate(index, before[0], match.end(), num_str, num_base, before[1])
                )
                continue
            # ". N. (1)" structure with no recoverable title sentence.
            if re.match(r"\s*\(\s*1\s*\)\s*[A-Z]", text[match.end() :]):
                collected.append(
                    _Candidate(index, match.start(), match.end(), num_str, num_base, "")
                )
        for match in _LINE_LEAD_NUM_RE.finditer(text):
            num_str = match.group("num")
            num_base = _num_base(num_str)
            if expected_set is not None and num_base not in expected_set:
                continue
            title = match.group("title").strip()
            title = _TRAILING_PAGE_REF.sub("", title).rstrip(" .")
            if not _valid_title(title):
                continue
            collected.append(
                _Candidate(index, match.start("num"), match.end("num"), num_str, num_base, title)
            )

    collected.sort(key=lambda candidate: (candidate.block, candidate.start))
    duplicate_count = len(collected) - len({candidate.num_base for candidate in collected})

    spans: list[SectionSpan] = []
    chosen: list[_Candidate] = []
    previous: _Candidate | None = None
    if expected_list is not None:
        pointer = 0
        for candidate in collected:
            while pointer < len(expected_list) and expected_list[pointer] < candidate.num_base:
                pointer += 1
            if pointer < len(expected_list) and expected_list[pointer] == candidate.num_base:
                chosen.append(candidate)
                pointer += 1
    else:
        for candidate in collected:
            if previous is not None and candidate.num_base <= previous.num_base:
                warnings.append(
                    f"dropped non-monotonic section candidate {candidate.num!r} "
                    f"(block {candidate.block}) after section {previous.num!r}"
                )
                continue
            chosen.append(candidate)
            previous = candidate
    for candidate in chosen:
        if spans:
            spans[-1].end_block = candidate.block
            spans[-1].end_offset = candidate.start
        spans.append(
            SectionSpan(
                section_id=candidate.num,
                section_number=(
                    candidate.num_base if re.fullmatch(r"\d+", candidate.num) else None
                ),
                title=candidate.title,
                page_no=blocks[candidate.block].page_no,
                start_block=candidate.block,
                start_offset=candidate.start,
                end_block=candidate.block,
                end_offset=candidate.end,
            )
        )
    if spans and text_positions:
        last_block_index, last_block = text_positions[-1]
        spans[-1].end_block = last_block_index
        spans[-1].end_offset = len(last_block.text or "")
    if duplicate_count:
        warnings.append(f"ignored {duplicate_count} duplicate/out-of-sequence section candidate(s)")
    if expected_list is not None:
        chosen_numbers = {candidate.num_base for candidate in chosen}
        missing = [number for number in expected_list if number not in chosen_numbers]
        if missing:
            shown = ", ".join(str(number) for number in missing[:20])
            suffix = "" if len(missing) <= 20 else f" (+{len(missing) - 20} more)"
            warnings.append(f"sections not detected: {shown}{suffix}")
    return SegmentationResult(sections=spans, warnings=warnings)


def _num_base(num_str: str) -> int:
    digits = re.match(r"\d+", num_str)
    return int(digits.group()) if digits else 0


def _title_before(text: str, pos: int) -> tuple[int, str] | None:
    """Extract the title sentence immediately preceding ``pos``, if valid."""
    prefix = text[:pos].rstrip()
    if prefix.endswith("."):
        prefix = prefix[:-1]
    match = _TITLE_BEFORE_RE.search(prefix)
    if match is not None:
        title = match.group("title").strip()
        if _valid_title(title):
            return match.start("title"), title
    # Fallback: last valid uppercase-starting suffix fragment. Handles blocks
    # that begin mid-sentence of the previous unit (e.g. "…ads of income
    # Heads of income 13. Save as...").
    for candidate in re.finditer(r"(?<![A-Za-z0-9])[A-Z][^.;\n]{1,149}$", prefix):
        title = candidate.group(0).strip()
        if _valid_title(title):
            return candidate.start(), title
    return None


def _valid_title(title: str) -> bool:
    if len(title) < 2 or len(title) > 150:
        return False
    if not title[0].isupper():
        return False
    # Statutory titles end with a letter or a closing bracket; trailing
    # currency signs/punctuation betray prose fragments ("...fee of ₹").
    if not (title[-1].isalpha() or title[-1] in ")"):
        return False
    words = re.findall(r"[A-Za-z]+", title)
    if not words:
        return False
    if {word.lower() for word in words} & _BANNED_TITLE_WORDS:
        return False
    # Reject 1-word titles under 6 chars ("Rs.", "See", ...) which are almost
    # always cross-reference/money fragments, not statutory titles.
    return " " in title or len(title) >= 6


# ---------------------------------------------------------------------------
# Sub-unit splitting (sub-sections, provisos, explanations, clauses)
# ---------------------------------------------------------------------------

_SUB_SECTION_MARKER_RE = re.compile(
    r"(?:^|[.;:\u2014\u2026]\s*)(?P<marker>\(\d{1,2}\))(?=\s*(?:[A-Z\"\u2018(]))"
)
_PROVISO_MARKER_RE = re.compile(
    r"(?:^|[.;\u2014]\s*)(?P<marker>Provided(?:\s+(?:also|further))?\s+that)\b",
    re.IGNORECASE,
)
_EXPLANATION_MARKER_RE = re.compile(
    r"(?:^|[.;\u2014]\s*)(?P<marker>Explanations?\s*\d*\s*[\u2014.-])",
    re.IGNORECASE,
)
_CLAUSE_MARKER_RE = re.compile(
    r"(?:^|[.;:,\u2014\u2026]\s*)(?P<marker>\([a-z]+\))(?=\s*[A-Za-z\"\u2018])"
)


_MARKER_PATTERNS: tuple[tuple[re.Pattern[str], SubSectionKind], ...] = (
    (_SUB_SECTION_MARKER_RE, "sub_section"),
    (_PROVISO_MARKER_RE, "proviso"),
    (_EXPLANATION_MARKER_RE, "explanation"),
    (_CLAUSE_MARKER_RE, "clause"),
)


class SubUnit(_Model):
    """One child unit of a section (sub-section/proviso/explanation/clause)."""

    kind: SubSectionKind
    anchor: str
    text: str
    parent_anchor: str | None = None


def split_sub_units(text: str) -> tuple[str, list[SubUnit]]:
    """Split section text into a lead part plus ordered child units.

    Markers must sit at sentence starts (``. (1)``, ``; (a)``, ``Provided
    that``, ``Explanation 1.—``) so cross-references like ``sub-section (2)``
    or ``section 162. (11) In...`` only split where a unit genuinely begins.
    Clauses carry the anchor of their containing unit in ``parent_anchor``.
    """
    markers: list[tuple[int, SubSectionKind, str]] = []
    for pattern, kind in _MARKER_PATTERNS:
        for match in pattern.finditer(text):
            markers.append((match.start("marker"), kind, match.group("marker")))
    markers.sort()
    if not markers:
        return text.strip(), []
    lead = text[: markers[0][0]].strip()
    units: list[SubUnit] = []
    current_container: str | None = None
    proviso_count = 0
    explanation_count = 0
    for index, (start, kind, marker) in enumerate(markers):
        end = markers[index + 1][0] if index + 1 < len(markers) else len(text)
        body = text[start:end].strip()
        if kind == "proviso":
            proviso_count += 1
            anchor = str(proviso_count)
            current_container = f"p{anchor}"
        elif kind == "explanation":
            explanation_count += 1
            anchor = str(explanation_count)
            current_container = f"e{anchor}"
        elif kind == "sub_section":
            anchor = marker.strip("()")
            current_container = f"s{anchor}"
        else:
            anchor = marker.strip("()")
            parent_anchor = current_container
            units.append(
                SubUnit(kind="clause", anchor=anchor, text=body, parent_anchor=parent_anchor)
            )
            continue
        units.append(SubUnit(kind=kind, anchor=anchor, text=body))
    return lead, units


# ---------------------------------------------------------------------------
# Chapters and schedules (line-anchored spans)
# ---------------------------------------------------------------------------


class ChapterSpan(_Model):
    """One ``CHAPTER <roman>`` heading span over the block sequence."""

    roman: str
    title: str = ""
    start_block: int
    start_offset: int
    end_block: int
    end_offset: int
    page_no: int | None = None


class ScheduleSpan(_Model):
    """One ``SCHEDULE <roman>`` heading span over the block sequence."""

    roman: str
    title: str = ""
    start_block: int
    start_offset: int
    end_block: int
    end_offset: int
    page_no: int | None = None


_CHAPTER_HEADING_RE = re.compile(r"(?m)^\s*CHAPTER\s+([IVXLCDM]{1,8})\b(.*)$")
_SCHEDULE_HEADING_RE = re.compile(r"(?m)^\s*SCHEDULE\s+([IVXLCDM]{1,8})\b(.*)$")


def span_text(
    blocks: Sequence[SourceBlock],
    *,
    start_block: int,
    start_offset: int,
    end_block: int,
    end_offset: int,
) -> str:
    """Extract the text covered by positional span anchors."""
    parts: list[str] = []
    for index in range(start_block, end_block + 1):
        block = blocks[index]
        if block.kind != "text" or not block.text:
            continue
        text = block.text
        begin = start_offset if index == start_block else 0
        stop = end_offset if index == end_block else len(text)
        parts.append(text[begin:stop])
    return "\n".join(part for part in parts if part.strip())


def _heading_spans(
    blocks: Sequence[SourceBlock],
    pattern: re.Pattern[str],
    *,
    max_title: int = 200,
) -> list[tuple[int, int, int, int, str, str, int | None]]:
    """Raw heading spans: ``(start_block, start_offset, end_block, end_offset,
    roman, title, page_no)`` for line-anchored ``CHAPTER``/``SCHEDULE`` lines."""
    text_positions = [
        (index, block) for index, block in enumerate(blocks) if block.kind == "text" and block.text
    ]
    starts: list[tuple[int, int, str, str]] = []
    for index, block in text_positions:
        for match in pattern.finditer(block.text or ""):
            roman = match.group(1).upper()
            title = match.group(2).strip().strip(".-").strip()[:max_title]
            starts.append((index, match.start(1), roman, title))
    if not starts:
        return []
    spans: list[tuple[int, int, int, int, str, str, int | None]] = []
    for position, (index, offset, roman, title) in enumerate(starts):
        if position + 1 < len(starts):
            end_index, end_offset = starts[position + 1][0], starts[position + 1][1]
        elif text_positions:
            end_index, last_block = text_positions[-1]
            end_offset = len(last_block.text or "")
        else:
            end_index, end_offset = index, offset
        spans.append((index, offset, end_index, end_offset, roman, title, blocks[index].page_no))
    return spans


def detect_chapters(blocks: Sequence[SourceBlock]) -> list[ChapterSpan]:
    """Detect ``CHAPTER <roman>`` heading spans in reading order."""
    return [
        ChapterSpan(
            roman=roman,
            title=title,
            start_block=start_block,
            start_offset=start_offset,
            end_block=end_block,
            end_offset=end_offset,
            page_no=page_no,
        )
        for start_block, start_offset, end_block, end_offset, roman, title, page_no in _heading_spans(
            blocks, _CHAPTER_HEADING_RE
        )
    ]


def detect_schedules(blocks: Sequence[SourceBlock]) -> list[ScheduleSpan]:
    """Detect ``SCHEDULE <roman>`` heading spans in reading order."""
    return [
        ScheduleSpan(
            roman=roman,
            title=title,
            start_block=start_block,
            start_offset=start_offset,
            end_block=end_block,
            end_offset=end_offset,
            page_no=page_no,
        )
        for start_block, start_offset, end_block, end_offset, roman, title, page_no in _heading_spans(
            blocks, _SCHEDULE_HEADING_RE
        )
    ]
