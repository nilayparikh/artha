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
sub-splitting arrives in Phase 3.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import Field

from virtual_ca.models import SourceBlock, _Model

_TITLE_BEFORE_NUM_RE = re.compile(
    r"(?<![\w.])(?P<num>\d{1,3}[A-Z]{0,2})\.[ \t]*(?=\([ \t]*1[ \t]*\)[ \t]*[A-Z]|[ \t]*[A-Z])"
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
    if match is None:
        return None
    title = match.group("title").strip()
    if not _valid_title(title):
        return None
    return match.start("title"), title


def _valid_title(title: str) -> bool:
    if len(title) < 2 or len(title) > 150:
        return False
    if not title[0].isupper():
        return False
    words = re.findall(r"[A-Za-z]+", title)
    if not words:
        return False
    if {word.lower() for word in words} & _BANNED_TITLE_WORDS:
        return False
    # Reject 1-word titles under 6 chars ("Rs.", "See", ...) which are almost
    # always cross-reference/money fragments, not statutory titles.
    return " " in title or len(title) >= 6
