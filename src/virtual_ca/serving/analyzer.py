"""Deterministic citation extraction from user questions (no LLM).

Extracts statutory references (sections with optional sub-section/clause
annotations, rules, forms, schedules, years/AY/TY, Finance Acts, circulars and
notifications, Act mentions) plus working-memory references such as
"the second proviso" or "that section". Used for baseline retrieval seeding
and deterministic verification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

MentionKind = Literal[
    "section",
    "rule",
    "form",
    "schedule",
    "circular",
    "notification",
    "finance_act",
]

_SECTION_PREFIX_RE = re.compile(
    r"\b(?:sections?|secs?\.?|u/s|under\s+section)\s*",
    re.IGNORECASE,
)
_SECTION_REF_RE = re.compile(
    r"(?P<num>\d{1,3}[A-Z]{0,3})(?:\((?P<clause>[0-9A-Za-z]+)\))?",
    re.IGNORECASE,
)
_SECTION_LIST_SEPARATOR_RE = re.compile(r"\s*(?:,|and|&|or)\s+", re.IGNORECASE)

_RULE_PREFIX_RE = re.compile(r"\brules?\s*(?:no\.?\s*)?", re.IGNORECASE)
_RULE_REF_RE = re.compile(r"(?P<num>\d{1,3}[A-Z]{0,3})\b", re.IGNORECASE)

_FORM_PREFIX_RE = re.compile(r"\bforms?\s*(?:no\.?\s*)?", re.IGNORECASE)
_FORM_REF_RE = re.compile(r"(?P<num>\d{1,3}[A-Z]{0,3}(?:[-/][A-Z0-9]+)*)\b", re.IGNORECASE)

_SCHEDULE_RE = re.compile(
    r"\bschedule\s+(?P<roman>[IVXLCDM]{1,8}|\d{1,2}[A-Z]?)\b",
    re.IGNORECASE,
)

_AY_RE = re.compile(
    r"\b(?P<kind>AY|TY|FY|assessment\s+year|tax\s+year|financial\s+year)\s*[:.]?\s*"
    r"(?P<start>\d{4})\s*[-\u2013/]\s*(?P<end>\d{2,4})\b",
    re.IGNORECASE,
)
_BARE_YEAR_RANGE_RE = re.compile(
    r"\b(?P<start>(?:19|20)\d{2})\s*[-\u2013/]\s*(?P<end>\d{2})(?!\d)\b"
)

_FINANCE_ACT_RE = re.compile(r"\bfinance\s+act,?\s*(?P<year>(?:19|20)\d{2})\b", re.IGNORECASE)
_CIRCULAR_RE = re.compile(
    r"\bcircular\s+(?:no\.?\s*)?(?P<num>\d+(?:\s*/\s*\d{2,4})?)\b",
    re.IGNORECASE,
)
_NOTIFICATION_RE = re.compile(
    r"\bnotification\s+(?:no\.?\s*)?(?P<num>\d+(?:\s*/\s*\d{2,4})?)\b",
    re.IGNORECASE,
)

_ACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:income[\s-]tax\s+act,?\s*2025|2025\s+act|new\s+act|ita[\s_]?2025)\b",
            re.IGNORECASE,
        ),
        "ITA_2025",
    ),
    (
        re.compile(
            r"\b(?:income[\s-]tax\s+act,?\s*1961|1961\s+act|old\s+act|prior\s+act|ita[\s_]?1961)\b",
            re.IGNORECASE,
        ),
        "ITA_1961",
    ),
    (
        re.compile(
            r"\b(?:income[\s-]tax\s+rules,?\s*2026|2026\s+rules|itr[\s_]?2026)\b",
            re.IGNORECASE,
        ),
        "ITR_2026",
    ),
    (
        re.compile(
            r"\b(?:income[\s-]tax\s+rules,?\s*1962|1962\s+rules|itr[\s_]?1962)\b",
            re.IGNORECASE,
        ),
        "ITR_1962",
    ),
)

_ORDINAL_PROVISO_RE = re.compile(
    r"\b(?P<ordinal>first|second|third|fourth|fifth|sixth|last)\s+proviso\b",
    re.IGNORECASE,
)
_ORDINAL_MAP = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "last": -1,
}
_WORKING_MEMORY_RE = re.compile(
    r"\b(?:that\s+section|same\s+section|this\s+section|the\s+section|"
    r"that\s+proviso|the\s+proviso|that\s+rule|the\s+same\s+rule|"
    r"its\s+proviso|the\s+explanation|that\s+explanation|above\s+section|"
    r"what\s+about\s+the\s+second\s+proviso|the\s+earlier\s+section)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StatutoryMention:
    """One normalized statutory mention extracted from text."""

    kind: MentionKind
    identifier: str
    raw: str
    sub_reference: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "identifier": self.identifier,
            "raw": self.raw,
            "sub_reference": self.sub_reference,
        }


@dataclass
class CitationExtraction:
    """All deterministic statutory references extracted from one question."""

    text: str
    mentions: list[StatutoryMention] = field(default_factory=list)
    acts: list[str] = field(default_factory=list)
    assessment_years: list[str] = field(default_factory=list)
    tax_years: list[str] = field(default_factory=list)
    financial_years: list[str] = field(default_factory=list)
    ordinal_proviso: int | None = None
    ordinal_proviso_raw: str | None = None
    references_working_memory: bool = False

    def of_kind(self, kind: MentionKind) -> list[StatutoryMention]:
        return [mention for mention in self.mentions if mention.kind == kind]

    @property
    def sections(self) -> list[StatutoryMention]:
        return self.of_kind("section")

    @property
    def rules(self) -> list[StatutoryMention]:
        return self.of_kind("rule")

    @property
    def forms(self) -> list[StatutoryMention]:
        return self.of_kind("form")

    @property
    def schedules(self) -> list[StatutoryMention]:
        return self.of_kind("schedule")

    @property
    def is_empty(self) -> bool:
        return not (
            self.mentions
            or self.acts
            or self.assessment_years
            or self.tax_years
            or self.financial_years
            or self.ordinal_proviso is not None
            or self.references_working_memory
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mentions": [mention.to_dict() for mention in self.mentions],
            "sections": [m.identifier for m in self.sections],
            "rules": [m.identifier for m in self.rules],
            "forms": [m.identifier for m in self.forms],
            "schedules": [m.identifier for m in self.schedules],
            "acts": list(self.acts),
            "assessment_years": list(self.assessment_years),
            "tax_years": list(self.tax_years),
            "financial_years": list(self.financial_years),
            "ordinal_proviso": self.ordinal_proviso,
            "references_working_memory": self.references_working_memory,
        }


def _normalize_identifier(raw: str) -> str:
    return re.sub(r"[\s.\-]+", "", raw.strip()).upper()


def _normalize_act_year(kind_raw: str, start: str, end: str) -> tuple[str, str]:
    kind = kind_raw.strip().lower()
    suffix2 = end[-2:]
    range_text = f"{start}-{end}" if len(end) == 2 else f"{start}-{suffix2}"
    if kind.startswith("ay") or "assessment" in kind:
        return "assessment", f"AY {range_text}"
    if kind.startswith("ty") or "tax" in kind:
        return "tax", f"TY {range_text}"
    return "financial", f"FY {range_text}"


def _extract_sections(text: str, mentions: list[StatutoryMention]) -> None:
    for prefix in _SECTION_PREFIX_RE.finditer(text):
        position = prefix.end()
        first = _SECTION_REF_RE.match(text, position)
        if first is None:
            continue
        current = first
        while current is not None:
            number = _normalize_identifier(current.group("num"))
            if not number:
                break
            clause = current.group("clause")
            mentions.append(
                StatutoryMention(
                    kind="section",
                    identifier=number,
                    raw=current.group(0),
                    sub_reference=clause.upper() if clause else None,
                )
            )
            separator = _SECTION_LIST_SEPARATOR_RE.match(text, current.end())
            if separator is None:
                break
            next_ref = _SECTION_REF_RE.match(text, separator.end())
            if next_ref is None:
                break
            current = next_ref


def _extract_prefixed_series(
    text: str,
    *,
    prefix_re: re.Pattern[str],
    ref_re: re.Pattern[str],
    kind: MentionKind,
    mentions: list[StatutoryMention],
) -> None:
    for prefix in prefix_re.finditer(text):
        current = ref_re.match(text, prefix.end())
        if current is None:
            continue
        while current is not None:
            identifier = _normalize_identifier(current.group("num"))
            if not identifier:
                break
            mentions.append(
                StatutoryMention(kind=kind, identifier=identifier, raw=current.group(0))
            )
            separator = _SECTION_LIST_SEPARATOR_RE.match(text, current.end())
            if separator is None:
                break
            current = ref_re.match(text, separator.end())


def extract_citations(text: str) -> CitationExtraction:
    """Extract statutory references and working-memory cues from ``text``."""
    result = CitationExtraction(text=text)
    if not text.strip():
        return result

    _extract_sections(text, result.mentions)
    _extract_prefixed_series(
        text,
        prefix_re=_RULE_PREFIX_RE,
        ref_re=_RULE_REF_RE,
        kind="rule",
        mentions=result.mentions,
    )
    _extract_prefixed_series(
        text,
        prefix_re=_FORM_PREFIX_RE,
        ref_re=_FORM_REF_RE,
        kind="form",
        mentions=result.mentions,
    )
    for match in _SCHEDULE_RE.finditer(text):
        result.mentions.append(
            StatutoryMention(
                kind="schedule",
                identifier=match.group("roman").upper(),
                raw=match.group(0),
            )
        )
    for match in _FINANCE_ACT_RE.finditer(text):
        result.mentions.append(
            StatutoryMention(kind="finance_act", identifier=match.group("year"), raw=match.group(0))
        )
    for match in _CIRCULAR_RE.finditer(text):
        result.mentions.append(
            StatutoryMention(
                kind="circular",
                identifier=re.sub(r"\s+", "", match.group("num")),
                raw=match.group(0),
            )
        )
    for match in _NOTIFICATION_RE.finditer(text):
        result.mentions.append(
            StatutoryMention(
                kind="notification",
                identifier=re.sub(r"\s+", "", match.group("num")),
                raw=match.group(0),
            )
        )

    # Deduplicate mentions while preserving order.
    seen: set[tuple[str, str, str | None]] = set()
    unique_mentions: list[StatutoryMention] = []
    for mention in result.mentions:
        identity = (mention.kind, mention.identifier, mention.sub_reference)
        if identity not in seen:
            seen.add(identity)
            unique_mentions.append(mention)
    result.mentions = unique_mentions

    matched_years: set[str] = set()
    for match in _AY_RE.finditer(text):
        label, formatted = _normalize_act_year(
            match.group("kind"), match.group("start"), match.group("end")
        )
        matched_years.add(f"{match.group('start')}-{match.group('end')}")
        if label == "assessment":
            if formatted not in result.assessment_years:
                result.assessment_years.append(formatted)
        elif label == "tax":
            if formatted not in result.tax_years:
                result.tax_years.append(formatted)
        else:
            if formatted not in result.financial_years:
                result.financial_years.append(formatted)
    for match in _BARE_YEAR_RANGE_RE.finditer(text):
        span = f"{match.group('start')}-{match.group('end')}"
        if span in matched_years:
            continue
        formatted = f"AY {match.group('start')}-{match.group('end')}"
        if formatted not in result.assessment_years:
            result.assessment_years.append(formatted)

    for pattern, code in _ACT_PATTERNS:
        if pattern.search(text) and code not in result.acts:
            result.acts.append(code)

    ordinal = _ORDINAL_PROVISO_RE.search(text)
    if ordinal is not None:
        result.ordinal_proviso = _ORDINAL_MAP[ordinal.group("ordinal").lower()]
        result.ordinal_proviso_raw = ordinal.group(0)
        result.references_working_memory = True
    if _WORKING_MEMORY_RE.search(text):
        result.references_working_memory = True
    return result


def canonical_section_key(identifier: str) -> str:
    """Canonical section identifier key used across analyzer/verifier."""
    return _normalize_identifier(identifier)
