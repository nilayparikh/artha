"""Deterministic UID normalization and statutory reference parsing.

UID scheme (per ARCHITECTURE v3.1): ``{STATUTE}:{TYPE}:{NORMALIZED_ID}`` with
type tokens ``CH, SEC, SUB, PROV, EXPL, RULE, FORM, CIRC, NOTIF, SCH, TABLE,
MEM`` (``STATUTE`` for the statute vertex itself); global concepts are
``CONCEPT:<slug>``. Normalization strips citation prefixes (``Section``,
``Sec.``, ``u/s``, ``Rule``, ``Form No.``), drops dots/spaces/hyphens,
preserves alpha suffixes (``2A``, ``80C``, ``194J``, ``12AB``), and moves
clause-level citations (``10(10D)``) to ``raw_reference`` with the base
section as the target.
"""

from __future__ import annotations

import re

from virtual_ca.models import _Model

UID_TYPE_TOKENS = frozenset(
    {
        "STATUTE",
        "CH",
        "SEC",
        "SUB",
        "PROV",
        "EXPL",
        "RULE",
        "FORM",
        "CIRC",
        "NOTIF",
        "SCH",
        "TABLE",
        "MEM",
    }
)
_CONCEPT_PREFIX = "CONCEPT:"
_CONCEPT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,64}$")

_UID_RE = re.compile(r"^(?P<statute>[A-Z]{2,6}_\d{4}):(?P<kind>[A-Z]+):(?P<norm>[A-Za-z0-9_-]+)$")
_ROMAN_RE = re.compile(r"^[IVXLCDM]{1,8}$")
_CITATION_PREFIX_RE = re.compile(r"^(?:section|sec\.?|u/s|s\.)\s*", re.IGNORECASE)
_REF_TOKEN_RE = re.compile(r"(?P<num>\d{1,3})(?P<suffix>[A-Z]{0,3})(?:\((?P<clause>[^()]*)\))?")
_NON_REF_WORDS = frozenset({"and", "to", "of", "the", "or"})


class OldSectionRef(_Model):
    """One old-statute (1961/1962) section reference parsed from a table cell.

    ``base`` is the normalized base section id (``10`` for ``10(10D)``);
    ``raw`` is the exact substring this ref represents (``10(10D)``, ``9``,
    ``115TD``); ``clause`` carries the clause text when the citation was
    clause-level. Range endpoints are expanded into individual refs by the
    parser (``115TD to 115TF`` yields three refs).
    """

    base: str
    raw: str
    clause: str | None = None


def make_uid(statute: str, kind: str, normalized_id: str) -> str:
    """Build a statutory UID; ``kind`` must be a whitelisted type token."""
    if kind not in UID_TYPE_TOKENS:
        raise ValueError(f"unknown UID type token {kind!r}")
    if not normalized_id or not statute:
        raise ValueError("statute and normalized_id must not be empty")
    return f"{statute}:{kind}:{normalized_id}"


def statute_uid(statute: str) -> str:
    """UID of the statute vertex itself (e.g. ``ITA_2025:STATUTE:ITA_2025``)."""
    return make_uid(statute, "STATUTE", statute)


def concept_uid(slug: str) -> str:
    """Global concept UID (``CONCEPT:<slug>``)."""
    return f"{_CONCEPT_PREFIX}{slug}"


def is_concept_uid(uid: str) -> bool:
    """Return True for a well-formed global concept UID (``CONCEPT:<slug>``)."""
    if not uid.startswith(_CONCEPT_PREFIX):
        return False
    return bool(_CONCEPT_SLUG_RE.fullmatch(uid[len(_CONCEPT_PREFIX) :]))


def parse_uid(uid: str) -> tuple[str, str, str] | None:
    """Split a UID into ``(statute, kind, normalized_id)`` or ``None``."""
    if uid.startswith(_CONCEPT_PREFIX):
        return None
    match = _UID_RE.fullmatch(uid)
    if match is None:
        return None
    statute, kind = match.group("statute"), match.group("kind")
    if kind not in UID_TYPE_TOKENS:
        return None
    return statute, kind, match.group("norm")


def normalize_section_id(raw: str) -> str:
    """Normalize a statutory citation to its bare identifier.

    ``Section 80C`` → ``80C``; ``sec. 2A`` → ``2A``; ``80-IA`` → ``80IA``;
    ``u/s 194J`` → ``194J``. Returns ``""`` when nothing remains.
    """
    stripped = _CITATION_PREFIX_RE.sub("", raw.strip())
    stripped = re.sub(r"[\s.\-]+", "", stripped)
    return stripped.upper()


def section_key(section_id: str) -> tuple[int, str]:
    """Ordering key: ``(numeric_part, alpha_suffix)`` for ``115TD`` → ``(115, 'TD')``."""
    digits = re.match(r"\d+", section_id)
    number = int(digits.group()) if digits else 0
    suffix = section_id[digits.end() :] if digits else section_id
    return number, suffix.upper()


def is_roman(value: str) -> bool:
    """Return True for a canonical uppercase Roman numeral (1-8 chars)."""
    return bool(_ROMAN_RE.fullmatch(value))


def parse_old_section_cell(cell: str) -> list[OldSectionRef]:
    """Split an old-section table cell into normalized references.

    Handles comma/space/``and`` separated refs, clause-level citations
    (``10(10A)`` → base ``10``), and same-base ranges (``115TD to 115TF``).
    Unknown fragments are skipped (never guessed).
    """
    refs: list[OldSectionRef] = []
    for segment in cell.split(","):
        if not segment.strip():
            continue
        range_match = re.fullmatch(r"\s*(\S+)\s+to\s+(\S+)\s*", segment, re.IGNORECASE)
        if range_match:
            start, end = range_match.group(1), range_match.group(2)
            refs.extend(_expand_range(start, end))
            continue
        for token in segment.split():
            token = token.strip(" .")
            if not token or token.lower() in _NON_REF_WORDS:
                continue
            match = _REF_TOKEN_RE.fullmatch(token.upper())
            if match is None:
                continue
            num, suffix = match.group("num"), match.group("suffix") or ""
            base = f"{num}{suffix}"
            clause = match.group("clause") if match.group("clause") else None
            refs.append(OldSectionRef(base=base, raw=token.upper(), clause=clause))
    return refs


def _expand_range(start: str, end: str) -> list[OldSectionRef]:
    """Expand ``115TD to 115TF`` into individual refs (bounded at 30)."""
    start, end = start.upper(), end.upper()
    start_digits = re.match(r"\d+", start)
    end_digits = re.match(r"\d+", end)
    if not start_digits or not end_digits:
        return [OldSectionRef(base=start, raw=f"{start} to {end}")]
    start_num, end_num = int(start_digits.group()), int(end_digits.group())
    if start_num != end_num:
        return [OldSectionRef(base=start, raw=f"{start} to {end}")]
    start_suffix = start[start_digits.end() :]
    end_suffix = end[end_digits.end() :]
    start_value = _suffix_value(start_suffix)
    end_value = _suffix_value(end_suffix)
    if start_value is None or end_value is None or end_value < start_value:
        return [OldSectionRef(base=start, raw=f"{start} to {end}")]
    if end_value - start_value > 30:
        return [OldSectionRef(base=start, raw=f"{start} to {end}")]
    refs: list[OldSectionRef] = []
    for value in range(start_value, end_value + 1):
        suffix = _value_suffix(value)
        base = f"{start_num}{suffix}"
        refs.append(OldSectionRef(base=base, raw=base))
    return refs


def _suffix_value(suffix: str) -> int | None:
    """Map an alpha suffix to a base-26 ordinal (``TD`` → 19*26+3)."""
    if len(suffix) > 3:
        return None
    value = 0
    for char in suffix:
        if not "A" <= char <= "Z":
            return None
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value


def _value_suffix(value: int) -> str:
    """Inverse of :func:`_suffix_value`."""
    chars: list[str] = []
    while value > 0:
        value, remainder = divmod(value - 1, 26)
        chars.append(chr(ord("A") + remainder))
    return "".join(reversed(chars))


def section_uid_target(statute: str, section_id: str) -> str:
    """UID for a section (or section stub) in ``statute``."""
    return make_uid(statute, "SEC", section_id)


def referenced_uid(
    *,
    statute: str,
    kind: str,
    normalized_id: str,
) -> str:
    """UID for a referenced target (used to create stub nodes when absent)."""
    return make_uid(statute, kind, normalized_id)
