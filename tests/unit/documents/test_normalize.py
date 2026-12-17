"""Tests for UID normalization and old-section reference parsing."""

from __future__ import annotations

import pytest

from virtual_ca.documents.normalize import (
    concept_uid,
    is_concept_uid,
    is_roman,
    make_uid,
    normalize_section_id,
    parse_old_section_cell,
    parse_uid,
    section_key,
    statute_uid,
)


def test_make_and_parse_uid() -> None:
    assert make_uid("ITA_2025", "SEC", "80C") == "ITA_2025:SEC:80C"
    assert make_uid("ITA_2025", "SUB", "2-1") == "ITA_2025:SUB:2-1"
    assert make_uid("ITA_2025", "PROV", "123-2") == "ITA_2025:PROV:123-2"
    assert parse_uid("ITA_2025:SEC:80C") == ("ITA_2025", "SEC", "80C")
    assert parse_uid("CONCEPT:slab-rates") is None
    assert parse_uid("garbage") is None
    assert parse_uid("ITA_2025:BOGUS:1") is None
    with pytest.raises(ValueError, match="unknown UID type"):
        make_uid("ITA_2025", "NOPE", "1")
    assert statute_uid("ITA_2025") == "ITA_2025:STATUTE:ITA_2025"
    assert concept_uid("slab") == "CONCEPT:slab"
    assert is_concept_uid("CONCEPT:slab") is True
    assert is_concept_uid("CONCEPT:exempt-income") is True
    assert is_concept_uid("CONCEPT:Bad") is False
    assert is_concept_uid("CONCEPT:x") is False
    assert is_concept_uid("ITA_2025:SEC:1") is False


def test_normalize_section_id_variants() -> None:
    assert normalize_section_id("Section 80C") == "80C"
    assert normalize_section_id("sec. 2A") == "2A"
    assert normalize_section_id("u/s 194J") == "194J"
    assert normalize_section_id("80-IA") == "80IA"
    assert normalize_section_id("  s. 12AB ") == "12AB"
    assert normalize_section_id("--") == ""


def test_section_key_ordering() -> None:
    ids = ["9A", "2", "115TD", "10", "80C"]
    assert sorted(ids, key=section_key) == ["2", "9A", "10", "80C", "115TD"]
    assert section_key("115TD") == (115, "TD")


def test_parse_old_section_cell_variants() -> None:
    refs = parse_old_section_cell("9 9A")
    assert [(r.base, r.raw) for r in refs] == [("9", "9"), ("9A", "9A")]

    refs = parse_old_section_cell("10(10A)")
    assert [(r.base, r.raw, r.clause) for r in refs] == [("10", "10(10A)", "10A")]

    refs = parse_old_section_cell("2(15), 11, 12, 13, 115BBC, 115TD to 115TF")
    bases = [r.base for r in refs]
    assert bases == ["2", "11", "12", "13", "115BBC"] + [f"115T{ch}" for ch in "DEF"]
    assert refs[0].clause == "15"

    refs = parse_old_section_cell("166 167")
    assert [r.base for r in refs] == ["166", "167"]

    refs = parse_old_section_cell("11, 12 12A and 139")
    assert [r.base for r in refs] == ["11", "12", "12A", "139"]

    assert parse_old_section_cell("") == []
    assert parse_old_section_cell("Parts A, B and C of the Fourth Schedule") == []


def test_parse_old_section_cell_bounded_range_kept_raw() -> None:
    refs = parse_old_section_cell("1 to 999")
    assert len(refs) == 1
    assert refs[0].raw == "1 to 999"


def test_is_roman() -> None:
    assert is_roman("III")
    assert is_roman("XV")
    assert not is_roman("3")
    assert not is_roman("IIIIIIIIII")
