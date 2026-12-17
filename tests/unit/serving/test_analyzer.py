"""Deterministic citation extraction tests (analyzer)."""

from __future__ import annotations

from virtual_ca.serving.analyzer import extract_citations


def test_extract_sections_rules_forms_schedules() -> None:
    text = (
        "Compare Section 80C, 80D and 194J with Rule 163 and Form 3CD under "
        "Schedule XV of the 1961 Act; also Schedule III."
    )
    extracted = extract_citations(text)
    assert [m.identifier for m in extracted.sections] == ["80C", "80D", "194J"]
    assert [m.identifier for m in extracted.rules] == ["163"]
    assert [m.identifier for m in extracted.forms] == ["3CD"]
    assert [m.identifier for m in extracted.schedules] == ["XV", "III"]
    assert "ITA_1961" in extracted.acts


def test_extract_section_subsection_clause_and_uid_mention() -> None:
    extracted = extract_citations("Under section 15(2) and u/s 10(10D), read with sec. 2A.")
    sections = [(m.identifier, m.sub_reference) for m in extracted.sections]
    assert ("15", "2") in sections
    assert ("10", "10D") in sections
    assert ("2A", None) in sections


def test_extract_years_finance_acts_circulars_notifications() -> None:
    text = (
        "For AY 2026-27 under the new regime, Finance Act, 2026 and Circular No. 5/2025 "
        "with Notification No. 12/2026 apply for TY 2027-28."
    )
    extracted = extract_citations(text)
    assert extracted.assessment_years == ["AY 2026-27"]
    assert extracted.tax_years == ["TY 2027-28"]
    finance = [m.identifier for m in extracted.mentions if m.kind == "finance_act"]
    assert finance == ["2026"]
    circulars = [m.identifier for m in extracted.mentions if m.kind == "circular"]
    assert circulars == ["5/2025"]
    notifications = [m.identifier for m in extracted.mentions if m.kind == "notification"]
    assert notifications == ["12/2026"]


def test_extract_working_memory_and_ordinal_proviso() -> None:
    second = extract_citations("What does the second proviso say?")
    assert second.ordinal_proviso == 2
    assert second.references_working_memory is True
    last = extract_citations("Explain the last proviso")
    assert last.ordinal_proviso == -1
    follow = extract_citations("What about that section?")
    assert follow.ordinal_proviso is None
    assert follow.references_working_memory is True
    plain = extract_citations("What is agricultural income?")
    assert plain.is_empty is True
    assert plain.references_working_memory is False


def test_extract_to_dict_serializable() -> None:
    extracted = extract_citations("Section 15 and Rule 163 for AY 2026-27")
    payload = extracted.to_dict()
    assert payload["sections"] == ["15"]
    assert payload["rules"] == ["163"]
    assert payload["assessment_years"] == ["AY 2026-27"]
