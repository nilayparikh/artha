"""Tests for running-header/footer furniture stripping."""

from __future__ import annotations

from virtual_ca.documents.furniture import (
    is_page_number_only,
    strip_furniture,
    strip_markdown_image_refs,
    strip_page_number_edges,
)


def test_strips_reference_bundle_furniture_patterns() -> None:
    text = (
        "Income-tax Act, 2025 [Sec 1-3]\n"
        "Direct Taxes Committee\n"
        "[Sec 4-6]\n"
        "CH. II\n"
        "Deductions to be made in computing total income. 122. (1) The provisions apply."
    )
    cleaned, removed = strip_furniture(text)
    assert "Income-tax Act, 2025 [Sec 1-3]" not in cleaned
    assert "Direct Taxes Committee" not in cleaned
    assert "[Sec 4-6]" not in cleaned
    assert "CH. II" not in cleaned
    assert (
        "Deductions to be made in computing total income. 122. (1) The provisions apply." in cleaned
    )
    assert removed == [
        "running-title",
        "running-committee",
        "running-sec-bracket",
        "running-chapter",
    ]


def test_furniture_only_text_yields_empty() -> None:
    cleaned, _ = strip_furniture("Direct Taxes Committee\n[Sec 1-3]")
    assert cleaned == ""


def test_keeps_legit_title_without_bracket() -> None:
    text = "This Act may be called the Income-tax Act, 2025."
    cleaned, removed = strip_furniture(text)
    assert cleaned == text
    assert removed == []


def test_page_number_edges_and_only() -> None:
    assert strip_page_number_edges("123\nSection text\n45") == "Section text"
    assert strip_page_number_edges("42\n(1) proviso") == "(1) proviso"
    assert is_page_number_only(" 536 ") is True
    assert is_page_number_only("Section 536") is False


def test_markdown_image_refs_stripped() -> None:
    text = "Body text\n![Image](artifacts/page-1.png)\nmore text"
    assert strip_markdown_image_refs(text) == "Body text\n\nmore text"
