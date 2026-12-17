"""Unit tests for enrichment/committer pure helpers."""

from __future__ import annotations

import pytest

from virtual_ca.config import Settings
from virtual_ca.learning.committer import embedding_text, l2_normalize
from virtual_ca.learning.enrichment import (
    EnrichmentBudget,
    applicability_facets,
    effective_budget_limit,
    estimate_cost_usd,
    merge_section_responses,
    render_fact_markdown,
    select_uncertain_tables,
    should_skip_section_auto,
    split_oversized_text,
    table_uid_key,
)
from virtual_ca.learning.proposals import SectionEnrichmentResponse, TableFactProposal
from virtual_ca.models import (
    Applicability,
    Chunk,
    ChunkMetadata,
    TableManifest,
    TokenUsage,
)


def test_select_uncertain_tables() -> None:
    manifests = [
        TableManifest(table_id="none", classification=None),
        TableManifest(table_id="low", classification="rate_or_slab_table", confidence=0.6),
        TableManifest(table_id="bold", classification="comparative_mapping_table", confidence=0.85),
        TableManifest(
            table_id="degraded",
            classification="degraded_unreadable",
            confidence=0.9,
            quality="degraded",
        ),
        TableManifest(table_id="no-conf", classification="other", confidence=None),
        TableManifest(table_id="high", classification="other", confidence=0.8),
    ]
    selected = select_uncertain_tables(manifests)
    assert [manifest.table_id for manifest in selected] == ["none", "low", "no-conf"]


def test_should_skip_section_auto() -> None:
    assert should_skip_section_auto("short text", "Deductions.") is True
    long_text = "x " * 100
    assert should_skip_section_auto(long_text, "Short title, extent and commencement.") is True
    assert should_skip_section_auto(long_text, "Repeal and savings.") is True
    assert should_skip_section_auto(long_text, "Deductions.") is False
    assert should_skip_section_auto(long_text, None) is False


def test_split_oversized_text_small_and_subunits() -> None:
    assert split_oversized_text("  small text  ", 100) == ["small text"]

    text = "A" * 40 + ". (1) " + "B" * 40 + ". (2) " + "C" * 40 + "."
    parts = split_oversized_text(text, max_chars=70)
    assert len(parts) == 3
    assert all(len(part) <= 70 for part in parts)
    joined = "\n".join(parts)
    for marker in ("(1)", "(2)"):
        assert marker in joined
    assert "B" * 40 in joined
    assert "C" * 40 in joined


def test_split_oversized_text_hard_split_fallback() -> None:
    text = "Sentence one. " * 20
    parts = split_oversized_text(text, max_chars=80)
    assert len(parts) >= 3
    assert all(0 < len(part) <= 80 for part in parts)
    assert " ".join(parts).count("Sentence") == 20


def _section_response(
    *,
    header: str,
    categories: list[str],
    regime: str,
    summary: str,
    quote: str,
    confidence: float,
    concepts: list[dict[str, object]],
    links: list[dict[str, object]],
    mapping_explanation: str | None = None,
) -> SectionEnrichmentResponse:
    return SectionEnrichmentResponse.model_validate(
        {
            "context_header": header,
            "applicability": {
                "statute_year": None,
                "assessment_year": None,
                "tax_year": None,
                "taxpayer_categories": categories,
                "regime": regime,
                "conditions": [],
            },
            "concepts": concepts,
            "implicit_links": links,
            "summary": summary,
            "mapping_explanation": mapping_explanation,
            "evidence_quotes": [quote],
            "confidence": confidence,
        }
    )


def test_merge_section_responses() -> None:
    link = {
        "target_uid": "ITA_2025:SEC:80C",
        "reference_text": "related",
        "evidence_quote": "verbatim quote one",
        "confidence": 0.8,
    }
    first = _section_response(
        header="First header.",
        categories=["Individual"],
        regime="old",
        summary="Part one summary.",
        quote="verbatim quote one",
        confidence=0.9,
        concepts=[
            {"name": "Deductions", "aliases": ["deduction"]},
            {"name": "Savings", "aliases": []},
        ],
        links=[link],
        mapping_explanation="Maps to section 80C.",
    )
    second = _section_response(
        header="Second header.",
        categories=["HUF", "Individual"],
        regime="new",
        summary="Part one summary.",
        quote="verbatim quote two",
        confidence=0.7,
        concepts=[{"name": "deductions", "aliases": ["relief"]}],
        links=[link],
        mapping_explanation="Maps to section 80C.",
    )
    merged = merge_section_responses([first, second])
    assert merged.context_header == "First header."
    assert merged.summary == "Part one summary."
    assert merged.applicability.taxpayer_categories == ["Individual", "HUF"]
    assert merged.applicability.regime == "both"
    assert merged.confidence == 0.7
    assert merged.evidence_quotes == ["verbatim quote one", "verbatim quote two"]
    assert merged.mapping_explanation == "Maps to section 80C."
    names = [concept.name for concept in merged.concepts]
    assert len(names) == 2
    deduction = next(c for c in merged.concepts if c.name == "Deductions")
    assert deduction.aliases == ["deduction", "relief"]
    assert len(merged.implicit_links) == 1


def test_merge_applicability_regime_aggregation() -> None:
    def resp(regime: str, summary: str) -> SectionEnrichmentResponse:
        return SectionEnrichmentResponse.model_validate(
            {
                "context_header": "Header.",
                "applicability": {
                    "statute_year": None,
                    "assessment_year": None,
                    "tax_year": None,
                    "taxpayer_categories": [],
                    "regime": regime,
                    "conditions": [],
                },
                "concepts": [],
                "implicit_links": [],
                "summary": summary,
                "mapping_explanation": None,
                "evidence_quotes": ["verbatim quote"],
                "confidence": 0.8,
            }
        )

    both = merge_section_responses([resp("old", "a"), resp("new", "b")])
    assert both.applicability.regime == "both"
    assert both.summary == "a b"
    same = merge_section_responses([resp("unspecified", "a"), resp("new", "b")])
    assert same.applicability.regime == "new"
    unchanged = merge_section_responses([resp("unspecified", "a"), resp("unspecified", "b")])
    assert unchanged.applicability.regime == "unspecified"


def test_table_uid_key_and_fact_markdown() -> None:
    assert table_uid_key("#/tables/42") == "TBL-0042"
    assert table_uid_key("#/tables/7") == "TBL-0007"
    assert table_uid_key("#/tables/abc").startswith("TBL-")

    fact = TableFactProposal.model_validate(
        {
            "title": "5% slab",
            "head": "Salaries",
            "applicable_to": "Individual",
            "rate": "5%",
            "threshold": "2,50,000",
            "due_date": "31 July",
            "conditions": ["Resident", "Return filed"],
            "statement": "Income is taxed at 5%.",
            "evidence_quote": "some evidence quote",
            "confidence": 0.9,
            "applicability": {},
            "links": [],
        }
    )
    markdown = render_fact_markdown(fact)
    assert markdown.startswith("Income is taxed at 5%.")
    assert "- Head: Salaries" in markdown
    assert "- Applicable to: Individual" in markdown
    assert "- Rate: 5%" in markdown
    assert "- Threshold: 2,50,000" in markdown
    assert "- Due date: 31 July" in markdown
    assert "- Conditions: Resident; Return filed" in markdown

    bare = TableFactProposal.model_validate(
        {
            "title": "Only statement",
            "statement": "Just a statement.",
            "evidence_quote": "some evidence quote",
            "confidence": 0.8,
        }
    )
    assert render_fact_markdown(bare) == "Just a statement."


def test_applicability_facets() -> None:
    assert applicability_facets(Applicability()) == []
    applicability = Applicability(
        statute_year="2025",
        assessment_year="AY 2026-27",
        tax_year="TY 2026-27",
        taxpayer_categories=["Individual", "AOP/BOI"],
        regime="both",
        conditions=["some condition"],
    )
    facets = applicability_facets(applicability)
    slugs = [slug for slug, _, _ in facets]
    assert slugs == [
        "taxpayer-individual",
        "taxpayer-aop-boi",
        "regime-both",
        "assessment-year-ay-2026-27",
        "tax-year-ty-2026-27",
        "statute-year-2025",
    ]
    props = {slug: props for slug, _, props in facets}
    assert props["taxpayer-aop-boi"] == {"taxpayer_category": "AOP/BOI"}
    assert props["regime-both"] == {"regime": "both"}
    assert props["assessment-year-ay-2026-27"] == {"assessment_year": "AY 2026-27"}


def test_budget_limit_and_cost_estimate() -> None:
    settings = Settings(_env_file=None)
    assert effective_budget_limit(settings, sections=2, tables=0) == 1500
    assert effective_budget_limit(settings, sections=2000, tables=300) == 2350
    high_cap = Settings(_env_file=None, llm_max_calls_per_doc=5000)
    assert effective_budget_limit(high_cap, sections=10, tables=2) == 5000

    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert estimate_cost_usd(usage) == pytest.approx(0.65)
    cached = TokenUsage(prompt_tokens=1_000_000, cached_tokens=500_000)
    assert estimate_cost_usd(cached) == pytest.approx(0.09)


def test_enrichment_budget() -> None:
    budget = EnrichmentBudget(limit=2)
    assert budget.remaining == 2
    assert budget.exhausted is False
    budget.used = 1
    assert budget.remaining == 1
    budget.used = 2
    assert budget.remaining == 0
    assert budget.exhausted is True
    budget.raise_limit(1)
    assert budget.limit == 2
    budget.raise_limit(5)
    assert budget.limit == 5
    assert budget.remaining == 3
    budget.set_limit(2)
    assert budget.limit == 2
    assert budget.exhausted is True


def test_embedding_text_and_l2_normalize() -> None:
    chunk = Chunk(
        uid="ITA_2025:SEC:15",
        doc_id="d1",
        statute_code="ITA_2025",
        entity_type="section",
        title="Salaries",
        markdown_content="Body text.",
        metadata=ChunkMetadata(context_header="Section 15 defines salaries."),
    )
    assert embedding_text(chunk) == "Section 15 defines salaries.\nSalaries\nITA_2025\nBody text."
    no_header = chunk.model_copy(update={"metadata": ChunkMetadata(context_header="")})
    assert embedding_text(no_header) == "Salaries\nITA_2025\nBody text."

    normalized = l2_normalize([3.0, 4.0])
    assert normalized == pytest.approx([0.6, 0.8])
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]
