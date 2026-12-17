"""Pure tests for LLM proposal schemas and validation gates."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from virtual_ca.documents.normalize import is_concept_uid, make_uid
from virtual_ca.learning.proposals import (
    ApplicabilityProposal,
    ColumnRoles,
    ConceptProposal,
    ImplicitLinkProposal,
    SectionEnrichmentResponse,
    TableClassificationProposal,
    TableFactProposal,
    TableLinkProposal,
    applicability_from_proposal,
    concept_slug,
    slugify,
)
from virtual_ca.learning.validator import (
    MIN_EVIDENCE_CHARS,
    ProposalValidator,
    normalize_reference_identifier,
    validate_deterministic_commit,
)
from virtual_ca.models import Chunk, ChunkMetadata, GraphNode

SECTION_TEXT = (
    "Deductions. 15. (1) An assessee shall be allowed a deduction under the new regime. "
    "(2) The deduction shall be claimed in the prescribed form. Provided that nothing in this "
    "section shall apply unless the return is furnished within the prescribed time."
)
TABLE_GRID = [
    ["Form No.", "Particulars", "Rule", "Rate"],
    ["3CD", "Audit report under section 44AB", "10", "5%"],
    ["Slab up to 2,50,000", "Nil", "0", "0%"],
]


def table_source() -> str:
    space = "\n".join(" ".join(row) for row in TABLE_GRID)
    piped = "\n".join(" | ".join(row) for row in TABLE_GRID)
    return f"{space}\n{piped}"


def valid_section_response(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "context_header": "Section 15 allows deductions. It applies under the new regime.",
        "applicability": {
            "statute_year": None,
            "assessment_year": None,
            "tax_year": None,
            "taxpayer_categories": [],
            "regime": "unspecified",
            "conditions": [],
        },
        "concepts": [{"name": "Deductions", "aliases": []}],
        "implicit_links": [],
        "summary": "Section 15 allows a deduction under the new regime.",
        "mapping_explanation": None,
        "evidence_quotes": ["An assessee shall be allowed a deduction under the new regime"],
        "confidence": 0.9,
    }
    data.update(overrides)
    return data


def valid_fact(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "title": "5% rate",
        "head": "Salaries",
        "applicable_to": "Individual",
        "rate": "5%",
        "threshold": "2,50,000",
        "due_date": None,
        "conditions": [],
        "statement": "The rate for the slab up to 2,50,000 is 5%.",
        "evidence_quote": "3CD | Audit report under section 44AB | 10 | 5%",
        "confidence": 0.9,
        "applicability": {
            "statute_year": 2025,
            "assessment_year": None,
            "tax_year": None,
            "taxpayer_categories": [],
            "regime": "unspecified",
            "conditions": [],
        },
        "links": [],
    }
    data.update(overrides)
    return data


class TestSchemas:
    def test_strict_schema_rejects_invalid_values(self) -> None:
        with pytest.raises(ValidationError):
            TableClassificationProposal.model_validate(
                {
                    "table_id": "t1",
                    "classification": "bogus",
                    "confidence": 0.9,
                }
            )
        with pytest.raises(ValidationError):
            TableClassificationProposal.model_validate(
                {
                    "table_id": "t1",
                    "classification": "other",
                    "confidence": 1.5,
                }
            )
        with pytest.raises(ValidationError):
            TableClassificationProposal.model_validate(
                {
                    "table_id": "t1",
                    "classification": "other",
                    "confidence": 0.5,
                    "unknown": "field",
                }
            )
        with pytest.raises(ValidationError):
            ColumnRoles(new_col=-1)

    def test_section_schema_rejects_extra_and_bad_category(self) -> None:
        with pytest.raises(ValidationError):
            SectionEnrichmentResponse.model_validate(valid_section_response(extra=1))
        bad_applicability = {
            "statute_year": None,
            "assessment_year": None,
            "tax_year": None,
            "taxpayer_categories": ["Aliens"],
            "regime": "unspecified",
            "conditions": [],
        }
        with pytest.raises(ValidationError):
            SectionEnrichmentResponse.model_validate(
                valid_section_response(applicability=bad_applicability)
            )

    def test_applicability_conversion_and_year_coercion(self) -> None:
        proposal = ApplicabilityProposal.model_validate(
            {
                "statute_year": "2025",
                "assessment_year": " AY 2026-27 ",
                "tax_year": None,
                "taxpayer_categories": ["Individual", "Individual", "HUF"],
                "regime": "new",
                "conditions": ["  resident  ", ""],
            }
        )
        assert proposal.statute_year == 2025
        converted = applicability_from_proposal(proposal)
        assert converted.statute_year == "2025"
        assert converted.assessment_year == "AY 2026-27"
        assert converted.taxpayer_categories == ["Individual", "HUF"]
        assert converted.conditions == ["resident"]
        assert converted.flags["applies_individual"] is True
        assert converted.flags["applies_new_regime"] is True

    def test_concept_slug_normalization(self) -> None:
        assert slugify("Tax deducted at source (TDS)") == "tax-deducted-at-source-tds"
        assert concept_slug("Agricultural income") == "agricultural-income"
        assert concept_slug("!!") is None
        assert concept_slug("x") is None
        assert len(slugify("a " * 100)) <= 64


class TestTableClassificationGate:
    validator = ProposalValidator()

    def test_valid_mapping_roles(self) -> None:
        proposal = TableClassificationProposal(
            table_id="t1",
            classification="comparative_mapping_table",
            confidence=0.9,
            column_roles=ColumnRoles(new_col=0, old_col=3, title_col=1, page_col=2),
            direction="new_to_old",
        )
        decision = self.validator.validate_table_classification(proposal, table_width=4)
        assert decision.ok
        assert proposal.column_roles.assigned() == {
            "new_col": 0,
            "old_col": 3,
            "title_col": 1,
            "page_col": 2,
        }

    def test_rejects_duplicate_out_of_range_and_missing_mapping_roles(self) -> None:
        duplicate = TableClassificationProposal(
            table_id="t1",
            classification="other",
            confidence=0.9,
            column_roles=ColumnRoles(new_col=1, title_col=1),
        )
        decision = self.validator.validate_table_classification(duplicate, table_width=4)
        assert not decision.ok
        assert "distinct" in (decision.reason or "")

        out_of_range = TableClassificationProposal(
            table_id="t1",
            classification="other",
            confidence=0.9,
            column_roles=ColumnRoles(new_col=5),
        )
        decision = self.validator.validate_table_classification(out_of_range, table_width=4)
        assert not decision.ok
        assert "out of range" in (decision.reason or "")

        missing_old = TableClassificationProposal(
            table_id="t1",
            classification="comparative_mapping_table",
            confidence=0.9,
            column_roles=ColumnRoles(new_col=0),
        )
        decision = self.validator.validate_table_classification(missing_old, table_width=4)
        assert not decision.ok
        assert "new_col and old_col" in (decision.reason or "")

        empty_table = TableClassificationProposal(
            table_id="t1",
            classification="other",
            confidence=0.9,
            column_roles=ColumnRoles(new_col=0),
        )
        decision = self.validator.validate_table_classification(empty_table, table_width=0)
        assert not decision.ok

    def test_rejects_illegal_direction_even_if_schema_bypassed(self) -> None:
        proposal = TableClassificationProposal.model_construct(
            table_id="t1",
            classification="other",
            confidence=0.9,
            column_roles=ColumnRoles(),
            direction="sideways",
            statute_hint=None,
            applicability_hint=None,
            notes=None,
        )
        decision = self.validator.validate_table_classification(proposal, table_width=4)
        assert not decision.ok
        assert "direction" in (decision.reason or "")


class TestTableFactGate:
    validator = ProposalValidator()
    source = table_source()

    def test_valid_fact_passes(self) -> None:
        fact = TableFactProposal.model_validate(valid_fact())
        decision = self.validator.validate_table_fact(
            fact, table_text=self.source, numeric_text=self.source
        )
        assert decision.ok

    def test_numeric_value_not_in_cells_rejected(self) -> None:
        fact = TableFactProposal.model_validate(
            valid_fact(rate="12%", statement="The rate is 12%.")
        )
        decision = self.validator.validate_table_fact(
            fact, table_text=self.source, numeric_text=self.source
        )
        assert not decision.ok
        assert "12" in (decision.reason or "")

    def test_evidence_quote_must_exist_and_meet_min_length(self) -> None:
        fact = TableFactProposal.model_validate(valid_fact(evidence_quote="fabricated quote here"))
        decision = self.validator.validate_table_fact(
            fact, table_text=self.source, numeric_text=self.source
        )
        assert not decision.ok
        assert "evidence quote" in (decision.reason or "")

        short = TableFactProposal.model_validate(valid_fact(evidence_quote="5%"))
        assert self.validator.quote_ok(short.evidence_quote, self.source) is False
        assert self.validator.quote_ok("x" * (MIN_EVIDENCE_CHARS - 1), "x" * 100) is False
        assert self.validator.quote_ok("x" * MIN_EVIDENCE_CHARS, "x" * 100) is True

    def test_normalization_case_and_whitespace(self) -> None:
        quote = "  the   RATE for the slab   up to 2,50,000 is 5%. "
        fact = TableFactProposal.model_validate(
            valid_fact(
                statement="The rate for the slab up to 2,50,000 is 5%.",
                evidence_quote=quote,
            )
        )
        source = f"{self.source}\n{quote}"
        decision = self.validator.validate_table_fact(fact, table_text=source, numeric_text=source)
        assert decision.ok

    def test_table_links_validation(self) -> None:
        valid_link = TableLinkProposal(
            kind="form",
            identifier="Form No. 3CD",
            title="Audit report",
            rule_identifier="Rule 10",
            evidence_quote="3CD Audit report under section 44AB",
        )
        assert self.validator.validate_table_link(valid_link, table_text=self.source).ok

        missing_form = TableLinkProposal(
            kind="form",
            identifier="3XY",
            evidence_quote="3CD Audit report under section 44AB",
        )
        decision = self.validator.validate_table_link(missing_form, table_text=self.source)
        assert not decision.ok
        assert "not found" in (decision.reason or "")

        bad_rule = TableLinkProposal(
            kind="form",
            identifier="3CD",
            rule_identifier="Rule ninety",
            evidence_quote="3CD Audit report under section 44AB",
        )
        decision = self.validator.validate_table_link(bad_rule, table_text=self.source)
        assert not decision.ok
        assert "rule_identifier" in (decision.reason or "")

        bad_quote = TableLinkProposal(
            kind="form",
            identifier="3CD",
            evidence_quote="not in the table at all",
        )
        decision = self.validator.validate_table_link(bad_quote, table_text=self.source)
        assert not decision.ok
        assert "evidence quote" in (decision.reason or "")

    def test_reference_identifier_normalization(self) -> None:
        assert normalize_reference_identifier("Form No. 3CD") == "3CD"
        assert normalize_reference_identifier("Rule 10") == "10"
        assert normalize_reference_identifier("form 3cd") == "3CD"
        assert normalize_reference_identifier("Form") is None
        assert normalize_reference_identifier("1234") is None
        assert normalize_reference_identifier("10-AB") == "10AB"


class TestSectionEnrichmentGate:
    validator = ProposalValidator()

    def test_valid_section_response_passes(self) -> None:
        proposal = SectionEnrichmentResponse.model_validate(valid_section_response())
        decision = self.validator.validate_section_enrichment(proposal, section_text=SECTION_TEXT)
        assert decision.ok

    def test_evidence_quotes_required_verified_and_min_length(self) -> None:
        empty = SectionEnrichmentResponse.model_validate(valid_section_response(evidence_quotes=[]))
        decision = self.validator.validate_section_enrichment(empty, section_text=SECTION_TEXT)
        assert not decision.ok
        assert "must not be empty" in (decision.reason or "")

        false_quote = SectionEnrichmentResponse.model_validate(
            valid_section_response(evidence_quotes=["not present in the section"])
        )
        decision = self.validator.validate_section_enrichment(
            false_quote, section_text=SECTION_TEXT
        )
        assert not decision.ok
        assert "not found in section text" in (decision.reason or "")

        short_quote = SectionEnrichmentResponse.model_validate(
            valid_section_response(evidence_quotes=["form"])
        )
        decision = self.validator.validate_section_enrichment(
            short_quote, section_text=SECTION_TEXT
        )
        assert not decision.ok

    def test_implicit_link_gate(self) -> None:
        allowed = {"ITA_2025", "ITA_1961", "ITR_2026", "ITR_1962"}
        source_uid = make_uid("ITA_2025", "SEC", "15")

        good = ImplicitLinkProposal(
            target_uid="ITA_2025:SEC:80C",
            reference_text="read with",
            evidence_quote="allowed a deduction under the new regime",
            confidence=0.9,
        )
        assert self.validator.validate_implicit_link(
            good, section_text=SECTION_TEXT, source_uid=source_uid, allowed_statutes=allowed
        ).ok

        cases = [
            ("section 80C", "free-form"),
            ("XX_1999:SEC:1", "unknown statute"),
            ("ITA_2025:MEM:SEC-1", "unsupported kind"),
            ("ITA_2025:SEC:15", "self-reference"),
        ]
        for target_uid, fragment in cases:
            link = ImplicitLinkProposal(
                target_uid=target_uid,
                reference_text="link",
                evidence_quote="allowed a deduction under the new regime",
                confidence=0.9,
            )
            decision = self.validator.validate_implicit_link(
                link, section_text=SECTION_TEXT, source_uid=source_uid, allowed_statutes=allowed
            )
            assert not decision.ok, target_uid
            assert fragment in (decision.reason or ""), decision.reason

        bad_quote = ImplicitLinkProposal(
            target_uid="ITA_2025:SEC:80C",
            reference_text="link",
            evidence_quote="not in the section text",
            confidence=0.9,
        )
        decision = self.validator.validate_implicit_link(
            bad_quote, section_text=SECTION_TEXT, source_uid=source_uid, allowed_statutes=allowed
        )
        assert not decision.ok
        assert "evidence quote" in (decision.reason or "")

    def test_confidence_threshold(self) -> None:
        validator = ProposalValidator(min_confidence=0.6)
        assert validator.confidence_ok(0.6) is True
        assert validator.confidence_ok(0.59) is False


class TestConceptNodeValidation:
    def test_concept_uids_accepted_and_malformed_rejected(self) -> None:
        assert is_concept_uid("CONCEPT:exempt-income")
        assert not is_concept_uid("CONCEPT:Bad Slug")
        assert not is_concept_uid("CONCEPT:x")

        good_node = GraphNode(
            uid="CONCEPT:exempt-income",
            label="Concept",
            properties={"name": "Exempt income", "slug": "exempt-income"},
        )
        bad_node = GraphNode.model_construct(uid="CONCEPT:Bad", label="Concept", properties={})
        report = validate_deterministic_commit(
            nodes=[good_node, bad_node],
            edges=[],
            chunks=[
                Chunk(
                    uid="ITA_2025:MEM:SEC-10-summary",
                    doc_id="d1",
                    statute_code="ITA_2025",
                    entity_type="memory_note",
                    markdown_content="summary",
                    metadata=ChunkMetadata(memory_kind="summary"),
                )
            ],
            evidence_texts={},
        )
        assert report.ok is False
        assert len(report.rejected) == 1
        assert "malformed concept UID" in report.rejected[0]


def test_concept_proposal_aliases_preserved() -> None:
    concept = ConceptProposal(name="TDS", aliases=["tax deducted at source"])
    assert concept.aliases == ["tax deducted at source"]
