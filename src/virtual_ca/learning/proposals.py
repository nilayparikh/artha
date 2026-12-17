"""Strict Pydantic schemas for the three learning LLM prompts.

Every LLM response is parsed into these models (extra fields forbidden, enums
and numeric bounds enforced) before the deterministic validation gate runs.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import Field, field_validator

from virtual_ca.models import (
    Applicability,
    Regime,
    TableClassification,
    TaxpayerCategory,
    _Model,
)


class ColumnRoles(_Model):
    """0-based column role indices for a comparative mapping table."""

    new_col: int | None = Field(default=None, ge=0)
    old_col: int | None = Field(default=None, ge=0)
    title_col: int | None = Field(default=None, ge=0)
    page_col: int | None = Field(default=None, ge=0)
    remarks_col: int | None = Field(default=None, ge=0)

    def assigned(self) -> dict[str, int]:
        """Return only the roles that were assigned an index."""
        return {name: value for name, value in self.model_dump().items() if value is not None}


class TableClassificationProposal(_Model):
    """One table classification proposal from ``table_classifier_v1``."""

    table_id: str = Field(min_length=1)
    classification: TableClassification
    confidence: float = Field(ge=0.0, le=1.0)
    column_roles: ColumnRoles = Field(default_factory=ColumnRoles)
    direction: Literal["new_to_old", "old_to_new"] | None = None
    statute_hint: str | None = None
    applicability_hint: str | None = None
    notes: str | None = None


class TableClassifierResponse(_Model):
    """Batched response envelope for ``table_classifier_v1``."""

    tables: list[TableClassificationProposal] = Field(default_factory=list)


class ApplicabilityProposal(_Model):
    """Controlled-vocabulary applicability proposed by the LLM."""

    statute_year: int | None = Field(default=None, ge=1900, le=2100)
    assessment_year: str | None = None
    tax_year: str | None = None
    taxpayer_categories: list[TaxpayerCategory] = Field(default_factory=list)
    regime: Regime = "unspecified"
    conditions: list[str] = Field(default_factory=list)

    @field_validator("statute_year", mode="before")
    @classmethod
    def _coerce_year(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return value


class TableLinkProposal(_Model):
    """A Rule/Form link proposed from a compliance/form table row."""

    kind: Literal["rule", "form"]
    identifier: str = Field(min_length=1)
    title: str | None = None
    rule_identifier: str | None = None
    evidence_quote: str = Field(min_length=1)


class TableFactProposal(_Model):
    """One self-contained table fact proposed by ``table_facts_v1``."""

    title: str = Field(min_length=1)
    head: str = ""
    applicable_to: str = ""
    rate: str | None = None
    threshold: str | None = None
    due_date: str | None = None
    conditions: list[str] = Field(default_factory=list)
    statement: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    applicability: ApplicabilityProposal = Field(default_factory=ApplicabilityProposal)
    links: list[TableLinkProposal] = Field(default_factory=list)


class TableFactsResponse(_Model):
    """Response envelope for ``table_facts_v1``."""

    facts: list[TableFactProposal] = Field(default_factory=list)


class ConceptProposal(_Model):
    """One legal concept proposed by ``section_enricher_v1``."""

    name: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class ImplicitLinkProposal(_Model):
    """One implicit semantic cross-reference candidate."""

    target_uid: str = Field(min_length=1)
    reference_text: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    relation: str | None = None


class SectionEnrichmentResponse(_Model):
    """Unified ``section_enricher_v1`` response for one section (or part)."""

    context_header: str = Field(min_length=1)
    applicability: ApplicabilityProposal = Field(default_factory=ApplicabilityProposal)
    concepts: list[ConceptProposal] = Field(default_factory=list)
    implicit_links: list[ImplicitLinkProposal] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    mapping_explanation: str | None = None
    evidence_quotes: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(value: str) -> str:
    """Return a lowercase ASCII slug (``Tax deducted at source`` → ``tax-deducted-at-source``)."""
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return _SLUG_RE.sub("-", normalized.casefold()).strip("-")[:64].strip("-")


def concept_slug(name: str) -> str | None:
    """Return a valid concept slug or ``None`` when the name is unusable."""
    slug = slugify(name)
    return slug if len(slug) >= 2 else None


def applicability_from_proposal(proposal: ApplicabilityProposal) -> Applicability:
    """Convert an LLM applicability proposal into the stored contract model."""
    return Applicability(
        statute_year=str(proposal.statute_year) if proposal.statute_year is not None else None,
        assessment_year=_clean_optional(proposal.assessment_year),
        tax_year=_clean_optional(proposal.tax_year),
        taxpayer_categories=list(dict.fromkeys(proposal.taxpayer_categories)),
        regime=proposal.regime,
        conditions=[condition.strip() for condition in proposal.conditions if condition.strip()],
    )


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
