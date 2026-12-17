"""Validation gates for deterministic and LLM-proposed commits.

Deterministic gate (Phase 3): structural validation of deterministic
extractions — UID format, label/edge-type whitelists, endpoint resolution,
chunk parent links, and evidence verification against the source registry.

LLM proposal gates (Phase 4): enum/type checks (Pydantic + defensive checks),
column-role validity (distinct indices within table width), UID resolution
(deterministic UID forms only — free-form LLM UIDs rejected), normalized
evidence quotes (min ~12 chars occurring in the referenced source text),
numeric grounding for table facts (numbers must exist in source cells), and
confidence thresholds (checked by the enrichment pipeline).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from pydantic import Field

from virtual_ca.documents.normalize import is_concept_uid, normalize_section_id, parse_uid
from virtual_ca.learning.proposals import (
    ImplicitLinkProposal,
    SectionEnrichmentResponse,
    TableClassificationProposal,
    TableFactProposal,
    TableLinkProposal,
)
from virtual_ca.models import (
    EDGE_LABELS,
    ENTITY_TYPES,
    NODE_LABELS,
    TABLE_CLASSIFICATIONS,
    Chunk,
    GraphEdge,
    GraphNode,
    _Model,
)

MIN_EVIDENCE_CHARS = 12

_WHITESPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_REF_IDENTIFIER_RE = re.compile(r"^[0-9]{1,3}[A-Z]{0,4}$")
_REF_PREFIX_RE = re.compile(r"^(?:rule|form(?:\s+no\.?)?)\s+", re.IGNORECASE)

LINK_KINDS: dict[str, str] = {
    "SEC": "section",
    "SUB": "sub_section",
    "PROV": "proviso",
    "EXPL": "explanation",
    "RULE": "rule",
    "FORM": "form",
    "SCH": "schedule",
}


class ValidationReport(_Model):
    """Outcome of deterministic commit validation."""

    ok: bool = True
    rejected: list[str] = Field(default_factory=list)


class ProposalDecision(_Model):
    """Outcome of one LLM proposal gate check."""

    ok: bool = True
    reason: str | None = None

    @classmethod
    def accept(cls) -> ProposalDecision:
        return cls(ok=True, reason=None)

    @classmethod
    def reject(cls, reason: str) -> ProposalDecision:
        return cls(ok=False, reason=reason)


def _normalize(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text)).casefold().strip()


def _numeric_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        token = match.group(0).replace(",", "").rstrip(".")
        if token:
            tokens.add(token)
    return tokens


def normalize_reference_identifier(raw: str) -> str | None:
    """Normalize a Rule/Form number (``Form No. 3CD`` → ``3CD``) or return ``None``."""
    stripped = _REF_PREFIX_RE.sub("", raw.strip())
    normalized = normalize_section_id(stripped)
    if not normalized or _REF_IDENTIFIER_RE.fullmatch(normalized) is None:
        return None
    return normalized


def _identifier_in_source(identifier: str, source_text: str) -> bool:
    haystack = _normalize(source_text).upper()
    pattern = rf"(?<![0-9A-Z]){re.escape(identifier)}(?![0-9A-Z])"
    return re.search(pattern, haystack) is not None


class ProposalValidator:
    """Single choke point for deterministic + LLM proposal validation."""

    def __init__(self, *, min_confidence: float = 0.6) -> None:
        self.min_confidence = min_confidence

    # ----------------------------------------------------------- primitives

    @staticmethod
    def normalize(text: str) -> str:
        return _normalize(text)

    def confidence_ok(self, confidence: float) -> bool:
        """Return True when ``confidence`` reaches the auto-commit threshold."""
        return confidence >= self.min_confidence

    def quote_ok(
        self,
        quote: str,
        source_text: str,
        *,
        min_chars: int = MIN_EVIDENCE_CHARS,
    ) -> bool:
        """Normalized evidence quote must be long enough and occur in the source."""
        norm_quote = _normalize(quote)
        norm_source = _normalize(source_text)
        if not norm_quote or not norm_source:
            return False
        required = min(min_chars, len(norm_source))
        if len(norm_quote) < max(1, required):
            return False
        return norm_quote in norm_source

    # ------------------------------------------------------ table classifier

    def validate_table_classification(
        self,
        proposal: TableClassificationProposal,
        *,
        table_width: int,
    ) -> ProposalDecision:
        """Check enum, confidence, distinct in-range column roles, legal direction."""
        if proposal.classification not in TABLE_CLASSIFICATIONS:
            return ProposalDecision.reject(
                f"classification {proposal.classification!r} is not in the taxonomy"
            )
        if not 0.0 <= proposal.confidence <= 1.0:
            return ProposalDecision.reject("confidence must be in [0, 1]")
        if proposal.direction is not None and proposal.direction not in (
            "new_to_old",
            "old_to_new",
        ):
            return ProposalDecision.reject(f"illegal direction {proposal.direction!r}")
        roles = proposal.column_roles.assigned()
        if roles:
            if table_width <= 0:
                return ProposalDecision.reject("column roles supplied for an empty table")
            if len(set(roles.values())) != len(roles):
                return ProposalDecision.reject("column role indices must be distinct")
            for name, index in roles.items():
                if index < 0 or index >= table_width:
                    return ProposalDecision.reject(
                        f"column role {name}={index} out of range for width {table_width}"
                    )
        if proposal.classification == "comparative_mapping_table":
            if "new_col" not in roles or "old_col" not in roles:
                return ProposalDecision.reject(
                    "comparative_mapping_table requires both new_col and old_col roles"
                )
            if roles["new_col"] == roles["old_col"]:
                return ProposalDecision.reject("new_col and old_col must differ")
        return ProposalDecision.accept()

    # ---------------------------------------------------------- table facts

    def validate_table_link(self, link: TableLinkProposal, *, table_text: str) -> ProposalDecision:
        """Validate a Rule/Form link: identifier grounded in cells + evidence quote."""
        identifier = normalize_reference_identifier(link.identifier)
        if identifier is None:
            return ProposalDecision.reject(f"invalid {link.kind} identifier {link.identifier!r}")
        if not _identifier_in_source(identifier, table_text):
            return ProposalDecision.reject(
                f"{link.kind} identifier {identifier!r} not found in table"
            )
        if link.rule_identifier is not None and link.rule_identifier.strip():
            rule_identifier = normalize_reference_identifier(link.rule_identifier)
            if rule_identifier is None:
                return ProposalDecision.reject(f"invalid rule_identifier {link.rule_identifier!r}")
            if not _identifier_in_source(rule_identifier, table_text):
                return ProposalDecision.reject(
                    f"rule_identifier {rule_identifier!r} not found in table"
                )
        if not self.quote_ok(link.evidence_quote, table_text):
            return ProposalDecision.reject("link evidence quote not found in table cells")
        return ProposalDecision.accept()

    def validate_table_fact(
        self,
        proposal: TableFactProposal,
        *,
        table_text: str,
        numeric_text: str,
    ) -> ProposalDecision:
        """Evidence quote in cells + every numeric value grounded in table cells."""
        if not self.quote_ok(proposal.evidence_quote, table_text):
            return ProposalDecision.reject("evidence quote not found in table cells")
        fields: list[str] = [
            proposal.title,
            proposal.head,
            proposal.applicable_to,
            proposal.rate or "",
            proposal.threshold or "",
            proposal.due_date or "",
            proposal.statement,
            *proposal.conditions,
        ]
        proposal_numbers = _numeric_tokens(" ".join(fields))
        source_numbers = _numeric_tokens(numeric_text)
        missing = sorted(proposal_numbers - source_numbers)
        if missing:
            return ProposalDecision.reject(
                "numeric value(s) not found in source table cells: " + ", ".join(missing)
            )
        return ProposalDecision.accept()

    # ---------------------------------------------------------- section enrichment

    def validate_section_enrichment(
        self,
        proposal: SectionEnrichmentResponse,
        *,
        section_text: str,
    ) -> ProposalDecision:
        """Require header/summary content and verifiable evidence quotes."""
        if not proposal.context_header.strip():
            return ProposalDecision.reject("empty context_header")
        if not proposal.summary.strip():
            return ProposalDecision.reject("empty summary")
        if not proposal.evidence_quotes:
            return ProposalDecision.reject("evidence_quotes must not be empty")
        for index, quote in enumerate(proposal.evidence_quotes):
            if not self.quote_ok(quote, section_text):
                return ProposalDecision.reject(
                    f"evidence_quotes[{index}] not found in section text"
                )
        return ProposalDecision.accept()

    def validate_implicit_link(
        self,
        link: ImplicitLinkProposal,
        *,
        section_text: str,
        source_uid: str,
        allowed_statutes: set[str],
    ) -> ProposalDecision:
        """Deterministic UID form only; evidence quote must occur in section text."""
        parsed = parse_uid(link.target_uid)
        if parsed is None:
            return ProposalDecision.reject(f"free-form or malformed target_uid {link.target_uid!r}")
        statute, kind, _ = parsed
        if statute not in allowed_statutes:
            return ProposalDecision.reject(
                f"target_uid {link.target_uid!r} uses unknown statute {statute!r}"
            )
        if kind not in LINK_KINDS:
            return ProposalDecision.reject(
                f"target_uid {link.target_uid!r} uses unsupported kind {kind!r}"
            )
        if link.target_uid == source_uid:
            return ProposalDecision.reject("implicit link must not be a self-reference")
        if not link.reference_text.strip():
            return ProposalDecision.reject("empty reference_text")
        if not self.quote_ok(link.evidence_quote, section_text):
            return ProposalDecision.reject("link evidence quote not found in section text")
        return ProposalDecision.accept()


def validate_deterministic_commit(
    *,
    nodes: Sequence[GraphNode],
    edges: Sequence[GraphEdge],
    chunks: Sequence[Chunk],
    evidence_texts: dict[str, str],
) -> ValidationReport:
    """Validate nodes/edges/chunks before commit.

    ``evidence_texts`` maps a source key to the text an edge's evidence quote
    must occur in: section UIDs for text-derived edges and table ids for
    mapping-row evidence (edges carry ``evidence_source`` in that case).
    """
    rejected: list[str] = []
    node_uids = {node.uid for node in nodes}

    seen_nodes: set[str] = set()
    for node in nodes:
        if node.uid in seen_nodes:
            rejected.append(f"duplicate node uid {node.uid!r}")
            continue
        seen_nodes.add(node.uid)
        if node.label == "Concept":
            if not is_concept_uid(node.uid):
                rejected.append(f"node {node.uid!r}: malformed concept UID")
        elif parse_uid(node.uid) is None:
            rejected.append(f"node {node.uid!r}: malformed UID")
        if node.label not in NODE_LABELS:
            rejected.append(f"node {node.uid!r}: disallowed label {node.label!r}")

    for edge in edges:
        if edge.edge_type not in EDGE_LABELS:
            rejected.append(
                f"edge {edge.source_uid}->{edge.target_uid}: disallowed type {edge.edge_type!r}"
            )
            continue
        if edge.source_uid not in node_uids:
            rejected.append(f"edge {edge.source_uid}->{edge.target_uid}: unknown source UID")
        if edge.target_uid not in node_uids:
            rejected.append(f"edge {edge.source_uid}->{edge.target_uid}: unknown target UID")
        evidence = edge.properties.get("evidence")
        if isinstance(evidence, str) and evidence.strip():
            evidence_source = edge.properties.get("evidence_source")
            source_text = (
                evidence_texts.get(str(evidence_source), "")
                if isinstance(evidence_source, str)
                else evidence_texts.get(edge.source_uid, "")
            )
            if source_text and _normalize(evidence) not in _normalize(source_text):
                rejected.append(
                    f"edge {edge.source_uid}->{edge.target_uid}: evidence quote not found "
                    f"in source text"
                )

    seen_chunks: set[str] = set()
    for chunk in chunks:
        if chunk.uid in seen_chunks:
            rejected.append(f"duplicate chunk uid {chunk.uid!r}")
            continue
        seen_chunks.add(chunk.uid)
        if parse_uid(chunk.uid) is None:
            rejected.append(f"chunk {chunk.uid!r}: malformed UID")
        if chunk.entity_type not in ENTITY_TYPES:
            rejected.append(f"chunk {chunk.uid!r}: disallowed entity_type {chunk.entity_type!r}")
        if chunk.metadata.parent_uid is not None and chunk.metadata.parent_uid not in node_uids:
            rejected.append(
                f"chunk {chunk.uid!r}: unknown parent_uid {chunk.metadata.parent_uid!r}"
            )

    return ValidationReport(ok=not rejected, rejected=rejected)
