"""Learning agent: deterministic extraction, LLM enrichment, validation, and memory commit."""

from virtual_ca.learning.agent import LearningAgent, LearningReport
from virtual_ca.learning.chunks import build_chunks, render_table_markdown
from virtual_ca.learning.committer import (
    CommitResult,
    MemoryCommitter,
    embedding_text,
    l2_normalize,
)
from virtual_ca.learning.enrichment import (
    EnrichmentBudget,
    LearningEnricher,
    effective_budget_limit,
    estimate_cost_usd,
    merge_section_responses,
    select_uncertain_tables,
    should_skip_section_auto,
    split_oversized_text,
)
from virtual_ca.learning.extractors import DeterministicGraph, build_deterministic_graph
from virtual_ca.learning.validator import (
    ProposalDecision,
    ProposalValidator,
    ValidationReport,
    validate_deterministic_commit,
)

__all__ = [
    "CommitResult",
    "DeterministicGraph",
    "EnrichmentBudget",
    "LearningAgent",
    "LearningEnricher",
    "LearningReport",
    "MemoryCommitter",
    "ProposalDecision",
    "ProposalValidator",
    "ValidationReport",
    "build_chunks",
    "build_deterministic_graph",
    "effective_budget_limit",
    "embedding_text",
    "estimate_cost_usd",
    "l2_normalize",
    "merge_section_responses",
    "render_table_markdown",
    "select_uncertain_tables",
    "should_skip_section_auto",
    "split_oversized_text",
    "validate_deterministic_commit",
]
