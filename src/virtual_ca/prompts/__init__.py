"""Versioned prompt templates and registry (6 prompts total across phases).

Phase 4 registers the three learning prompts; Phase 5 adds the serving
prompts (``serving_agent_system_v1``, ``session_updater_v1``,
``answer_repair_v1``).
"""

from __future__ import annotations

from virtual_ca.prompts import learning, serving
from virtual_ca.prompts.registry import (
    PromptTemplate,
    get_prompt,
    list_prompts,
    prompt_hash,
    register_prompt,
    registry_version,
)


def learning_prompts_version() -> str:
    """Short stable version hash over the three learning prompts."""
    return registry_version(learning.LEARNING_PROMPT_NAMES)


def serving_prompts_version() -> str:
    """Short stable version hash over the three serving prompts."""
    return registry_version(serving.SERVING_PROMPT_NAMES)


__all__ = [
    "PromptTemplate",
    "get_prompt",
    "learning",
    "learning_prompts_version",
    "list_prompts",
    "prompt_hash",
    "register_prompt",
    "registry_version",
    "serving",
    "serving_prompts_version",
]
