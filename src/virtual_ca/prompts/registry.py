"""Versioned prompt registry with content hashes.

Each prompt template is versioned by its name (``*_v1``) and carries a
SHA-256 content hash over the system prompt. The hash feeds run-level
prompt-version signatures so a prompt edit automatically invalidates
"unchanged document" skips and the LLM response cache (whose key already
includes the full request payload, i.e. the system prompt text).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass


def _content_hash(name: str, system: str) -> str:
    material = f"{name}\n---\n{system.strip()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PromptTemplate:
    """One versioned prompt template (system prompt + metadata)."""

    name: str
    system: str

    @property
    def version(self) -> str:
        """Prompt version tag passed to the LLM client (e.g. ``section_enricher_v1``)."""
        return self.name

    @property
    def hash(self) -> str:
        """SHA-256 hex digest of ``name + system prompt``."""
        return _content_hash(self.name, self.system)


_REGISTRY: dict[str, PromptTemplate] = {}


def register_prompt(template: PromptTemplate) -> PromptTemplate:
    """Register a prompt template; identical re-registration is allowed."""
    existing = _REGISTRY.get(template.name)
    if existing is not None and existing != template:
        raise ValueError(f"prompt {template.name!r} is already registered with different content")
    _REGISTRY[template.name] = template
    return template


def get_prompt(name: str) -> PromptTemplate:
    """Return a registered prompt template or raise ``KeyError``."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"unknown prompt {name!r}") from exc


def list_prompts() -> list[str]:
    """Return registered prompt names in sorted order."""
    return sorted(_REGISTRY)


def prompt_hash(name: str) -> str:
    """Return the full SHA-256 content hash of a registered prompt."""
    return get_prompt(name).hash


def registry_version(names: Sequence[str] | None = None) -> str:
    """Return a stable short version hash for the selected (or all) prompts."""
    selected = sorted(names) if names is not None else list_prompts()
    material = "\n".join(f"{name}:{prompt_hash(name)}" for name in selected)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
