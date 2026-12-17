"""Tests for the versioned prompt registry."""

from __future__ import annotations

import pytest

from virtual_ca.prompts import (
    PromptTemplate,
    get_prompt,
    learning,
    learning_prompts_version,
    list_prompts,
    prompt_hash,
    register_prompt,
    registry_version,
    serving,
    serving_prompts_version,
)


def test_learning_prompts_registered_and_versioned() -> None:
    assert set(learning.LEARNING_PROMPT_NAMES) == {
        "table_classifier_v1",
        "table_facts_v1",
        "section_enricher_v1",
    }
    names = list_prompts()
    for name in learning.LEARNING_PROMPT_NAMES:
        assert name in names
        prompt = get_prompt(name)
        assert prompt.version == name
        assert len(prompt.hash) == 64
        assert prompt_hash(name) == prompt.hash
        assert prompt.system.strip()
    hashes = {prompt_hash(name) for name in learning.LEARNING_PROMPT_NAMES}
    assert len(hashes) == 3


def test_serving_prompts_registered_and_six_total() -> None:
    assert set(serving.SERVING_PROMPT_NAMES) == {
        "serving_agent_system_v1",
        "session_updater_v1",
        "answer_repair_v1",
    }
    names = list_prompts()
    for name in serving.SERVING_PROMPT_NAMES:
        assert name in names
        prompt = get_prompt(name)
        assert prompt.version == name
        assert len(prompt.hash) == 64
        assert prompt.system.strip()
    hashes = {prompt_hash(name) for name in serving.SERVING_PROMPT_NAMES}
    assert len(hashes) == 3
    # Six prompts total (3 learning + 3 serving) plus any ad-hoc unit test prompts.
    core = set(learning.LEARNING_PROMPT_NAMES) | set(serving.SERVING_PROMPT_NAMES)
    assert len(core) == 6
    assert core.issubset(names)


def test_learning_prompts_version_is_stable_and_scoped() -> None:
    first = learning_prompts_version()
    second = learning_prompts_version()
    assert first == second
    assert len(first) == 16
    assert first == registry_version(learning.LEARNING_PROMPT_NAMES)
    assert len(list_prompts()) >= 6
    serving_version = serving_prompts_version()
    assert len(serving_version) == 16
    assert serving_version == registry_version(serving.SERVING_PROMPT_NAMES)
    assert serving_version != first


def test_prompt_hash_changes_with_content() -> None:
    base = PromptTemplate(name="test_prompt_v1", system="Do the thing.")
    variant = PromptTemplate(name="test_prompt_v1", system="Do the other thing.")
    assert base.hash != variant.hash
    assert base.version == "test_prompt_v1"


def test_register_identical_allowed_conflicting_rejected() -> None:
    template = PromptTemplate(name="unit_test_prompt_v1", system="Echo JSON.")
    register_prompt(template)
    register_prompt(template)
    with pytest.raises(ValueError, match="already registered"):
        register_prompt(PromptTemplate(name="unit_test_prompt_v1", system="Changed."))
    # Cleanup so registry_version equality assumptions elsewhere stay valid.
    from virtual_ca.prompts.registry import _REGISTRY

    _REGISTRY.pop("unit_test_prompt_v1", None)


def test_unknown_prompt_raises_key_error() -> None:
    with pytest.raises(KeyError, match="unknown prompt"):
        get_prompt("does_not_exist_v1")
