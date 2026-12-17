"""Backend-agnostic LLMCache contract tests (every adapter must pass this suite)."""

from __future__ import annotations

from virtual_ca.models import LLMCacheEntry
from virtual_ca.storage.protocols import LLMCache


def _entry(key: str, model: str = "m", prompt_version: str = "v1") -> LLMCacheEntry:
    return LLMCacheEntry(
        cache_key=key,
        model=model,
        prompt_version=prompt_version,
        response={"content": f"response for {key}", "usage": {"total_tokens": 7}},
    )


class LLMCacheContract:
    """Subclasses must provide :meth:`make_store` returning a fresh store."""

    def make_store(self) -> LLMCache:
        raise NotImplementedError

    def test_miss_returns_none(self) -> None:
        store = self.make_store()
        assert store.get("missing") is None

    def test_set_get_roundtrip(self) -> None:
        store = self.make_store()
        store.set(_entry("k1"))
        loaded = store.get("k1")
        assert loaded is not None
        assert loaded.response["content"] == "response for k1"
        assert loaded.response["usage"] == {"total_tokens": 7}
        assert loaded.model == "m"
        assert loaded.prompt_version == "v1"

    def test_overwrite_same_key(self) -> None:
        store = self.make_store()
        store.set(_entry("k1", prompt_version="v1"))
        store.set(_entry("k1", prompt_version="v2"))
        assert store.count() == 1
        assert store.get("k1").prompt_version == "v2"  # type: ignore[union-attr]

    def test_distinct_keys_coexist(self) -> None:
        store = self.make_store()
        store.set(_entry("k1", model="m1"))
        store.set(_entry("k2", model="m2"))
        assert store.count() == 2
        assert store.get("k1").model == "m1"  # type: ignore[union-attr]

    def test_delete_count_clear(self) -> None:
        store = self.make_store()
        store.set(_entry("k1"))
        store.set(_entry("k2"))
        assert store.count() == 2
        assert store.delete("k1") is True
        assert store.delete("k1") is False
        assert store.count() == 1
        store.clear()
        assert store.count() == 0
        assert store.get("k2") is None
