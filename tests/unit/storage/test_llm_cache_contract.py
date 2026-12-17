"""Concrete SQLite LLM cache against the LLMCache contract."""

from __future__ import annotations

from tests.contracts.llm_cache_contract import LLMCacheContract
from virtual_ca.storage.local.llm_cache import SQLiteLLMCache
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase
from virtual_ca.storage.protocols import LLMCache


class TestSQLiteLLMCacheContract(LLMCacheContract):
    def make_store(self) -> LLMCache:
        self._db = SQLiteDatabase(":memory:")
        return SQLiteLLMCache(self._db)
