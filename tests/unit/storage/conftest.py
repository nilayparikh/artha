"""Shared fixtures for local storage tests."""

from __future__ import annotations

import chromadb
import pytest

from virtual_ca.storage.local.chroma import ChromaVectorStore
from virtual_ca.storage.local.fts import SQLiteFTSStore
from virtual_ca.storage.local.ledger import SQLiteLearningLedger
from virtual_ca.storage.local.llm_cache import SQLiteLLMCache
from virtual_ca.storage.local.networkx import NetworkXGraphStore
from virtual_ca.storage.local.registry import SQLiteDocumentRegistry
from virtual_ca.storage.local.sessions import InMemorySessionStore, SQLiteSessionStore
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase


@pytest.fixture
def fts_store() -> SQLiteFTSStore:
    db = SQLiteDatabase(":memory:")
    yield SQLiteFTSStore(db)
    db.close()


@pytest.fixture
def registry_store() -> SQLiteDocumentRegistry:
    db = SQLiteDatabase(":memory:")
    yield SQLiteDocumentRegistry(db)
    db.close()


@pytest.fixture
def ledger_store() -> SQLiteLearningLedger:
    db = SQLiteDatabase(":memory:")
    yield SQLiteLearningLedger(db)
    db.close()


@pytest.fixture
def llm_cache_store() -> SQLiteLLMCache:
    db = SQLiteDatabase(":memory:")
    yield SQLiteLLMCache(db)
    db.close()


@pytest.fixture
def graph_store() -> NetworkXGraphStore:
    return NetworkXGraphStore()


@pytest.fixture
def vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(chromadb.EphemeralClient(), "statutory_chunks", 2560)


@pytest.fixture
def sqlite_session_store(tmp_path) -> SQLiteSessionStore:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    yield store
    store.close()


@pytest.fixture
def memory_session_store() -> InMemorySessionStore:
    return InMemorySessionStore()
