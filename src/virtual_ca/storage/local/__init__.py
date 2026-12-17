"""Local embedded backend (ChromaDB, NetworkX, SQLite FTS5 + metadata/sessions)."""

from virtual_ca.storage.local.chroma import ChromaVectorStore
from virtual_ca.storage.local.fts import SQLiteFTSStore, sanitize_fts_query
from virtual_ca.storage.local.ledger import SQLiteLearningLedger
from virtual_ca.storage.local.llm_cache import SQLiteLLMCache
from virtual_ca.storage.local.networkx import GraphPersistenceError, NetworkXGraphStore
from virtual_ca.storage.local.registry import SQLiteDocumentRegistry
from virtual_ca.storage.local.sessions import InMemorySessionStore, SQLiteSessionStore
from virtual_ca.storage.local.sqlite_db import SQLiteDatabase

__all__ = [
    "ChromaVectorStore",
    "GraphPersistenceError",
    "InMemorySessionStore",
    "NetworkXGraphStore",
    "SQLiteDatabase",
    "SQLiteDocumentRegistry",
    "SQLiteFTSStore",
    "SQLiteLLMCache",
    "SQLiteLearningLedger",
    "SQLiteSessionStore",
    "sanitize_fts_query",
]
